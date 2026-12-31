import os
import json
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal, ROUND_HALF_UP
from zoneinfo import ZoneInfo

import pandas as pd
import requests

# ==========================================
# CONFIGURATION (GitHub Secrets / Env Vars)
# ==========================================
ITICK_API_KEY = os.getenv("ITICK_API_KEY", "").strip()            # Optional backup #1
TWELVEDATA_API_KEY = os.getenv("TWELVEDATA_API_KEY", "").strip()  # Optional backup #2
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
GSHEET_WEBHOOK_URL = os.getenv("GSHEET_WEBHOOK_URL", "").strip()

SYMBOL = "XAU/USD"
IST = ZoneInfo("Asia/Kolkata")
STATE_FILE = "signal_state.json"
NEWS_CACHE_FILE = "news_cache.json"

# Strategy C Final Parameters (no daily trade / P&L limits)
ACCOUNT_BALANCE = 5000.0
FIXED_LOT = 0.05          # $5 per 1.00 price move in XAUUSD
DOLLAR_PER_POINT = 5.0    # 0.05 lot * 100 oz
SL_DOLLARS = 50.0         # $50 SL = 10.00 points
TP_DOLLARS = 150.0        # $150 TP = 30.00 points (1:3 R:R)
SL_DISTANCE = SL_DOLLARS / DOLLAR_PER_POINT
TP_DISTANCE = TP_DOLLARS / DOLLAR_PER_POINT

# Profit milestones (SL moves to breakeven automatically at +$100)
BE_TRIGGER_DOLLARS = 100.0
MILESTONES = [50.0, 70.0, 100.0, 125.0]

# Execution & Feed Freshness Guards
FVG_LOOKBACK_CLOSED_BARS = 3      # Last 3 closed M5 bars (covers ~15 min cron lag)
MAX_ENTRY_DRIFT_DOLLARS = 2.0     # Set to 0.0 to disable drift check
MAX_CANDLE_STALE_MINUTES = 15     # Reject closed/frozen weekend or holiday feeds

# Anti-Squeeze & Re-Entry Cooldown Guards (set False to disable individually)
ENABLE_H1_EMA20_PRICE_FILTER = True
ENABLE_ANTI_SQUEEZE_FILTER = True
M5_SQUEEZE_LOOKBACK_BARS = 18     # 18 closed M5 bars = 90 minutes
M5_SQUEEZE_THRESHOLD = 15.0       # Block counter-move after >= $15.00 surge/drop

ENABLE_REENTRY_COOLDOWN = True
REENTRY_COOLDOWN_MINUTES = 120    # 2-hour cooldown after BE_HIT / SL_HIT
REENTRY_PRICE_BAND = 2.0          # Same direction within ±$2.00 of prior entry

# News Filter Parameters (±10 min blackout for entry & active-trade exit)
NEWS_BLACKOUT_MINUTES = 10
NEWS_CACHE_TTL_HOURS = 6
MAX_REJECTED_FVGS = 100
MAX_RECENT_EXITS = 20
FOREX_FACTORY_JSON_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"


# ==========================================
# ROUNDING & TIME HELPERS
# ==========================================
def r2(value) -> float:
    """Decimal-safe round to 2 places (avoids -$50.01 / -$99.99 / -$0.00 float drift)."""
    res = Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return 0.0 if res == 0 else float(res)


def fmt_bar_time(ts) -> str:
    """Converts a pandas Timestamp/datetime to consistent IST wall-time string."""
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize(IST)
    else:
        t = t.tz_convert(IST)
    return t.strftime("%Y-%m-%d %H:%M:%S")


class MarketClosedError(RuntimeError):
    """Raised when live tick endpoint indicates market closed or stale quote."""


# ==========================================
# TRADING SESSION HELPER (IST)
# ==========================================
def get_trading_session(dt_ist: datetime = None) -> str:
    """Returns current forex/gold market session based on IST time."""
    if dt_ist is None:
        dt_ist = datetime.now(IST)
    t = dt_ist.hour + dt_ist.minute / 60.0

    # London (12:30 - 21:30 IST) & New York (18:30 - 03:30 IST)
    if 18.5 <= t < 21.5:
        return "LONDON+NY OVERLAP"
    if 12.5 <= t < 18.5:
        return "LONDON"
    if t >= 21.5 or t < 3.5:
        return "NEW YORK"
    if 5.5 <= t < 12.5:
        return "ASIAN"
    return "OFF-PEAK (ROLLOVER)"


# ==========================================
# TELEGRAM (WITH RETRY & SSL RESET PROTECTION)
# ==========================================
def send_telegram(message: str, retries: int = 3) -> bool:
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print(f"[Telegram skipped] {message}")
        return False

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message}

    for attempt in range(retries):
        try:
            r = requests.post(url, json=payload, timeout=10)
            if r.status_code == 200:
                return True
            print(f"Telegram HTTP {r.status_code}: {r.text}")
        except requests.exceptions.RequestException as e:
            print(f"Telegram attempt {attempt + 1}/{retries} failed: {e}")
            time.sleep(2 * (attempt + 1))

    print("Telegram alert dropped after retries; continuing run.")
    return False


# ==========================================
# GOOGLE SHEETS WEBHOOK LOGGING
# ==========================================
def log_to_sheets(payload: dict) -> bool:
    if not GSHEET_WEBHOOK_URL:
        return False
    try:
        r = requests.post(GSHEET_WEBHOOK_URL, json=payload, timeout=10)
        if r.status_code != 200:
            print(f"Google Sheets HTTP {r.status_code}: {r.text}")
        return r.status_code == 200
    except requests.exceptions.RequestException as e:
        print(f"Google Sheets webhook failed: {e}")
        return False


# ==========================================
# STATE MANAGEMENT
# ==========================================
def load_state() -> dict:
    today_ist = datetime.now(IST).strftime("%Y-%m-%d")
    default_state = {
        "date": today_ist,
        "daily_trades": 0,
        "daily_pnl": 0.0,
        "active_trade": None,
        "last_checked_bar": None,
        "triggered_fvgs": [],
        "rejected_fvgs": [],
        "recent_exits": [],
    }
    if not os.path.exists(STATE_FILE):
        return default_state
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            state = json.load(f)
    except Exception:
        return default_state

    if state.get("date") != today_ist:
        state["date"] = today_ist
        state["daily_trades"] = 0
        state["daily_pnl"] = 0.0
    else:
        state["daily_pnl"] = r2(state.get("daily_pnl", 0.0))

    state["triggered_fvgs"] = state.get("triggered_fvgs", [])[-100:]
    state["rejected_fvgs"] = state.get("rejected_fvgs", [])[-MAX_REJECTED_FVGS:]
    state["recent_exits"] = state.get("recent_exits", [])[-MAX_RECENT_EXITS:]
    return state


def save_state(state: dict) -> None:
    state["daily_pnl"] = r2(state.get("daily_pnl", 0.0))
    state["triggered_fvgs"] = state.get("triggered_fvgs", [])[-100:]
    state["rejected_fvgs"] = state.get("rejected_fvgs", [])[-MAX_REJECTED_FVGS:]
    state["recent_exits"] = state.get("recent_exits", [])[-MAX_RECENT_EXITS:]
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


# ==========================================
# NEWS FILTER (FOREX FACTORY HIGH-IMPACT USD)
# ==========================================
def fetch_high_impact_usd_news() -> list:
    now_utc = datetime.now(timezone.utc)
    if os.path.exists(NEWS_CACHE_FILE):
        try:
            with open(NEWS_CACHE_FILE, "r", encoding="utf-8") as f:
                cache = json.load(f)
            cached_at = datetime.fromisoformat(cache["cached_at"])
            if (now_utc - cached_at) < timedelta(hours=NEWS_CACHE_TTL_HOURS):
                return cache["events"]
        except Exception:
            pass

    events = []
    try:
        r = requests.get(FOREX_FACTORY_JSON_URL, timeout=10)
        if r.status_code == 200:
            for item in r.json():
                if item.get("country") == "USD" and item.get("impact") == "High":
                    events.append({
                        "title": item.get("title", "USD High-Impact News"),
                        "date": item.get("date", ""),
                    })
            with open(NEWS_CACHE_FILE, "w", encoding="utf-8") as f:
                json.dump({"cached_at": now_utc.isoformat(), "events": events}, f, indent=2)
    except requests.exceptions.RequestException as e:
        print(f"News feed fetch failed: {e}")
    return events


def get_active_news_window(events: list, minutes: int = NEWS_BLACKOUT_MINUTES):
    """Returns (title, time_ist, delta_min) if within [-minutes, +minutes] of a High-Impact USD event."""
    now_utc = datetime.now(timezone.utc)
    for ev in events:
        raw_date = ev.get("date")
        if not raw_date:
            continue
        try:
            ev_time = datetime.fromisoformat(raw_date.replace("Z", "+00:00")).astimezone(timezone.utc)
            delta_min = (ev_time - now_utc).total_seconds() / 60.0
            if -minutes <= delta_min <= minutes:
                return ev["title"], ev_time.astimezone(IST), delta_min
        except ValueError:
            continue
    return None, None, None


# ==========================================
# MARKET DATA (BIQUOTE PRIMARY -> ITICK -> TWELVEDATA)
# ==========================================
def fetch_biquote_candles(interval: str, limit: int = 120) -> pd.DataFrame:
    """Live spot XAUUSD OHLC bars from biquote.io (no API key required)."""
    bq_interval = "5m" if interval in ("5min", "5m") else "1h"

    tick_resp = requests.get(
        "https://biquote.io/api/XAUUSD",
        params={"allowStale": "false"},
        timeout=10,
    )
    if tick_resp.status_code == 404:
        raise MarketClosedError("biquote market closed or quote stale (>5m old)")
    tick_resp.raise_for_status()

    ohlc_resp = requests.get(
        "https://biquote.io/api/XAUUSD/ohlc",
        params={"interval": bq_interval, "limit": limit},
        timeout=10,
    )
    ohlc_resp.raise_for_status()
    bars = ohlc_resp.json().get("bars", [])
    if not bars:
        raise ValueError(f"Empty bars returned from biquote ({bq_interval})")

    df = pd.DataFrame(bars)
    df["datetime"] = pd.to_datetime(df["openTime"], utc=True).dt.tz_convert(IST)
    for col in ("open", "high", "low", "close"):
        df[col] = df[col].astype(float)

    df = df.sort_values("datetime").reset_index(drop=True)
    return df[["datetime", "open", "high", "low", "close"]]


def fetch_itick_candles(interval: str, limit: int = 120) -> pd.DataFrame:
    """Backup fetcher using iTick free API token."""
    if not ITICK_API_KEY:
        raise RuntimeError("ITICK_API_KEY not configured")

    ktype = 2 if interval in ("5min", "5m") else 5  # 2 = 5min, 5 = 1hour
    resp = requests.get(
        "https://api.itick.org/forex/kline",
        params={"region": "GB", "code": "XAUUSD", "kType": ktype, "limit": limit},
        headers={"accept": "application/json", "token": ITICK_API_KEY},
        timeout=10,
    )
    resp.raise_for_status()
    bars = resp.json().get("data", [])
    if not bars:
        raise ValueError(f"Empty data returned from iTick ({interval})")

    df = pd.DataFrame(bars)
    df["datetime"] = pd.to_datetime(df["t"], unit="ms", utc=True).dt.tz_convert(IST)
    df = df.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close"})
    for col in ("open", "high", "low", "close"):
        df[col] = df[col].astype(float)

    df = df.sort_values("datetime").reset_index(drop=True)
    return df[["datetime", "open", "high", "low", "close"]]


def fetch_twelvedata_candles(interval: str, limit: int = 120) -> pd.DataFrame:
    """Tertiary backup fetcher using Twelve Data API key."""
    if not TWELVEDATA_API_KEY:
        raise RuntimeError("TWELVEDATA_API_KEY not configured")

    td_interval = "5min" if interval in ("5min", "5m") else "1h"
    params = {
        "symbol": SYMBOL,
        "interval": td_interval,
        "outputsize": limit,
        "apikey": TWELVEDATA_API_KEY,
        "timezone": "Asia/Kolkata",
    }
    resp = requests.get("https://api.twelvedata.com/time_series", params=params, timeout=12)
    data = resp.json()
    if "values" not in data:
        raise ValueError(f"TwelveData error ({td_interval}): {data}")

    df = pd.DataFrame(data["values"])
    for col in ("open", "high", "low", "close"):
        df[col] = df[col].astype(float)
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.tz_localize(IST)
    df = df.sort_values("datetime").reset_index(drop=True)
    return df[["datetime", "open", "high", "low", "close"]]


def fetch_market_data(m5_limit: int = 80, h1_limit: int = 120):
    """Fetches matched M5 + H1 candles from the same feed with freshness check."""
    providers = [
        ("biquote", fetch_biquote_candles),
        ("itick", fetch_itick_candles),
        ("twelvedata", fetch_twelvedata_candles),
    ]
    now_ist = datetime.now(IST)

    for name, fetcher in providers:
        try:
            df_m5 = fetcher("5m", limit=m5_limit)
            df_h1 = fetcher("1h", limit=h1_limit)
            if df_m5.empty or df_h1.empty:
                raise ValueError("Empty M5 or H1 dataframe")

            last_bar_age_min = (now_ist - df_m5.iloc[-1]["datetime"]).total_seconds() / 60.0
            if last_bar_age_min > MAX_CANDLE_STALE_MINUTES:
                print(
                    f"[WARN] {name} M5 candle is stale "
                    f"({last_bar_age_min:.1f}m old, bar {fmt_bar_time(df_m5.iloc[-1]['datetime'])})"
                )
                continue

            return df_m5, df_h1, name
        except MarketClosedError as e:
            print(f"[INFO] {e}; skipping cycle to avoid stale weekend/closed quotes.")
            return pd.DataFrame(), pd.DataFrame(), "biquote_closed"
        except Exception as e:
            print(f"[WARN] {name} failed ({e}); trying next feed...")

    return pd.DataFrame(), pd.DataFrame(), "none"


# ==========================================
# STRATEGY C FINAL INDICATORS & GUARDS
# ==========================================
def get_h1_trend_details(df_h1: pd.DataFrame):
    """Returns (trend, ema20, ema50, closed_h1_close) anchored to closed H1 bar."""
    if len(df_h1) < 55:
        return "NEUTRAL", None, None, None

    ema20 = float(df_h1["close"].ewm(span=20, adjust=False).mean().iloc[-2])
    ema50 = float(df_h1["close"].ewm(span=50, adjust=False).mean().iloc[-2])
    h1_close = float(df_h1["close"].iloc[-2])

    if ema20 > ema50:
        return "BUY", r2(ema20), r2(ema50), r2(h1_close)
    if ema20 < ema50:
        return "SELL", r2(ema20), r2(ema50), r2(h1_close)
    return "NEUTRAL", r2(ema20), r2(ema50), r2(h1_close)


def passes_momentum_guards(
    direction: str,
    latest_price: float,
    df_m5: pd.DataFrame,
    h1_ema20,
    h1_close,
):
    """Prevents entering straight into a fast V-shaped reversal / squeeze."""
    if ENABLE_H1_EMA20_PRICE_FILTER and h1_ema20 is not None:
        if direction == "SELL" and (latest_price > h1_ema20 or (h1_close is not None and h1_close > h1_ema20)):
            return False, f"price {latest_price:.2f} / H1 close {h1_close:.2f} above H1 EMA20 {h1_ema20:.2f}"
        if direction == "BUY" and (latest_price < h1_ema20 or (h1_close is not None and h1_close < h1_ema20)):
            return False, f"price {latest_price:.2f} / H1 close {h1_close:.2f} below H1 EMA20 {h1_ema20:.2f}"

    if ENABLE_ANTI_SQUEEZE_FILTER and len(df_m5) >= (M5_SQUEEZE_LOOKBACK_BARS + 2):
        closed_window = df_m5.iloc[-(M5_SQUEEZE_LOOKBACK_BARS + 1):-1]
        if direction == "SELL":
            recent_low = r2(closed_window["low"].min())
            rally = r2(latest_price - recent_low)
            if rally >= M5_SQUEEZE_THRESHOLD:
                return False, f"bullish squeeze +${rally:.2f} from {recent_low:.2f} in last {M5_SQUEEZE_LOOKBACK_BARS * 5}m"
        else:
            recent_high = r2(closed_window["high"].max())
            drop = r2(recent_high - latest_price)
            if drop >= M5_SQUEEZE_THRESHOLD:
                return False, f"bearish dump -${drop:.2f} from {recent_high:.2f} in last {M5_SQUEEZE_LOOKBACK_BARS * 5}m"

    return True, ""


def is_in_reentry_cooldown(state: dict, direction: str, entry: float):
    """Blocks same-direction re-entries near a recent BE_HIT / SL_HIT."""
    if not ENABLE_REENTRY_COOLDOWN:
        return False, ""

    now_utc = datetime.now(timezone.utc)
    for ex in reversed(state.get("recent_exits", [])):
        if ex.get("reason") not in ("BE_HIT", "SL_HIT"):
            continue
        if ex.get("direction") != direction:
            continue
        raw_closed = ex.get("closed_at_utc")
        if not raw_closed:
            continue
        try:
            closed_dt = datetime.fromisoformat(raw_closed)
            elapsed_min = (now_utc - closed_dt).total_seconds() / 60.0
            if 0 <= elapsed_min <= REENTRY_COOLDOWN_MINUTES:
                prev_entry = r2(ex["entry"])
                if abs(entry - prev_entry) <= REENTRY_PRICE_BAND:
                    return True, (
                        f"cooldown after {ex['reason']} @ {prev_entry:.2f} "
                        f"({elapsed_min:.0f}m ago)"
                    )
        except Exception:
            continue

    return False, ""


def is_valid_fvg_size(gap: Decimal) -> bool:
    """Decimal-safe filter: accepts 1.00 <= gap < 1.57 OR gap > 2.33."""
    g = gap.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return (Decimal("1.00") <= g < Decimal("1.57")) or (g > Decimal("2.33"))


def detect_fvg(df_m5: pd.DataFrame, idx: int):
    """Checks 3-candle FVG ending at closed candle idx (c1=idx-2, c2=idx-1, c3=idx)."""
    if idx < 2:
        return None
    c1 = df_m5.iloc[idx - 2]
    c3 = df_m5.iloc[idx]

    c1_high = Decimal(str(r2(c1["high"])))
    c1_low = Decimal(str(r2(c1["low"])))
    c3_high = Decimal(str(r2(c3["high"])))
    c3_low = Decimal(str(r2(c3["low"])))

    if c3_low > c1_high:
        gap = c3_low - c1_high
        return {
            "direction": "BUY",
            "gap": r2(gap),
            "gap_dec": gap,
            "bar_time": fmt_bar_time(c3["datetime"]),
            "entry": r2(c3["close"]),
        }
    if c3_high < c1_low:
        gap = c1_low - c3_high
        return {
            "direction": "SELL",
            "gap": r2(gap),
            "gap_dec": gap,
            "bar_time": fmt_bar_time(c3["datetime"]),
            "entry": r2(c3["close"]),
        }
    return None


# ==========================================
# ACTIVE TRADE MONITOR & NEWS EXIT
# ==========================================
def close_trade(
    state: dict,
    reason: str,
    exit_price: float,
    pnl: float,
    feed_name: str,
    bar_info: dict = None,
) -> None:
    trade = state["active_trade"]
    entry = r2(trade["entry"])
    exit_price = r2(exit_price)
    pnl = r2(pnl)
    state["daily_pnl"] = r2(state["daily_pnl"] + pnl)

    now_dt = datetime.now(IST)
    now_ist = now_dt.strftime("%Y-%m-%d %H:%M IST")
    close_session = get_trading_session(now_dt)
    entry_session = trade.get("session", close_session)

    bar_time = bar_info["bar_time"] if bar_info else "N/A"
    bar_hl = f"{bar_info['high']:.2f} / {bar_info['low']:.2f}" if bar_info else "N/A"

    if reason in ("BE_HIT", "SL_HIT"):
        state.setdefault("recent_exits", []).append({
            "direction": trade["direction"],
            "entry": entry,
            "reason": reason,
            "closed_at_utc": datetime.now(timezone.utc).isoformat(),
        })

    msg = (
        f"TRADE CLOSED ({reason})\n"
        f"Symbol: {SYMBOL} | Dir: {trade['direction']} | Lot: {FIXED_LOT}\n"
        f"Entry Session: {entry_session} | Close Session: {close_session}\n"
        f"Entry: {entry:.2f} -> Exit: {exit_price:.2f}\n"
        f"Trade P&L: ${pnl:+.2f} | Daily P&L: ${state['daily_pnl']:+.2f}\n"
        f"Feed: {feed_name} | Bar: {bar_time}\n"
        f"Bar H/L: {bar_hl}\n"
        f"Time: {now_ist}"
    )
    print(
        f"Closed trade ({reason}) @ {exit_price:.2f} | P&L: ${pnl:+.2f} | "
        f"Feed: {feed_name} | Bar: {bar_time} | H/L: {bar_hl}"
    )
    send_telegram(msg)
    log_to_sheets({
        "event": "CLOSE",
        "reason": reason,
        "date": now_ist,
        "session": entry_session,
        "close_session": close_session,
        "symbol": SYMBOL,
        "direction": trade["direction"],
        "lot": FIXED_LOT,
        "entry": entry,
        "exit": exit_price,
        "sl": r2(trade["sl"]),
        "tp": r2(trade["tp"]),
        "pnl": pnl,
        "daily_pnl": state["daily_pnl"],
        "feed": feed_name,
        "bar_time": bar_time,
        "bar_high": bar_info["high"] if bar_info else None,
        "bar_low": bar_info["low"] if bar_info else None,
    })
    state["active_trade"] = None


def monitor_active_trade(state: dict, df_m5: pd.DataFrame, news_events: list, feed_name: str) -> None:
    trade = state.get("active_trade")
    if not trade:
        return

    entry = r2(trade["entry"])
    sl = r2(trade["sl"])
    tp = r2(trade["tp"])
    trade["entry"] = entry
    trade["sl"] = sl
    trade["tp"] = tp

    direction = trade["direction"]
    session = trade.get("session", get_trading_session())

    latest = df_m5.iloc[-1]
    latest_info = {
        "bar_time": fmt_bar_time(latest["datetime"]),
        "high": r2(latest["high"]),
        "low": r2(latest["low"]),
        "close": r2(latest["close"]),
    }

    # 1. Auto-close if within ±10 minutes of High-Impact USD news
    news_title, _, _ = get_active_news_window(news_events, NEWS_BLACKOUT_MINUTES)
    if news_title:
        live_price = latest_info["close"]
        raw_pnl = (live_price - entry) * DOLLAR_PER_POINT if direction == "BUY" else (entry - live_price) * DOLLAR_PER_POINT
        close_trade(state, f"NEWS_EXIT: {news_title}", live_price, r2(raw_pnl), feed_name, latest_info)
        return

    # 2. Catch up chronologically across all bars since last check (skip pre-entry signal bar)
    bar_times = df_m5["datetime"].apply(fmt_bar_time)
    last_monitored = trade.get("last_monitored_bar")
    entry_bar_time = trade.get("entry_bar_time")

    if last_monitored:
        bars_to_check = df_m5[bar_times >= last_monitored]
    elif entry_bar_time:
        bars_to_check = df_m5[bar_times > entry_bar_time]
    else:
        # Backwards compatibility for trades opened before this patch
        bars_to_check = df_m5.iloc[-1:]

    if bars_to_check.empty:
        print(f"Waiting for post-entry M5 bar (entry_bar={entry_bar_time}, feed={feed_name}).")
        return

    hit_milestones = trade.setdefault("milestones_hit", [])
    unrealized = 0.0
    last_price = latest_info["close"]

    for _, bar in bars_to_check.iterrows():
        bar_time_str = fmt_bar_time(bar["datetime"])
        high = r2(bar["high"])
        low = r2(bar["low"])
        price = r2(bar["close"])
        bar_info = {"bar_time": bar_time_str, "high": high, "low": low, "close": price}
        trade["last_monitored_bar"] = bar_time_str
        last_price = price

        # Conservative SL-first check
        if direction == "BUY":
            if low <= sl:
                exit_pnl = r2((sl - entry) * DOLLAR_PER_POINT)
                reason = "BE_HIT" if trade.get("be_moved") and abs(exit_pnl) < 0.01 else "SL_HIT"
                close_trade(state, reason, sl, exit_pnl, feed_name, bar_info)
                return
            if high >= tp:
                close_trade(state, "TP_HIT", tp, r2(TP_DOLLARS), feed_name, bar_info)
                return
            unrealized = r2((price - entry) * DOLLAR_PER_POINT)
            peak_profit = r2((high - entry) * DOLLAR_PER_POINT)
        else:
            if high >= sl:
                exit_pnl = r2((entry - sl) * DOLLAR_PER_POINT)
                reason = "BE_HIT" if trade.get("be_moved") and abs(exit_pnl) < 0.01 else "SL_HIT"
                close_trade(state, reason, sl, exit_pnl, feed_name, bar_info)
                return
            if low <= tp:
                close_trade(state, "TP_HIT", tp, r2(TP_DOLLARS), feed_name, bar_info)
                return
            unrealized = r2((entry - price) * DOLLAR_PER_POINT)
            peak_profit = r2((entry - low) * DOLLAR_PER_POINT)

        # Auto-move SL to Breakeven at +$100 profit
        if peak_profit >= BE_TRIGGER_DOLLARS and not trade.get("be_moved"):
            trade["sl"] = entry
            trade["be_moved"] = True
            sl = entry
            now_ist = datetime.now(IST).strftime("%Y-%m-%d %H:%M IST")
            send_telegram(
                f"XAUUSD — SL MOVED TO BREAKEVEN (+${int(BE_TRIGGER_DOLLARS)} Hit)\n"
                f"Direction: {direction} | Entry Session: {session}\n"
                f"Entry: {entry:.2f} | New SL: {sl:.2f} (Cost-to-Cost) | TP: {tp:.2f}\n"
                f"Floating P&L: ${unrealized:+.2f}\n"
                f"Feed: {feed_name} | Bar: {bar_time_str}"
            )
            log_to_sheets({
                "event": "SL_TO_BE",
                "date": now_ist,
                "session": session,
                "symbol": SYMBOL,
                "direction": direction,
                "entry": entry,
                "new_sl": sl,
                "floating_pnl": unrealized,
                "feed": feed_name,
                "bar_time": bar_time_str,
            })

        # Milestone notifications ($50, $70, $100 BE, $125)
        for ms in MILESTONES:
            if peak_profit >= ms and ms not in hit_milestones:
                hit_milestones.append(ms)
                extra = "\nSL has been moved to breakeven automatically." if ms == BE_TRIGGER_DOLLARS else ""
                send_telegram(
                    f"XAUUSD — PROFIT MILESTONE REACHED (+${int(ms)})\n"
                    f"Direction: {direction} | Entry Session: {session}\n"
                    f"Entry: {entry:.2f} | Now: {price:.2f}\n"
                    f"Floating P&L: ${unrealized:+.2f} | SL: {sl:.2f} | TP: {tp:.2f}{extra}\n"
                    f"Feed: {feed_name} | Bar: {bar_time_str}"
                )

    print(
        f"Monitoring open {direction} ({session}) @ {entry:.2f} | Now: {last_price:.2f} | "
        f"SL: {sl:.2f} ({'BE' if trade.get('be_moved') else 'Initial'}) | "
        f"TP: {tp:.2f} | Floating P&L: ${unrealized:+.2f} | Feed: {feed_name}"
    )


# ==========================================
# MAIN RUNNER
# ==========================================
def run() -> None:
    state = load_state()
    news_events = fetch_high_impact_usd_news()

    df_m5, df_h1, feed_name = fetch_market_data(m5_limit=80, h1_limit=120)
    if df_m5.empty or df_h1.empty:
        print(f"Skipping cycle (market data status: {feed_name}).")
        save_state(state)
        return

    latest_price = r2(df_m5.iloc[-1]["close"])
    latest_bar_str = fmt_bar_time(df_m5.iloc[-1]["datetime"])
    trend, h1_ema20, h1_ema50, h1_close = get_h1_trend_details(df_h1)
    session = get_trading_session()
    active = state.get("active_trade")

    ema_info = f"{h1_ema20:.2f}/{h1_ema50:.2f}" if (h1_ema20 is not None and h1_ema50 is not None) else "N/A"
    print(
        f"Status | Feed: {feed_name} | Bar: {latest_bar_str} | Session: {session} | "
        f"Price: {latest_price:.2f} | H1 Trend: {trend} (EMA20/50: {ema_info}) | "
        f"Active: {bool(active)} | Trades Today: {state['daily_trades']} | "
        f"Daily P&L: ${state['daily_pnl']:+.2f}"
    )

    if active:
        monitor_active_trade(state, df_m5, news_events, feed_name)
        save_state(state)
        return

    # Strict ±10 min High-Impact USD news restriction
    news_title, news_time_ist, _ = get_active_news_window(news_events, NEWS_BLACKOUT_MINUTES)
    if news_title:
        print(f"Entry blocked by High-Impact USD news: {news_title} at {news_time_ist} ({session})")
        save_state(state)
        return

    if trend == "NEUTRAL":
        print("H1 EMA 20/50 trend is NEUTRAL; skipping scan.")
        save_state(state)
        return

    opened = False
    start_idx = max(2, len(df_m5) - 1 - FVG_LOOKBACK_CLOSED_BARS)
    closed_bars_range = range(start_idx, len(df_m5) - 1)

    for idx in closed_bars_range:
        fvg = detect_fvg(df_m5, idx)
        if not fvg:
            continue

        bar_id = f"{fvg['bar_time']}_{fvg['direction']}"
        if bar_id in state["triggered_fvgs"] or bar_id in state["rejected_fvgs"]:
            continue

        if fvg["direction"] != trend:
            state["rejected_fvgs"].append(bar_id)
            print(f"Skipped FVG {bar_id}: direction {fvg['direction']} != H1 trend {trend}")
            continue

        if not is_valid_fvg_size(fvg["gap_dec"]):
            state["rejected_fvgs"].append(bar_id)
            print(f"Skipped FVG {bar_id}: gap {fvg['gap']:.2f} outside Strategy C filter")
            continue

        entry = r2(fvg["entry"])
        if fvg["direction"] == "BUY":
            sl = r2(entry - SL_DISTANCE)
            tp = r2(entry + TP_DISTANCE)
            already_invalid = latest_price <= sl or latest_price >= tp
        else:
            sl = r2(entry + SL_DISTANCE)
            tp = r2(entry - TP_DISTANCE)
            already_invalid = latest_price >= sl or latest_price <= tp

        if already_invalid:
            state["rejected_fvgs"].append(bar_id)
            print(f"Skipped FVG {bar_id}: live price {latest_price:.2f} already past SL {sl:.2f} / TP {tp:.2f}")
            continue

        drift = r2(abs(latest_price - entry))
        if MAX_ENTRY_DRIFT_DOLLARS > 0 and drift > MAX_ENTRY_DRIFT_DOLLARS:
            state["rejected_fvgs"].append(bar_id)
            print(
                f"Skipped FVG {bar_id}: stale entry {entry:.2f} vs live {latest_price:.2f} "
                f"(drift ${drift:.2f} > ${MAX_ENTRY_DRIFT_DOLLARS:.2f})"
            )
            continue

        on_cooldown, cd_reason = is_in_reentry_cooldown(state, fvg["direction"], entry)
        if on_cooldown:
            state["rejected_fvgs"].append(bar_id)
            print(f"Skipped FVG {bar_id}: {cd_reason}")
            continue

        mom_ok, mom_reason = passes_momentum_guards(
            fvg["direction"], latest_price, df_m5, h1_ema20, h1_close
        )
        if not mom_ok:
            state["rejected_fvgs"].append(bar_id)
            print(f"Skipped FVG {bar_id}: momentum guard ({mom_reason})")
            continue

        now_dt = datetime.now(IST)
        now_ist = now_dt.strftime("%Y-%m-%d %H:%M IST")
        trade_session = get_trading_session(now_dt)

        state["active_trade"] = {
            "direction": fvg["direction"],
            "entry": entry,
            "sl": sl,
            "tp": tp,
            "fvg_gap": fvg["gap"],
            "entry_bar_time": fvg["bar_time"],
            "last_monitored_bar": None,
            "feed": feed_name,
            "session": trade_session,
            "opened_at": now_ist,
            "be_moved": False,
            "milestones_hit": [],
        }
        state["daily_trades"] += 1
        state["triggered_fvgs"].append(bar_id)
        state["last_checked_bar"] = fvg["bar_time"]

        msg = (
            f"XAUUSD SIGNAL - STRATEGY C FINAL\n"
            f"Direction: {fvg['direction']} | Lot: {FIXED_LOT}\n"
            f"Session: {trade_session}\n"
            f"H1 Trend: {trend} | FVG Gap: {fvg['gap']:.2f}\n"
            f"Entry: {entry:.2f} (Live: {latest_price:.2f})\n"
            f"SL: {sl:.2f} (-${SL_DOLLARS:.0f})\n"
            f"TP: {tp:.2f} (+${TP_DOLLARS:.0f})\n"
            f"Feed: {feed_name} | FVG Bar: {fvg['bar_time']}\n"
            f"Trade #{state['daily_trades']} | {now_ist}"
        )
        print(
            f"OPENED TRADE ({trade_session}): {fvg['direction']} @ {entry:.2f} "
            f"(Live: {latest_price:.2f}, SL: {sl:.2f}, TP: {tp:.2f}, Feed: {feed_name})"
        )
        send_telegram(msg)
        log_to_sheets({
            "event": "OPEN",
            "date": now_ist,
            "session": trade_session,
            "symbol": SYMBOL,
            "direction": fvg["direction"],
            "lot": FIXED_LOT,
            "entry": entry,
            "live_price": latest_price,
            "sl": sl,
            "tp": tp,
            "fvg_gap": fvg["gap"],
            "h1_trend": trend,
            "feed": feed_name,
            "fvg_bar_time": fvg["bar_time"],
        })
        opened = True
        break

    if not opened:
        print(f"Scan complete ({session}, {feed_name}): no valid Strategy C Final FVG setup.")

    save_state(state)


if __name__ == "__main__":
    run()
