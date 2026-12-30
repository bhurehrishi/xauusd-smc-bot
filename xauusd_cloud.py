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
TWELVEDATA_API_KEY = os.getenv("TWELVEDATA_API_KEY", "").strip()
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
GSHEET_WEBHOOK_URL = os.getenv("GSHEET_WEBHOOK_URL", "").strip()

SYMBOL = "XAU/USD"
IST = ZoneInfo("Asia/Kolkata")
STATE_FILE = "signal_state.json"
NEWS_CACHE_FILE = "news_cache.json"

# Strategy C Final Parameters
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

# News Filter Parameters (±10 min blackout for entry & active-trade exit)
NEWS_BLACKOUT_MINUTES = 10
NEWS_CACHE_TTL_HOURS = 6
MAX_REJECTED_FVGS = 100
FOREX_FACTORY_JSON_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"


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

    state["triggered_fvgs"] = state.get("triggered_fvgs", [])[-100:]
    state["rejected_fvgs"] = state.get("rejected_fvgs", [])[-MAX_REJECTED_FVGS:]
    return state


def save_state(state: dict) -> None:
    state["triggered_fvgs"] = state.get("triggered_fvgs", [])[-100:]
    state["rejected_fvgs"] = state.get("rejected_fvgs", [])[-MAX_REJECTED_FVGS:]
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
# MARKET DATA (TWELVEDATA)
# ==========================================
def fetch_candles(interval: str, outputsize: int = 120) -> pd.DataFrame:
    if not TWELVEDATA_API_KEY:
        print("TWELVEDATA_API_KEY is empty or missing in environment.")
        return pd.DataFrame()

    url = "https://api.twelvedata.com/time_series"
    params = {
        "symbol": SYMBOL,
        "interval": interval,
        "outputsize": outputsize,
        "apikey": TWELVEDATA_API_KEY,
        "timezone": "Asia/Kolkata",
    }
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, timeout=12)
            data = r.json()
            if "values" not in data:
                print(f"TwelveData error ({interval}): {data}")
                return pd.DataFrame()
            df = pd.DataFrame(data["values"])
            for col in ["open", "high", "low", "close"]:
                df[col] = df[col].astype(float)
            df["datetime"] = pd.to_datetime(df["datetime"])
            df = df.sort_values("datetime").reset_index(drop=True)
            return df
        except requests.exceptions.RequestException as e:
            print(f"TwelveData fetch attempt {attempt + 1}/3 failed: {e}")
            time.sleep(2)
    return pd.DataFrame()


# ==========================================
# STRATEGY C FINAL INDICATORS & FILTERS
# ==========================================
def get_h1_trend(df_h1: pd.DataFrame) -> str:
    if len(df_h1) < 55:
        return "NEUTRAL"
    ema20 = df_h1["close"].ewm(span=20, adjust=False).mean().iloc[-2]
    ema50 = df_h1["close"].ewm(span=50, adjust=False).mean().iloc[-2]
    if ema20 > ema50:
        return "BUY"
    if ema20 < ema50:
        return "SELL"
    return "NEUTRAL"


def is_valid_fvg_size(gap: Decimal) -> bool:
    """Decimal-safe filter: accepts 1.00 <= gap < 1.57 OR gap > 2.33"""
    g = gap.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return (Decimal("1.00") <= g < Decimal("1.57")) or (g > Decimal("2.33"))


def detect_fvg(df_m5: pd.DataFrame, idx: int):
    """Checks 3-candle FVG ending at closed candle idx (c1=idx-2, c2=idx-1, c3=idx)."""
    if idx < 2:
        return None
    c1 = df_m5.iloc[idx - 2]
    c3 = df_m5.iloc[idx]

    c1_high = Decimal(str(c1["high"]))
    c1_low = Decimal(str(c1["low"]))
    c3_high = Decimal(str(c3["high"]))
    c3_low = Decimal(str(c3["low"]))

    if c3_low > c1_high:
        gap = c3_low - c1_high
        return {
            "direction": "BUY",
            "gap": float(gap),
            "gap_dec": gap,
            "bar_time": str(c3["datetime"]),
            "entry": float(c3["close"]),
        }
    if c3_high < c1_low:
        gap = c1_low - c3_high
        return {
            "direction": "SELL",
            "gap": float(gap),
            "gap_dec": gap,
            "bar_time": str(c3["datetime"]),
            "entry": float(c3["close"]),
        }
    return None


# ==========================================
# ACTIVE TRADE MONITOR & NEWS EXIT
# ==========================================
def close_trade(state: dict, reason: str, exit_price: float, pnl: float) -> None:
    trade = state["active_trade"]
    state["daily_pnl"] = round(state["daily_pnl"] + pnl, 2)
    now_dt = datetime.now(IST)
    now_ist = now_dt.strftime("%Y-%m-%d %H:%M IST")
    session = trade.get("session", get_trading_session(now_dt))

    msg = (
        f"TRADE CLOSED ({reason})\n"
        f"Symbol: {SYMBOL} | Dir: {trade['direction']} | Lot: {FIXED_LOT}\n"
        f"Session: {session}\n"
        f"Entry: {trade['entry']:.2f} -> Exit: {exit_price:.2f}\n"
        f"Trade P&L: ${pnl:+.2f} | Daily P&L: ${state['daily_pnl']:+.2f}\n"
        f"Time: {now_ist}"
    )
    print(f"Closed trade ({reason}) @ {exit_price:.2f} | P&L: ${pnl:+.2f} | Session: {session}")
    send_telegram(msg)
    log_to_sheets({
        "event": "CLOSE",
        "reason": reason,
        "date": now_ist,
        "session": session,
        "symbol": SYMBOL,
        "direction": trade["direction"],
        "lot": FIXED_LOT,
        "entry": trade["entry"],
        "exit": exit_price,
        "sl": trade["sl"],
        "tp": trade["tp"],
        "pnl": round(pnl, 2),
        "daily_pnl": state["daily_pnl"],
    })
    state["active_trade"] = None


def monitor_active_trade(state: dict, df_m5: pd.DataFrame, news_events: list) -> None:
    trade = state.get("active_trade")
    if not trade:
        return

    latest = df_m5.iloc[-1]
    high = float(latest["high"])
    low = float(latest["low"])
    price = float(latest["close"])
    direction = trade["direction"]
    entry = trade["entry"]
    sl = trade["sl"]
    tp = trade["tp"]
    session = trade.get("session", get_trading_session())

    # 1. Auto-close if within ±10 minutes of High-Impact USD news
    news_title, news_time_ist, delta_min = get_active_news_window(news_events, NEWS_BLACKOUT_MINUTES)
    if news_title:
        pnl = (price - entry) * DOLLAR_PER_POINT if direction == "BUY" else (entry - price) * DOLLAR_PER_POINT
        close_trade(state, f"NEWS_EXIT: {news_title}", price, round(pnl, 2))
        return

    # 2. Check SL / TP hit (calculates actual SL-to-entry PnL so BE = $0.00)
    if direction == "BUY":
        if low <= sl:
            exit_pnl = (sl - entry) * DOLLAR_PER_POINT
            reason = "BE_HIT" if trade.get("be_moved") and abs(exit_pnl) < 0.01 else "SL_HIT"
            close_trade(state, reason, sl, round(exit_pnl, 2))
            return
        if high >= tp:
            close_trade(state, "TP_HIT", tp, TP_DOLLARS)
            return
        unrealized = (price - entry) * DOLLAR_PER_POINT
        peak_profit = (high - entry) * DOLLAR_PER_POINT
    else:
        if high >= sl:
            exit_pnl = (entry - sl) * DOLLAR_PER_POINT
            reason = "BE_HIT" if trade.get("be_moved") and abs(exit_pnl) < 0.01 else "SL_HIT"
            close_trade(state, reason, sl, round(exit_pnl, 2))
            return
        if low <= tp:
            close_trade(state, "TP_HIT", tp, TP_DOLLARS)
            return
        unrealized = (entry - price) * DOLLAR_PER_POINT
        peak_profit = (entry - low) * DOLLAR_PER_POINT

    # 3. Automatically move SL to Breakeven at +$100 profit
    if peak_profit >= BE_TRIGGER_DOLLARS and not trade.get("be_moved"):
        trade["sl"] = entry
        trade["be_moved"] = True
        sl = entry
        now_ist = datetime.now(IST).strftime("%Y-%m-%d %H:%M IST")
        send_telegram(
            f"XAUUSD — SL MOVED TO BREAKEVEN (+${int(BE_TRIGGER_DOLLARS)} Hit)\n"
            f"Direction: {direction} | Session: {session}\n"
            f"Entry: {entry:.2f} | New SL: {sl:.2f} (Cost-to-Cost) | TP: {tp:.2f}\n"
            f"Floating P&L: ${unrealized:+.2f}"
        )
        log_to_sheets({
            "event": "SL_TO_BE",
            "date": now_ist,
            "session": session,
            "symbol": SYMBOL,
            "direction": direction,
            "entry": entry,
            "new_sl": sl,
            "floating_pnl": round(unrealized, 2),
        })

    print(
        f"Monitoring open {direction} ({session}) @ {entry:.2f} | Now: {price:.2f} | "
        f"SL: {sl:.2f} ({'BE' if trade.get('be_moved') else 'Initial'}) | "
        f"TP: {tp:.2f} | Floating P&L: ${unrealized:+.2f}"
    )

    # 4. Milestone notifications ($50, $70, $100 BE, $125)
    hit_milestones = trade.setdefault("milestones_hit", [])
    for ms in MILESTONES:
        if peak_profit >= ms and ms not in hit_milestones:
            hit_milestones.append(ms)
            extra = "\nSL has been moved to breakeven automatically." if ms == BE_TRIGGER_DOLLARS else ""
            send_telegram(
                f"XAUUSD — PROFIT MILESTONE REACHED (+${int(ms)})\n"
                f"Direction: {direction} | Session: {session}\n"
                f"Entry: {entry:.2f} | Now: {price:.2f}\n"
                f"Floating P&L: ${unrealized:+.2f} | SL: {sl:.2f} | TP: {tp:.2f}{extra}"
            )


# ==========================================
# MAIN RUNNER
# ==========================================
def run() -> None:
    state = load_state()
    news_events = fetch_high_impact_usd_news()

    df_m5 = fetch_candles("5min", outputsize=60)
    df_h1 = fetch_candles("1h", outputsize=100)
    if df_m5.empty or df_h1.empty:
        print("Missing market data; skipping this cycle.")
        save_state(state)
        return

    latest_price = float(df_m5.iloc[-1]["close"])
    trend = get_h1_trend(df_h1)
    session = get_trading_session()
    active = state.get("active_trade")
    print(
        f"Status | Session: {session} | Price: {latest_price:.2f} | H1 Trend: {trend} | "
        f"Active Trade: {bool(active)} | Trades Today: {state['daily_trades']} | "
        f"Daily P&L: ${state['daily_pnl']:+.2f}"
    )

    if active:
        monitor_active_trade(state, df_m5, news_events)
        save_state(state)
        return

    # Strict ±10 min High-Impact USD news restriction
    news_title, news_time_ist, delta_min = get_active_news_window(news_events, NEWS_BLACKOUT_MINUTES)
    if news_title:
        print(f"Entry blocked by High-Impact USD news: {news_title} at {news_time_ist} ({session})")
        save_state(state)
        return

    if trend == "NEUTRAL":
        print("H1 EMA 20/50 trend is NEUTRAL; skipping scan.")
        save_state(state)
        return

    opened = False
    closed_bars_range = range(max(2, len(df_m5) - 6), len(df_m5) - 1)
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

        entry = fvg["entry"]
        if fvg["direction"] == "BUY":
            sl = round(entry - SL_DISTANCE, 2)
            tp = round(entry + TP_DISTANCE, 2)
        else:
            sl = round(entry + SL_DISTANCE, 2)
            tp = round(entry - TP_DISTANCE, 2)

        now_dt = datetime.now(IST)
        now_ist = now_dt.strftime("%Y-%m-%d %H:%M IST")
        trade_session = get_trading_session(now_dt)

        state["active_trade"] = {
            "direction": fvg["direction"],
            "entry": entry,
            "sl": sl,
            "tp": tp,
            "fvg_gap": fvg["gap"],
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
            f"Entry: {entry:.2f}\n"
            f"SL: {sl:.2f} (-${SL_DOLLARS:.0f})\n"
            f"TP: {tp:.2f} (+${TP_DOLLARS:.0f})\n"
            f"Trade #{state['daily_trades']} | {now_ist}"
        )
        print(f"OPENED TRADE ({trade_session}): {fvg['direction']} @ {entry:.2f} (SL: {sl:.2f}, TP: {tp:.2f})")
        send_telegram(msg)
        log_to_sheets({
            "event": "OPEN",
            "date": now_ist,
            "session": trade_session,
            "symbol": SYMBOL,
            "direction": fvg["direction"],
            "lot": FIXED_LOT,
            "entry": entry,
            "sl": sl,
            "tp": tp,
            "fvg_gap": round(fvg["gap"], 2),
            "h1_trend": trend,
        })
        opened = True
        break

    if not opened:
        print(f"Scan complete ({session}): no valid Strategy C Final FVG setup on recent M5 candles.")

    save_state(state)


if __name__ == "__main__":
    run()
