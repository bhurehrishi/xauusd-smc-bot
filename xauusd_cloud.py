import os
import json
import hashlib
from decimal import Decimal
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import requests
import pandas as pd

# ==========================================================
# CONFIGURATION (Read from GitHub Secrets)
# ==========================================================
ACCOUNT_BALANCE = float(os.getenv("ACCOUNT_BALANCE", "5000"))

# Strategy C Final — Exclude Weak FVG Range (Fixed Risk Management)
FIXED_LOT_SIZE = 0.05
CONTRACT_SIZE = 100.0          # 100 oz per lot -> $5.00 per $1.00 XAUUSD move
POINT_VALUE_USD = FIXED_LOT_SIZE * CONTRACT_SIZE  # $5.00 per $1 move
RISK_PER_TRADE_USD = 50.0      # $50 fixed stop-loss
REWARD_PER_TRADE_USD = 150.0   # $150 fixed take-profit
SL_PRICE_DISTANCE = Decimal("10.00")
TP_PRICE_DISTANCE = Decimal("30.00")
REWARD_RATIO = 3.0             # 1:3 R:R

MAX_TRADES_PER_DAY = 2
MAX_SIMULTANEOUS_TRADES = 1
MAX_DAILY_LOSS_USD = 100.0
DAILY_PROFIT_TARGET_USD = 100.0
EST_ROUND_TRIP_COST_USD = 1.40

# H1 Trend Filter
H1_EMA_FAST = 20
H1_EMA_SLOW = 50

# M5 FVG Exclusion Filter (Decimal-safe)
FVG_MIN_SIZE = Decimal("1.00")
FVG_EXCLUDE_LOW = Decimal("1.57")
FVG_EXCLUDE_HIGH = Decimal("2.33")

# Profit Milestone Alerts (Informational Only — NO SL Modification)
PROFIT_MILESTONES_USD = [50.0, 70.0, 100.0, 125.0]
BE_ALERT_THRESHOLD_USD = 100.0

STALE_SECONDS = 900            # 15 min tolerance for free REST API delay

# GitHub Secrets
TWELVEDATA_API_KEY = os.getenv("TWELVEDATA_API_KEY", "")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
GSHEET_WEBHOOK_URL = os.getenv("GSHEET_WEBHOOK_URL", "")

IST = ZoneInfo("Asia/Kolkata")
TRADING_DAY_TZ = timezone.utc
STATE_FILE = "signal_state.json"


# ==========================================================
# STATE & HELPERS
# ==========================================================
def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r") as f:
            state = json.load(f)
    else:
        state = {}
    state.setdefault("sent_keys", [])
    state.setdefault("daily_trades", {})
    state.setdefault("daily_pnl", {})
    state.setdefault("daily_net_pnl", {})
    state.setdefault("daily_limit_notified", {})
    state.setdefault("active_trade", None)
    state.setdefault("consecutive_losses", 0)
    state.setdefault("peak_equity", ACCOUNT_BALANCE)
    state.setdefault("current_equity", ACCOUNT_BALANCE)
    state.setdefault("rejected_weak_fvgs", [])
    return state


def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


def make_signal_id(direction, signal_time_iso):
    raw = f"STRATC_FINAL|{direction}|{signal_time_iso}"
    return "CF-" + hashlib.sha256(raw.encode()).hexdigest()[:8].upper()


def is_market_open(now_utc):
    wd = now_utc.weekday()
    if wd == 5:
        return False
    if wd == 4 and now_utc.hour >= 22:
        return False
    if wd == 6 and now_utc.hour < 22:
        return False
    return True


def is_fvg_size_valid(fvg_size_dec: Decimal) -> bool:
    """
    Decimal-safe FVG exclusion filter:
    Accept ONLY when: 1.00 <= FVG size < 1.57 OR FVG size > 2.33
    Reject below $1.00 and between $1.57 and $2.33 inclusive.
    """
    return (FVG_MIN_SIZE <= fvg_size_dec < FVG_EXCLUDE_LOW) or (fvg_size_dec > FVG_EXCLUDE_HIGH)


def fetch_candles(interval, outputsize=100, drop_forming_seconds=300):
    url = (
        f"https://api.twelvedata.com/time_series"
        f"?symbol=XAU/USD&interval={interval}&outputsize={outputsize}&timezone=UTC&apikey={TWELVEDATA_API_KEY}"
    )
    r = requests.get(url, timeout=15)
    r.raise_for_status()
    data = r.json()
    if "values" not in data:
        raise RuntimeError(f"TwelveData error ({interval}): {data.get('message', data)}")

    df = pd.DataFrame(data["values"])
    df["time"] = pd.to_datetime(df["datetime"], utc=True)
    for col in ["open", "high", "low", "close"]:
        df[col] = df[col].astype(float)
    df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)

    # Drop forming candle (completed candles only)
    now_utc = datetime.now(timezone.utc)
    if len(df) > 2 and (now_utc - df.iloc[-1]["time"]).total_seconds() < drop_forming_seconds:
        df = df.iloc[:-1].reset_index(drop=True)
    return df[["time", "open", "high", "low", "close"]]


def compute_h1_trend(df_h1):
    """Calculate EMA 20 and EMA 50 on completed H1 candles."""
    d = df_h1.copy()
    d["ema20"] = d["close"].ewm(span=H1_EMA_FAST, adjust=False).mean()
    d["ema50"] = d["close"].ewm(span=H1_EMA_SLOW, adjust=False).mean()
    last = d.iloc[-1]
    ema20 = float(last["ema20"])
    ema50 = float(last["ema50"])
    if ema20 > ema50:
        trend = "BUY"
    elif ema20 < ema50:
        trend = "SELL"
    else:
        trend = "FLAT"
    return trend, ema20, ema50, last["time"]


def detect_m5_fvg(c1, c2, c3):
    """
    Detect 3-candle Fair Value Gap on completed M5 candles using Decimal-safe math.
    Bullish FVG: Candle 3 Low > Candle 1 High
    Bearish FVG: Candle 3 High < Candle 1 Low
    """
    c1_h = Decimal(str(c1["high"]))
    c1_l = Decimal(str(c1["low"]))
    c3_h = Decimal(str(c3["high"]))
    c3_l = Decimal(str(c3["low"]))

    if c3_l > c1_h:
        return "BUY", (c3_l - c1_h)
    if c3_h < c1_l:
        return "SELL", (c1_l - c3_h)
    return None, Decimal("0")


def send_telegram(message):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("Telegram credentials missing; printing message:\n", message)
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": message}, timeout=10)


def log_to_sheet(record):
    if GSHEET_WEBHOOK_URL:
        try:
            requests.post(GSHEET_WEBHOOK_URL, json=record, timeout=10)
        except Exception:
            pass


def close_active_trade(state, exit_price, exit_reason, exit_time_utc, day_key):
    trade = state["active_trade"]
    direction = trade["direction"]
    entry = float(trade["entry"])
    price_diff = (exit_price - entry) if direction == "BUY" else (entry - exit_price)
    gross_pnl = round(price_diff * POINT_VALUE_USD, 2)
    net_pnl = round(gross_pnl - EST_ROUND_TRIP_COST_USD, 2)

    entry_dt = datetime.fromisoformat(trade["entry_time_utc"])
    duration_min = int((exit_time_utc - entry_dt).total_seconds() // 60)

    # Update daily P&L and equity/drawdown state
    state["daily_pnl"][day_key] = round(state["daily_pnl"].get(day_key, 0.0) + gross_pnl, 2)
    state["daily_net_pnl"][day_key] = round(state["daily_net_pnl"].get(day_key, 0.0) + net_pnl, 2)
    state["current_equity"] = round(state["current_equity"] + net_pnl, 2)
    if state["current_equity"] > state["peak_equity"]:
        state["peak_equity"] = state["current_equity"]
    drawdown = round(state["current_equity"] - state["peak_equity"], 2)

    if gross_pnl < 0:
        state["consecutive_losses"] = state.get("consecutive_losses", 0) + 1
    elif gross_pnl > 0:
        state["consecutive_losses"] = 0

    now_ist = datetime.now(IST)
    icon = "✅" if gross_pnl > 0 else ("🛑" if gross_pnl < 0 else "⚪")
    msg = (
        f"{icon} XAUUSD — TRADE CLOSED ({exit_reason})\n\n"
        f"Direction: {direction} | ID: {trade['signal_id']}\n"
        f"Entry: {entry:.3f} | Exit: {exit_price:.3f}\n"
        f"Gross P&L: ${gross_pnl:.2f} | Net P&L: ${net_pnl:.2f}\n"
        f"Max Floating Profit (MFE): ${trade['max_fav_usd']:.2f}\n"
        f"Max Adverse Excursion (MAE): ${trade['max_adv_usd']:.2f}\n"
        f"Duration: {duration_min} min\n"
        f"Daily Gross P&L: ${state['daily_pnl'][day_key]:.2f}\n"
        f"Consecutive Losses: {state['consecutive_losses']}\n"
        f"Current Drawdown: ${drawdown:.2f}\n"
        f"Time: {now_ist.strftime('%Y-%m-%d %H:%M IST')}"
    )
    send_telegram(msg)

    log_to_sheet({
        "event": "TRADE_CLOSED",
        "strategy": "STRATEGY_C_FINAL",
        "signal_id": trade["signal_id"],
        "direction": direction,
        "entry_time_utc": trade["entry_time_utc"],
        "exit_time_utc": exit_time_utc.isoformat(),
        "entry": entry,
        "sl": trade["sl"],
        "tp": trade["tp"],
        "exit_price": round(exit_price, 3),
        "exit_reason": exit_reason,
        "fvg_size": trade["fvg_size"],
        "h1_ema20": trade["h1_ema20"],
        "h1_ema50": trade["h1_ema50"],
        "max_floating_profit_usd": round(trade["max_fav_usd"], 2),
        "max_adverse_excursion_usd": round(trade["max_adv_usd"], 2),
        "duration_min": duration_min,
        "gross_pnl": gross_pnl,
        "net_pnl": net_pnl,
        "consecutive_losses": state["consecutive_losses"],
        "drawdown_usd": drawdown,
        "time_ist": now_ist.isoformat(),
    })

    state["active_trade"] = None

    # Daily limit notification
    d_pnl = state["daily_pnl"][day_key]
    if (d_pnl <= -MAX_DAILY_LOSS_USD or d_pnl >= DAILY_PROFIT_TARGET_USD) and not state["daily_limit_notified"].get(day_key):
        limit_type = "LOSS LIMIT (-$100)" if d_pnl <= -MAX_DAILY_LOSS_USD else "PROFIT TARGET (+$100)"
        send_telegram(
            f"⛔ XAUUSD — DAILY TRADING LIMIT REACHED\n"
            f"Limit: {limit_type}\n"
            f"Daily Realised Gross P&L: ${d_pnl:.2f}\n"
            f"New entries halted for {day_key} (UTC)."
        )
        state["daily_limit_notified"][day_key] = True

    save_state(state)


def monitor_active_trade(state, curr_bar, now_utc, day_key):
    """
    Monitors active virtual trade:
    - Tracks MFE/MAE
    - Sends informational milestone alerts at $50, $70, $100 (+$100 BE alert), $125 (NO SL move)
    - Checks SL / TP / End-of-day closure
    """
    trade = state["active_trade"]
    if not trade:
        return

    entry_day = datetime.fromisoformat(trade["entry_time_utc"]).astimezone(TRADING_DAY_TZ).strftime("%Y-%m-%d")
    bar_time = curr_bar["time"]
    h = float(curr_bar["high"])
    l = float(curr_bar["low"])
    c = float(curr_bar["close"])
    direction = trade["direction"]
    entry = float(trade["entry"])
    sl = float(trade["sl"])
    tp = float(trade["tp"])

    # End-of-day virtual trade closure if UTC trading day rolled over
    if day_key != entry_day:
        close_active_trade(state, c, "EOD", bar_time, entry_day)
        return

    if direction == "BUY":
        fav_usd = max(0.0, (h - entry) * POINT_VALUE_USD)
        adv_usd = max(0.0, (entry - l) * POINT_VALUE_USD)
        sl_hit = l <= sl
        tp_hit = h >= tp
    else:
        fav_usd = max(0.0, (entry - l) * POINT_VALUE_USD)
        adv_usd = max(0.0, (h - entry) * POINT_VALUE_USD)
        sl_hit = h >= sl
        tp_hit = l <= tp

    trade["max_fav_usd"] = max(trade.get("max_fav_usd", 0.0), fav_usd)
    trade["max_adv_usd"] = max(trade.get("max_adv_usd", 0.0), adv_usd)

    # Profit Milestone Notifications (Informational Only — DO NOT move SL)
    sent_milestones = trade.setdefault("sent_milestones", [])
    now_ist = datetime.now(IST)
    for m in PROFIT_MILESTONES_USD:
        if trade["max_fav_usd"] >= m and m not in sent_milestones:
            extra = ""
            if m == BE_ALERT_THRESHOLD_USD:
                extra = "\n🔔 $100 BE ALERT: Floating profit hit $100 (Manual Cost-to-Cost SL option — SL NOT moved automatically)."
            send_telegram(
                f"📈 XAUUSD — PROFIT MILESTONE REACHED (+${int(m)})\n"
                f"Direction: {direction} | ID: {trade['signal_id']}\n"
                f"Entry: {entry:.3f} | Max Floating: ${trade['max_fav_usd']:.2f}\n"
                f"SL: {sl:.3f} (Unchanged) | TP: {tp:.3f}{extra}\n"
                f"Time: {now_ist.strftime('%Y-%m-%d %H:%M IST')}"
            )
            sent_milestones.append(m)

    if sl_hit and tp_hit:
        # Conservative rule: assume SL hit first
        close_active_trade(state, sl, "SL (Same Bar)", bar_time, day_key)
    elif sl_hit:
        close_active_trade(state, sl, "SL", bar_time, day_key)
    elif tp_hit:
        close_active_trade(state, tp, "TP", bar_time, day_key)
    else:
        save_state(state)


# ==========================================================
# MAIN ENTRYPOINT
# ==========================================================
def run():
    now_utc = datetime.now(TRADING_DAY_TZ)
    if not is_market_open(now_utc):
        print("Market closed (weekend).")
        return

    df_m5 = fetch_candles("5min", outputsize=100, drop_forming_seconds=300)
    df_h1 = fetch_candles("1h", outputsize=100, drop_forming_seconds=3600)

    if len(df_m5) < 5 or len(df_h1) < H1_EMA_SLOW + 2:
        print("Not enough completed candles to evaluate Strategy C Final.")
        return

    age_sec = (now_utc - df_m5.iloc[-1]["time"]).total_seconds()
    if age_sec > STALE_SECONDS:
        print(f"Stale M5 data ({age_sec:.0f}s old). Skipping.")
        return

    state = load_state()
    now_ist = datetime.now(IST)
    day_key = now_utc.strftime("%Y-%m-%d")

    # 1. Monitor existing active trade first
    if state.get("active_trade") is not None:
        monitor_active_trade(state, df_m5.iloc[-1], now_utc, day_key)
        if state.get("active_trade") is not None:
            print("Active trade still open (max 1 simultaneous trade).")
            return

    # 2. Enforce daily limits
    trades_today = state["daily_trades"].get(day_key, 0)
    daily_pnl = state["daily_pnl"].get(day_key, 0.0)

    if trades_today >= MAX_TRADES_PER_DAY:
        print(f"Daily trade limit reached ({trades_today}/{MAX_TRADES_PER_DAY}).")
        return
    if daily_pnl <= -MAX_DAILY_LOSS_USD:
        print(f"Daily gross loss limit reached (${daily_pnl:.2f}).")
        return
    if daily_pnl >= DAILY_PROFIT_TARGET_USD:
        print(f"Daily gross profit target reached (${daily_pnl:.2f}).")
        return

    # 3. H1 Trend Confirmation (completed H1 candles)
    h1_trend, ema20, ema50, h1_time = compute_h1_trend(df_h1)
    if h1_trend == "FLAT":
        print("H1 EMA 20 == EMA 50. No trade.")
        return

    # 4. M5 3-Candle FVG Detection (completed M5 candles c1, c2, c3)
    c1, c2, c3 = df_m5.iloc[-3], df_m5.iloc[-2], df_m5.iloc[-1]
    fvg_dir, fvg_size_dec = detect_m5_fvg(c1, c2, c3)
    if fvg_dir is None:
        print(f"WAIT: No M5 FVG on {c3['time'].isoformat()}")
        return

    # Trend alignment check
    if fvg_dir != h1_trend:
        print(f"WAIT: M5 FVG ({fvg_dir}) opposes H1 trend ({h1_trend}).")
        return

    # 5. Mandatory Decimal-safe FVG exclusion filter
    if not is_fvg_size_valid(fvg_size_dec):
        reason = f"Rejected weak FVG ${fvg_size_dec:.3f} (allowed: 1.00<=size<1.57 or >2.33)"
        print(reason)
        state["rejected_weak_fvgs"].append({
            "time_utc": c3["time"].isoformat(),
            "direction": fvg_dir,
            "fvg_size": float(fvg_size_dec),
        })
        save_state(state)
        return

    # 6. Duplicate signal protection
    sig_time_iso = c3["time"].isoformat()
    signal_id = make_signal_id(fvg_dir, sig_time_iso)
    if signal_id in state["sent_keys"]:
        print(f"Duplicate signal {signal_id}. Skipping.")
        return

    # 7. Calculate fixed SL / TP from entry price (next M5 open approximated by latest completed close)
    entry_dec = Decimal(str(round(float(c3["close"]), 3)))
    if fvg_dir == "BUY":
        sl_dec = entry_dec - SL_PRICE_DISTANCE
        tp_dec = entry_dec + TP_PRICE_DISTANCE
        trend_label = "Bullish"
    else:
        sl_dec = entry_dec + SL_PRICE_DISTANCE
        tp_dec = entry_dec - TP_PRICE_DISTANCE
        trend_label = "Bearish"

    entry_price = float(entry_dec)
    sl_price = float(sl_dec)
    tp_price = float(tp_dec)
    trade_num = trades_today + 1

    # Persist state before notification
    state["sent_keys"].append(signal_id)
    state["daily_trades"][day_key] = trade_num
    state["active_trade"] = {
        "signal_id": signal_id,
        "direction": fvg_dir,
        "entry": entry_price,
        "sl": sl_price,
        "tp": tp_price,
        "fvg_size": float(fvg_size_dec),
        "h1_ema20": round(ema20, 3),
        "h1_ema50": round(ema50, 3),
        "entry_time_utc": c3["time"].isoformat(),
        "max_fav_usd": 0.0,
        "max_adv_usd": 0.0,
        "sent_milestones": [],
    }
    save_state(state)

    msg = (
        f"🚨 XAUUSD — STRATEGY C FINAL\n\n"
        f"Direction: {fvg_dir} Entry: {entry_price:.3f} Stop-loss: {sl_price:.3f} Take-profit: {tp_price:.3f} "
        f"Lot size: {FIXED_LOT_SIZE:.2f} Risk: ${RISK_PER_TRADE_USD:.0f} Reward: ${REWARD_PER_TRADE_USD:.0f} Risk-reward: 1:{REWARD_RATIO:.0f}\n\n"
        f"H1 Trend: {trend_label} EMA 20: {ema20:.3f} EMA 50: {ema50:.3f} "
        f"M5 FVG Size: ${fvg_size_dec:.3f} FVG Filter: PASSED\n\n"
        f"Trade: {trade_num}/{MAX_TRADES_PER_DAY} Daily P&L: ${daily_pnl:.2f} Time: {now_ist.strftime('%Y-%m-%d %H:%M IST')}"
    )
    send_telegram(msg)
    log_to_sheet({
        "event": "ENTRY_SIGNAL",
        "strategy": "STRATEGY_C_FINAL",
        "signal_id": signal_id,
        "direction": fvg_dir,
        "entry": entry_price,
        "sl": sl_price,
        "tp": tp_price,
        "lot": FIXED_LOT_SIZE,
        "fvg_size": float(fvg_size_dec),
        "h1_ema20": round(ema20, 3),
        "h1_ema50": round(ema50, 3),
        "trade_num": trade_num,
        "daily_pnl": daily_pnl,
        "time_ist": now_ist.isoformat(),
    })
    print(f"SENT: {fvg_dir} @ {entry_price:.3f} | FVG ${fvg_size_dec:.3f} | ID {signal_id}")


if __name__ == "__main__":
    run()
