import os
import json
import math
import hashlib
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import requests
import numpy as np
import pandas as pd

# ==========================================================
# CONFIGURATION (Read from GitHub Secrets)
# ==========================================================
ACCOUNT_BALANCE = float(os.getenv("ACCOUNT_BALANCE", "5000"))

# Reconciled Prop-Safe Risk Limits (Variant #5)
RISK_PER_TRADE_USD = 25.0      # $25 max risk per trade (0.5% on $5,000)
REWARD_RATIO = 2.0             # 1:2 R:R ($50 gross target before costs)
MAX_TRADES_PER_DAY = 1         # 1 trade per day max
MAX_DAILY_LOSS_USD = 25.0
DAILY_PROFIT_TARGET_USD = 50.0

# Strategy: Bollinger Bands Reversal (M5)
BB_PERIOD = 20
BB_STD = 2.0
ATR_PERIOD = 14
ATR_SL_MULT = 1.5
MIN_ATR_USD = 3.50             # Skip low-volatility candles (reconciled Q1 bleed)

# Cost & Execution Assumptions
CONTRACT_SIZE = 100.0
DEFAULT_SPREAD = 0.20          # USD
DEFAULT_SLIPPAGE = 0.10        # USD
COMMISSION_PER_LOT = 7.0       # USD round-turn
LOT_STEP = 0.01
MIN_LOT = 0.01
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
    return state


def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


def make_signal_id(direction, signal_time_iso):
    raw = f"BB5|{direction}|{signal_time_iso}"
    return "BB-" + hashlib.sha256(raw.encode()).hexdigest()[:8].upper()


def is_market_open(now_utc):
    wd = now_utc.weekday()
    if wd == 5:
        return False
    if wd == 4 and now_utc.hour >= 22:
        return False
    if wd == 6 and now_utc.hour < 22:
        return False
    return True


def is_blocked_session(candle_time_utc):
    # Skip Sunday (weekday == 6) and Late NY / Rollover (21:00-23:59 UTC / 02:30-05:29 IST)
    if candle_time_utc.weekday() == 6:
        return True
    if candle_time_utc.hour >= 21:
        return True
    return False


def calculate_lot_size(sl_dist):
    loss_per_lot = (sl_dist + DEFAULT_SPREAD + DEFAULT_SLIPPAGE) * CONTRACT_SIZE + COMMISSION_PER_LOT
    if loss_per_lot <= 0:
        return 0.0, 0.0, "Invalid SL distance"
    raw_lot = RISK_PER_TRADE_USD / loss_per_lot
    lot = round(math.floor(raw_lot / LOT_STEP) * LOT_STEP, 2)
    if lot < MIN_LOT:
        min_risk = loss_per_lot * MIN_LOT
        return 0.0, min_risk, f"Min lot {MIN_LOT} risk (${min_risk:.2f}) exceeds ${RISK_PER_TRADE_USD:.2f}"
    est_risk = round(lot * loss_per_lot, 2)
    if est_risk > RISK_PER_TRADE_USD + 1e-9:
        return 0.0, est_risk, f"Risk (${est_risk:.2f}) exceeds ${RISK_PER_TRADE_USD:.2f}"
    return lot, est_risk, "OK"


def fetch_m5_candles():
    url = (
        f"https://api.twelvedata.com/time_series"
        f"?symbol=XAU/USD&interval=5min&outputsize=100&timezone=UTC&apikey={TWELVEDATA_API_KEY}"
    )
    r = requests.get(url, timeout=15)
    r.raise_for_status()
    data = r.json()
    if "values" not in data:
        raise RuntimeError(f"TwelveData error: {data.get('message', data)}")

    df = pd.DataFrame(data["values"])
    df["time"] = pd.to_datetime(df["datetime"], utc=True)
    for col in ["open", "high", "low", "close"]:
        df[col] = df[col].astype(float)
    df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)

    # Drop forming candle (completed candles only)
    now_utc = datetime.now(timezone.utc)
    if len(df) > 2 and (now_utc - df.iloc[-1]["time"]).total_seconds() < 300:
        df = df.iloc[:-1].reset_index(drop=True)
    return df[["time", "open", "high", "low", "close"]]


def add_indicators(df):
    d = df.copy()
    d["bb_mid"] = d["close"].rolling(window=BB_PERIOD, min_periods=BB_PERIOD).mean()
    d["bb_std"] = d["close"].rolling(window=BB_PERIOD, min_periods=BB_PERIOD).std(ddof=0)
    d["bb_upper"] = d["bb_mid"] + BB_STD * d["bb_std"]
    d["bb_lower"] = d["bb_mid"] - BB_STD * d["bb_std"]

    prev_close = d["close"].shift(1)
    tr = np.maximum(
        d["high"].values - d["low"].values,
        np.maximum(
            np.abs(d["high"].values - prev_close.values),
            np.abs(d["low"].values - prev_close.values),
        ),
    )
    d["atr"] = pd.Series(tr, index=d.index).rolling(window=ATR_PERIOD, min_periods=ATR_PERIOD).mean()
    return d


def send_telegram(message):
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": message}, timeout=10)


def log_to_sheet(record):
    if GSHEET_WEBHOOK_URL:
        try:
            requests.post(GSHEET_WEBHOOK_URL, json=record, timeout=10)
        except Exception:
            pass


# ==========================================================
# MAIN ENTRYPOINT
# ==========================================================
def run():
    now_utc = datetime.now(TRADING_DAY_TZ)
    if not is_market_open(now_utc):
        print("Market closed (weekend).")
        return

    df_m5 = fetch_m5_candles()
    if len(df_m5) < max(BB_PERIOD, ATR_PERIOD) + 5:
        print("Not enough candles to initialize indicators.")
        return

    age_sec = (now_utc - df_m5.iloc[-1]["time"]).total_seconds()
    if age_sec > STALE_SECONDS:
        print(f"Stale data ({age_sec:.0f}s old). Skipping.")
        return

    state = load_state()
    now_ist = datetime.now(IST)
    day_key = now_utc.strftime("%Y-%m-%d")

    trades_today = state["daily_trades"].get(day_key, 0)
    daily_pnl = state["daily_pnl"].get(day_key, 0.0)

    if trades_today >= MAX_TRADES_PER_DAY:
        print(f"Daily trade limit reached ({trades_today}/{MAX_TRADES_PER_DAY}).")
        return
    if daily_pnl <= -MAX_DAILY_LOSS_USD:
        print(f"Daily loss limit reached (${daily_pnl:.2f}).")
        return
    if daily_pnl >= DAILY_PROFIT_TARGET_USD:
        print(f"Daily profit target reached (${daily_pnl:.2f}).")
        return

    d = add_indicators(df_m5)
    prev = d.iloc[-2]
    curr = d.iloc[-1]
    curr_time = curr["time"]

    if is_blocked_session(curr_time):
        print(f"Blocked session (Sunday/Rollover): {curr_time.isoformat()}")
        return

    if pd.isna(curr["atr"]) or pd.isna(prev["bb_lower"]) or pd.isna(curr["bb_lower"]):
        print("Indicators not ready.")
        return

    if curr["atr"] < MIN_ATR_USD:
        print(f"ATR filter skipped signal: ATR ${curr['atr']:.2f} < ${MIN_ATR_USD:.2f}")
        return

    buy_sig = (prev["close"] < prev["bb_lower"]) and (curr["bb_lower"] <= curr["close"] <= curr["bb_upper"])
    sell_sig = (prev["close"] > prev["bb_upper"]) and (curr["bb_lower"] <= curr["close"] <= curr["bb_upper"])

    if not (buy_sig or sell_sig):
        print(f"WAIT: No BB reversal signal on {curr_time.isoformat()}")
        return

    direction = "BUY" if buy_sig else "SELL"
    sig_time_iso = curr_time.isoformat()
    signal_id = make_signal_id(direction, sig_time_iso)

    if signal_id in state["sent_keys"]:
        print(f"Duplicate signal {signal_id}. Skipping.")
        return

    sl_dist = float(ATR_SL_MULT * curr["atr"])
    tp_dist = float(REWARD_RATIO * sl_dist)
    lot, est_risk, status = calculate_lot_size(sl_dist)
    if lot < MIN_LOT:
        print(f"Rejected signal {signal_id}: {status}")
        return

    entry = float(curr["close"])
    if direction == "BUY":
        entry_exec = entry + DEFAULT_SPREAD + DEFAULT_SLIPPAGE
        sl = round(entry_exec - sl_dist, 3)
        tp = round(entry_exec + tp_dist, 3)
    else:
        entry_exec = entry - DEFAULT_SLIPPAGE
        sl = round(entry_exec + sl_dist, 3)
        tp = round(entry_exec - tp_dist, 3)

    est_profit = round(tp_dist * CONTRACT_SIZE * lot - COMMISSION_PER_LOT * lot, 2)
    trade_num = trades_today + 1

    state["sent_keys"].append(signal_id)
    state["daily_trades"][day_key] = trade_num
    save_state(state)

    msg = (
        f"🚨 XAUUSD TRADE SIGNAL [BB REVERSAL v5] 🚨\n\n"
        f"📊 Strategy: BB Reversal (ATR ≥ ${MIN_ATR_USD:.2f}, No Sun/Rollover)\n"
        f"🔔 Direction: {direction}\n"
        f"🎯 Entry Price: {entry_exec:.3f}\n"
        f"🛑 Stop Loss: {sl:.3f}\n"
        f"💰 Take Profit: {tp:.3f}\n"
        f"📦 Lot Size: {lot:.2f}\n"
        f"🔴 Estimated Risk: ${est_risk:.2f}\n"
        f"🟢 Estimated Profit: ${est_profit:.2f}\n"
        f"⚖️ Risk Reward: 1:{REWARD_RATIO:.0f}\n"
        f"📈 ATR(14): ${curr['atr']:.2f}\n"
        f"⏱ Timeframe: M5\n"
        f"📅 Date & Time: {now_ist.strftime('%Y-%m-%d %H:%M IST')}\n"
        f"🔢 Trade Number: {trade_num}/{MAX_TRADES_PER_DAY}\n"
        f"💵 Daily Realized P&L: ${daily_pnl:.2f}\n"
        f"🆔 Signal ID: {signal_id}\n\n"
        f"⚠️ Manual execution only."
    )
    send_telegram(msg)
    log_to_sheet({
        "strategy": "BB_REVERSAL_V5",
        "signal_id": signal_id,
        "direction": direction,
        "entry": entry_exec,
        "sl": sl,
        "tp": tp,
        "lot": lot,
        "atr": round(float(curr["atr"]), 3),
        "est_risk": est_risk,
        "est_profit": est_profit,
        "time_ist": now_ist.isoformat(),
    })
    print(f"SENT: {direction} @ {entry_exec:.3f} | Lot {lot:.2f} | ATR ${curr['atr']:.2f} | ID {signal_id}")


if __name__ == "__main__":
    run()
