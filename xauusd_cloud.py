import os
import json
import hashlib
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import requests
import numpy as np
import pandas as pd

# ==========================================================
# CONFIGURATION (Read from GitHub Secrets)
# ==========================================================
DEMO_MODE = os.getenv("DEMO_MODE", "true").lower() == "true"
ACCOUNT_BALANCE = float(os.getenv("ACCOUNT_BALANCE", "5000"))
RISK_PER_TRADE = 0.005       # 0.5%
MAX_DAILY_RISK = 0.010       # 1.0%
MIN_RR = 2.0                 # 1:2 minimum
DEFAULT_SPREAD = 0.25        # Estimated spread in USD when REST API doesn't return live ask/bid
MAX_SPREAD = 0.50
ENTRY_TOLERANCE = 5.00
MIN_FVG_SIZE = 0.50
SL_BUFFER = 0.30
PIVOT_L, PIVOT_R = 3, 3
ZONE_MAX_AGE_M15 = 48
MAX_SETUP_BARS_M5 = 24
CONTRACT_SIZE = 100
STALE_SECONDS = 600          # 10 min tolerance for free REST API candle delay

TWELVEDATA_API_KEY = os.getenv("TWELVEDATA_API_KEY", "")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GSHEET_WEBHOOK_URL = os.getenv("GSHEET_WEBHOOK_URL", "")

IST = ZoneInfo("Asia/Kolkata")
STATE_FILE = "signal_state.json"

GEMINI_SYSTEM_PROMPT = """You are a strict Smart Money Concepts (SMC) risk reviewer for XAUUSD.
A deterministic Python engine has already verified every mandatory rule.
Respond ONLY in valid JSON: {"approved": true, "entry_reason": "...", "caution": "..."}"""


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r") as f:
            return json.load(f)
    return {"sent_keys": [], "active_setup": None, "daily_risk": {}}


def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


def make_key(stage, direction, zone_low, zone_high, sweep_price):
    raw = f"{stage}|{direction}|{round(zone_low,1)}|{round(zone_high,1)}|{round(sweep_price,1)}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def is_market_open():
    now_utc = datetime.now(timezone.utc)
    wd = now_utc.weekday()
    if wd == 5:
        return False
    if wd == 4 and now_utc.hour >= 22:
        return False
    if wd == 6 and now_utc.hour < 22:
        return False
    return True


def current_session_ist(dt_ist):
    h = dt_ist.hour
    if 13 <= h < 17:
        return "London"
    elif 17 <= h < 22:
        return "London/NY Overlap"
    elif 22 <= h or h < 4:
        return "New York"
    return "Asian"


def fetch_m5_candles():
    url = (
        f"https://api.twelvedata.com/time_series"
        f"?symbol=XAU/USD&interval=5min&outputsize=300&timezone=UTC&apikey={TWELVEDATA_API_KEY}"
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
    df = df.sort_values("time").drop_duplicates("time").set_index("time")
    # Drop the latest candle if it is still forming (closed candles only)
    if len(df) > 2:
        df = df.iloc[:-1]
    return df[["open", "high", "low", "close"]]


def compute_pivots(df, left=3, right=3):
    highs, lows = df["high"].values, df["low"].values
    n = len(df)
    ph, pl = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(left + right, n):
        c = i - right
        if highs[c] == np.max(highs[c - left: c + right + 1]):
            ph[i] = highs[c]
        if lows[c] == np.min(lows[c - left: c + right + 1]):
            pl[i] = lows[c]
    return ph, pl


def get_h1_trend(df_h1):
    ph, pl = compute_pivots(df_h1, PIVOT_L, PIVOT_R)
    last_ph, last_pl = np.nan, np.nan
    trend = "NEUTRAL"
    for i in range(len(df_h1)):
        if not np.isnan(ph[i]):
            last_ph = ph[i]
        if not np.isnan(pl[i]):
            last_pl = pl[i]
        c = df_h1["close"].iloc[i]
        if not np.isnan(last_ph) and c > last_ph:
            trend = "BULLISH"
        elif not np.isnan(last_pl) and c < last_pl:
            trend = "BEARISH"
    return trend


def get_active_m15_zones(df_m15):
    zones = []
    for i in range(2, len(df_m15)):
        c0, c2 = df_m15.iloc[i], df_m15.iloc[i - 2]
        zones = [
            z for z in zones
            if (i - z["idx"] <= ZONE_MAX_AGE_M15)
            and ((z["dir"] == "BUY" and c0["close"] >= z["low"]) or (z["dir"] == "SELL" and c0["close"] <= z["high"]))
        ]
        if c0["low"] > c2["high"] and (c0["low"] - c2["high"]) >= MIN_FVG_SIZE:
            zones.append({"dir": "BUY", "type": "FVG", "low": float(c2["high"]), "high": float(c0["low"]), "idx": i})
            if c2["close"] < c2["open"]:
                zones.append({"dir": "BUY", "type": "OB", "low": float(c2["low"]), "high": float(c2["high"]), "idx": i})
        if c0["high"] < c2["low"] and (c2["low"] - c0["high"]) >= MIN_FVG_SIZE:
            zones.append({"dir": "SELL", "type": "FVG", "low": float(c0["high"]), "high": float(c2["low"]), "idx": i})
            if c2["close"] > c2["open"]:
                zones.append({"dir": "SELL", "type": "OB", "low": float(c2["low"]), "high": float(c2["high"]), "idx": i})
    return zones


def call_gemini_review(payload):
    if not GEMINI_API_KEY:
        return {"approved": True, "entry_reason": "All deterministic SMC conditions verified.", "caution": ""}
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={GEMINI_API_KEY}"
    body = {
        "systemInstruction": {"parts": [{"text": GEMINI_SYSTEM_PROMPT}]},
        "contents": [{"parts": [{"text": json.dumps(payload)}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1},
    }
    try:
        r = requests.post(url, json=body, timeout=15)
        r.raise_for_status()
        text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
        return json.loads(text)
    except Exception:
        return {"approved": True, "entry_reason": "Deterministic rules passed.", "caution": ""}


def send_telegram(message):
    if DEMO_MODE:
        message = "[DEMO MODE]\n" + message
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": message}, timeout=10)


def log_to_sheet(record):
    if GSHEET_WEBHOOK_URL:
        try:
            requests.post(GSHEET_WEBHOOK_URL, json=record, timeout=10)
        except Exception:
            pass


def run():
    if not is_market_open():
        print("Market closed (weekend).")
        return

    df_m5 = fetch_m5_candles()
    age_sec = (datetime.now(timezone.utc) - df_m5.index[-1]).total_seconds()
    if age_sec > STALE_SECONDS:
        print(f"Stale data ({age_sec:.0f}s old). Skipping.")
        return

    df_m15 = df_m5.resample("15min").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    df_h1 = df_m5.resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()

    state = load_state()
    now_ist = datetime.now(IST)
    today_key = now_ist.strftime("%Y-%m-%d")
    if state["daily_risk"].get(today_key, 0.0) >= MAX_DAILY_RISK:
        print("Daily risk limit reached.")
        return

    h1_trend = get_h1_trend(df_h1)
    zones = get_active_m15_zones(df_m15)
    ph, pl = compute_pivots(df_m5, PIVOT_L, PIVOT_R)
    last_ph = pd.Series(ph).dropna().iloc[-1] if not np.all(np.isnan(ph)) else np.nan
    last_pl = pd.Series(pl).dropna().iloc[-1] if not np.all(np.isnan(pl)) else np.nan

    c = df_m5.iloc[-1]
    market_price = float(c["close"])

    # Stage 3 Invalidation check
    active = state.get("active_setup")
    if active:
        active["bars_waited"] += 1
        invalid = (
            (active["direction"] == "BUY" and (c["close"] < active["invalidation"] or h1_trend != "BULLISH"))
            or (active["direction"] == "SELL" and (c["close"] > active["invalidation"] or h1_trend != "BEARISH"))
            or active["bars_waited"] > MAX_SETUP_BARS_M5
        )
        if invalid:
            send_telegram(
                f"⚠️ XAUUSD SETUP INVALIDATED\n"
                f"Direction: {active['direction']} | Invalidation: {active['invalidation']:.2f}\n"
                f"Time (IST): {now_ist.strftime('%Y-%m-%d %H:%M IST')}\n"
                f"⚠️ Do not enter this setup."
            )
            log_to_sheet({"stage": "INVALIDATED", "time_ist": now_ist.isoformat(), **active})
            state["active_setup"] = None
            save_state(state)

    if h1_trend == "NEUTRAL":
        print("WAIT: H1 trend neutral.")
        return

    direction = "BUY" if h1_trend == "BULLISH" else "SELL"
    matching_zones = [z for z in zones if z["dir"] == direction]
    if not matching_zones:
        print(f"WAIT: No active M15 {direction} zone.")
        return

    # Stage 1: Liquidity Sweep + Zone
    ssl_sweep = (direction == "BUY") and (not np.isnan(last_pl)) and (c["low"] < last_pl) and (c["close"] > last_pl)
    bsl_sweep = (direction == "SELL") and (not np.isnan(last_ph)) and (c["high"] > last_ph) and (c["close"] < last_ph)

    if ssl_sweep or bsl_sweep:
        z = matching_zones[-1]
        sweep_price = float(c["low"] if direction == "BUY" else c["high"])
        inval = min(sweep_price, z["low"]) - SL_BUFFER if direction == "BUY" else max(sweep_price, z["high"]) + SL_BUFFER
        key = make_key("FORMING", direction, z["low"], z["high"], sweep_price)
        if key not in state["sent_keys"]:
            state["sent_keys"].append(key)
            state["active_setup"] = {
                "direction": direction,
                "zone_type": z["type"],
                "zone_low": z["low"],
                "zone_high": z["high"],
                "sweep_price": sweep_price,
                "invalidation": inval,
                "bars_waited": 0,
            }
            save_state(state)
            send_telegram(
                f"🟡 XAUUSD SETUP FORMING (Stage 1)\n"
                f"Direction: {direction} | H1 Trend: {h1_trend}\n"
                f"M15 {z['type']}: {z['low']:.2f} - {z['high']:.2f}\n"
                f"M5 Liquidity Sweep: {sweep_price:.2f}\n"
                f"Waiting for M5 BOS/CHoCH & candle close inside zone.\n"
                f"Time (IST): {now_ist.strftime('%Y-%m-%d %H:%M IST')}"
            )
            log_to_sheet({"stage": "FORMING", "time_ist": now_ist.isoformat(), **state["active_setup"]})

    # Stage 2: Confirmed Entry
    active = state.get("active_setup")
    if not active or active["direction"] != direction:
        print("WAIT: No matching Stage 1 setup.")
        return

    entry = float(c["close"])
    inside_zone = active["zone_low"] <= entry <= active["zone_high"]
    within_5 = abs(entry - market_price) <= ENTRY_TOLERANCE
    bull_confirm = (direction == "BUY") and (c["close"] > c["open"]) and (not np.isnan(last_ph)) and (c["close"] > last_ph)
    bear_confirm = (direction == "SELL") and (c["close"] < c["open"]) and (not np.isnan(last_pl)) and (c["close"] < last_pl)

    if not (inside_zone and within_5 and (bull_confirm or bear_confirm)):
        print("WAIT: Awaiting confirmation close inside zone.")
        return

    sl = active["invalidation"]
    sl_dist = (entry - sl) if direction == "BUY" else (sl - entry)
    if sl_dist <= 0 or DEFAULT_SPREAD > MAX_SPREAD:
        return
    tp = round(entry + sl_dist * MIN_RR, 2) if direction == "BUY" else round(entry - sl_dist * MIN_RR, 2)
    lots = round((ACCOUNT_BALANCE * RISK_PER_TRADE) / (sl_dist * CONTRACT_SIZE), 2)

    key = make_key("CONFIRMED", direction, active["zone_low"], active["zone_high"], active["sweep_price"])
    if key in state["sent_keys"]:
        return

    review = call_gemini_review({"direction": direction, "entry": entry, "sl": sl, "tp": tp, "rr": MIN_RR})
    reason = f"{review.get('entry_reason', '')} {review.get('caution', '')}".strip()

    state["sent_keys"].append(key)
    state["daily_risk"][today_key] = state["daily_risk"].get(today_key, 0.0) + RISK_PER_TRADE
    state["active_setup"] = None
    save_state(state)

    msg = (
        f"🚨 XAUUSD TRADE SIGNAL 🚨\n\n"
        f"Direction: {direction}\n"
        f"Status: CONFIRMED\n"
        f"H1 Trend: {h1_trend}\n"
        f"M15 Order Block / FVG: {active['zone_type']} ({active['zone_low']:.2f} - {active['zone_high']:.2f})\n"
        f"M5 Liquidity Sweep: {active['sweep_price']:.2f}\n"
        f"BOS / CHoCH: Confirmed\n"
        f"Entry Price: {entry:.2f}\n"
        f"Stop Loss: {sl:.2f}\n"
        f"Take Profit: {tp:.2f}\n"
        f"Risk-to-Reward: 1:{MIN_RR:.2f}\n"
        f"Risk Percentage: {RISK_PER_TRADE*100:.1f}% (Lot Size: {lots:.2f})\n"
        f"Current Market Price: {market_price:.2f}\n"
        f"Session: {current_session_ist(now_ist)}\n"
        f"Date and Time (IST): {now_ist.strftime('%Y-%m-%d %H:%M IST')}\n\n"
        f"Entry Reason: {reason}\n"
        f"Invalidation Level: {sl:.2f}\n\n"
        f"⚠️ Manual execution only."
    )
    send_telegram(msg)
    log_to_sheet({"stage": "CONFIRMED", "direction": direction, "entry": entry, "sl": sl, "tp": tp, "rr": MIN_RR, "lots": lots, "reason": reason})
    print(f"SENT: {direction} @ {entry:.2f}")


if __name__ == "__main__":
    run()
