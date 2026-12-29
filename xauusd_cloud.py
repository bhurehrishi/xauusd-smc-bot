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

MAX_DAILY_TRADES = 2
DAILY_PROFIT_LIMIT = 100.0
DAILY_LOSS_LIMIT = -100.0
MILESTONES = [50.0, 70.0, 100.0, 125.0]

# News Filter Parameters
NEWS_BLACKOUT_MINUTES = 10
NEWS_CACHE_TTL_HOURS = 6
MAX_REJECTED_FVGS = 100
FOREX_FACTORY_JSON_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"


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
    except (json.
