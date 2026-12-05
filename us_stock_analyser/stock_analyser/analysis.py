"""
Scoring engine for the US Stock Analyser.

This module has no Streamlit or network code, so it can be tested on its own.
app.py fetches the data (via yfinance) and hands it to `analyse()`.

What is measured vs. assumed
----------------------------
* Measured from data: prices, indicators, fundamentals, headlines, and how
  THIS stock actually moved on past earnings days and on past Fed, inflation
  and jobs-report days (its own history, not a market-wide guess).
* Rules of thumb (stated openly in the app): score thresholds, weights, the
  stop/target method and position-size cuts. They are heuristics.

Educational tool, not financial advice.
"""
from __future__ import annotations

import math
import re
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Market-wide event calendar (US)
#
# Every date below was checked against the official schedules:
#   * Fed (FOMC) decision days: federalreserve.gov meeting calendar,
#     including the revised 2027 schedule announced Nov 12, 2026.
#   * CPI and jobs report: bls.gov release schedules, including the dates
#     moved by the 2025 and 2026 government shutdowns (Oct 2025 CPI and jobs
#     reports were cancelled).
# Past dates are used to MEASURE how each stock reacted. Some early-2025
# releases are left out on purpose because their dates weren't verified.
# Extend this list after Dec 2027.
# --------------------------------------------------------------------------
_FOMC = [
    "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18", "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-10",
    "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17", "2026-07-29", "2026-09-16", "2026-10-28", "2026-12-09",
    "2027-01-27", "2027-03-17", "2027-04-28", "2027-06-09", "2027-07-28", "2027-09-15", "2027-11-17",
]
_FED_OTHER = ["2027-10-27"]  # strategy-only meeting, no rate decision
_CPI = [
    "2025-05-13", "2025-08-12", "2025-09-11", "2025-10-24", "2025-12-18",
    "2026-01-13", "2026-02-13", "2026-03-11", "2026-04-10", "2026-05-12", "2026-06-10", "2026-07-14",
    "2026-08-12", "2026-09-11", "2026-10-14", "2026-11-10", "2026-12-10",
    "2027-01-13", "2027-02-11", "2027-03-10", "2027-04-13", "2027-05-12", "2027-06-10", "2027-07-14",
    "2027-08-11", "2027-09-14", "2027-10-14", "2027-11-10", "2027-12-10",
]
_JOBS = [
    "2025-05-02", "2025-09-05", "2025-11-20", "2025-12-16",
    "2026-01-09", "2026-02-11", "2026-03-06", "2026-04-03", "2026-05-08", "2026-06-05", "2026-07-02",
    "2026-08-07", "2026-09-04", "2026-10-02", "2026-11-06", "2026-12-04",
    "2027-01-08", "2027-02-05", "2027-03-05", "2027-04-02", "2027-05-07", "2027-06-04", "2027-07-02",
    "2027-08-06", "2027-09-03", "2027-10-08", "2027-11-05", "2027-12-03",
]
MACRO_LABELS = {
    "fomc": "Fed interest-rate decision (FOMC)",
    "cpi": "CPI inflation report",
    "jobs": "US jobs report",
    "fed_other": "Fed strategy meeting (no rate decision)",
}
MACRO_EVENTS = sorted(
    [(date.fromisoformat(d), "fomc") for d in _FOMC]
    + [(date.fromisoformat(d), "fed_other") for d in _FED_OTHER]
    + [(date.fromisoformat(d), "cpi") for d in _CPI]
    + [(date.fromisoformat(d), "jobs") for d in _JOBS]
)
MACRO_CALENDAR_END = date(2027, 12, 10)
# Eastern-time release moments: CPI and jobs at 8:30 AM, Fed statements at 2:00 PM.
RELEASE_TIME = {"fomc": (14, 0), "fed_other": (14, 0), "cpi": (8, 30), "jobs": (8, 30)}
EVENT_IMPACT_LABEL = {"fomc": "High", "cpi": "High", "jobs": "Medium", "fed_other": "Low", "lockup": "High"}
EVENT_PENALTY = {"fomc": 8, "cpi": 5, "jobs": 4, "fed_other": 0}

# --------------------------------------------------------------------------
# Company-specific scheduled events the data feed doesn't carry.
# Add your own: {"TICKER": [{"date": "YYYY-MM-DD", "label": "...", "kind": "lockup"}]}
# "after_earnings": N places the event N trading days after the next earnings date.
# --------------------------------------------------------------------------
KNOWN_EVENTS = {
    "ANT": [
        {"date": "2026-12-15", "kind": "lockup", "label": "Lock-up release: up to 303 million pre-IPO shares become sellable"},
        {"date": "2027-01-05", "kind": "lockup", "label": "Lock-up release: up to 303 million pre-IPO shares become sellable"},
        {"date": "2027-01-19", "kind": "lockup", "label": "Lock-up release: up to 353 million pre-IPO shares become sellable"},
        {"date": "2027-02-02", "kind": "lockup", "label": "Lock-up release: up to 353 million pre-IPO shares become sellable"},
        {"after_earnings": 2, "until": "2027-06-30", "kind": "lockup",
         "label": "Lock-up release: about 1.7 billion shares, second full trading day after the FY2026 results"},
    ],
}
KNOWN_EVENT_SOURCES = {
    "ANT": "Lock-up schedule from Anthropic's final IPO prospectus (Nov 2026), as reported by MarketWatch and others. "
           "Shares becoming sellable doesn't mean they will be sold, and the underwriters can release shares early.",
}

# How much each pillar counts, by investing horizon.
STYLES = {
    "Swing trade (weeks)": {"technical": 0.45, "fundamental": 0.20, "news": 0.20, "events": 0.15},
    "Balanced (months)": {"technical": 0.35, "fundamental": 0.35, "news": 0.15, "events": 0.15},
    "Long-term (years)": {"technical": 0.20, "fundamental": 0.55, "news": 0.10, "events": 0.15},
}
# Typical holding period, in trading days, used for "will an event land while I hold it?"
HOLDING_DAYS = {"Swing trade (weeks)": 15, "Balanced (months)": 63, "Long-term (years)": 252}
# How far ahead an earnings report or other scheduled event counts against buying TODAY.
EVENT_WINDOW = {"Swing trade (weeks)": 15, "Balanced (months)": 21, "Long-term (years)": 10}

# Stop distance when no support is nearby, in multiples of the daily range (ATR). Longer holds need more room,
# otherwise ordinary day-to-day noise shakes you out.
STOP_ATR = {"Swing trade (weeks)": 1.5, "Balanced (months)": 2.0, "Long-term (years)": 3.0}

BUY_THRESHOLD = 65
WEAK_MARKET_BUY_THRESHOLD = 70
WAIT_THRESHOLD = 50
MIN_DAYS = 10              # fewer trading days than this: no analysis at all
MIN_DAYS_FOR_BUY = 60      # fewer than this: levels only, never "Buy zone today"
FULL_TECH_MAX = 95         # points available when every technical signal can be measured
# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def num(x):
    """Float or None (handles None, strings, NaN, inf)."""
    try:
        if x is None:
            return None
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def clamp(v, lo=0.0, hi=100.0):
    return max(lo, min(hi, v))


def fmt_pct(v, digits=1, sign=False):
    if v is None:
        return "n/a"
    return f"{v * 100:+.{digits}f}%" if sign else f"{v * 100:.{digits}f}%"


def fmt_price(v):
    return "n/a" if v is None else f"${v:,.2f}"


def fmt_big(v):
    if v is None:
        return "n/a"
    a = abs(v)
    for unit, div in (("T", 1e12), ("B", 1e9), ("M", 1e6)):
        if a >= div:
            return f"${v / div:,.2f}{unit}"
    return f"${v:,.0f}"


def to_date(x):
    """Best-effort conversion of many date shapes to datetime.date."""
    if x is None:
        return None
    if isinstance(x, datetime):
        return x.date()
    if isinstance(x, date):
        return x
    if isinstance(x, (int, float)) and math.isfinite(x) and x > 10_000_000:
        return datetime.fromtimestamp(x, tz=timezone.utc).date()
    try:
        ts = pd.to_datetime(x)
        if pd.isna(ts):
            return None
        return ts.date()
    except Exception:
        return None


def _lc_first(text):
    """Lower-case the first letter unless the word is an acronym (keeps 'S&P', 'RSI')."""
    if len(text) > 1 and text[0].isupper() and not text[1].isupper():
        return text[0].lower() + text[1:]
    return text




# NYSE full-day closures and 1 p.m. early closes, from nyse.com (holiday calendar for 2026-2028).
NYSE_HOLIDAYS = {
    "2026-01-01": "New Year's Day", "2026-01-19": "Martin Luther King Jr. Day", "2026-02-16": "Washington's Birthday",
    "2026-04-03": "Good Friday", "2026-05-25": "Memorial Day", "2026-06-19": "Juneteenth",
    "2026-07-03": "Independence Day (observed)", "2026-09-07": "Labor Day", "2026-11-26": "Thanksgiving Day",
    "2026-12-25": "Christmas Day",
    "2027-01-01": "New Year's Day", "2027-01-18": "Martin Luther King Jr. Day", "2027-02-15": "Washington's Birthday",
    "2027-03-26": "Good Friday", "2027-05-31": "Memorial Day", "2027-06-18": "Juneteenth (observed)",
    "2027-07-05": "Independence Day (observed)", "2027-09-06": "Labor Day", "2027-11-25": "Thanksgiving Day",
    "2027-12-24": "Christmas Day (observed)",
}
NYSE_EARLY_CLOSES = {"2026-11-27": "Day after Thanksgiving", "2026-12-24": "Christmas Eve",
                     "2027-11-26": "Day after Thanksgiving"}
_HOLIDAYS64 = np.array(sorted(NYSE_HOLIDAYS), dtype="datetime64[D]")


def trading_days_until(start: date, end: date) -> int:
    """NYSE trading days from start up to (not including) end, skipping weekends and exchange holidays."""
    return int(np.busday_count(start, end, holidays=_HOLIDAYS64))


def add_trading_days(start: date, k: int) -> date:
    return pd.Timestamp(np.busday_offset(np.datetime64(start), k, roll="forward", holidays=_HOLIDAYS64)).date()


def previous_trading_day(d: date) -> date:
    return pd.Timestamp(np.busday_offset(np.datetime64(d), -1, roll="backward", holidays=_HOLIDAYS64)).date()


def is_trading_day(d: date) -> bool:
    return bool(np.is_busday(np.datetime64(d), holidays=_HOLIDAYS64))

# --------------------------------------------------------------------------
# Indicators
# --------------------------------------------------------------------------
def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    avg_loss = loss.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.where(avg_loss != 0, 100.0)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """Average true range. On short histories (new listings) it uses whatever days exist."""
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    min_p = min(n, max(2, len(df) - 1))
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=min_p).mean()


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    c = d["Close"]
    d["SMA20"] = c.rolling(20).mean()
    d["SMA50"] = c.rolling(50).mean()
    d["SMA200"] = c.rolling(200).mean()
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    d["MACD"] = ema12 - ema26
    d["MACD_signal"] = d["MACD"].ewm(span=9, adjust=False).mean()
    d["MACD_hist"] = d["MACD"] - d["MACD_signal"]
    d["RSI"] = rsi(c)
    std20 = c.rolling(20).std()
    d["BB_upper"] = d["SMA20"] + 2 * std20
    d["BB_lower"] = d["SMA20"] - 2 * std20
    d["ATR"] = atr(d)
    return d


def _pivots(df: pd.DataFrame, lookback: int = 200, w: int = 5):
    d = df.tail(lookback)
    hi = d["High"].to_numpy(dtype=float)
    lo = d["Low"].to_numpy(dtype=float)
    lows, highs = [], []
    for i in range(w, len(d) - w):
        if lo[i] <= lo[i - w : i + w + 1].min():
            lows.append(lo[i])
        if hi[i] >= hi[i - w : i + w + 1].max():
            highs.append(hi[i])
    return lows, highs


def _cluster(values, tol=0.015):
    if not values:
        return []
    vals = sorted(values)
    groups = [[vals[0]]]
    for v in vals[1:]:
        m = float(np.mean(groups[-1]))
        if abs(v - m) <= tol * m:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [(float(np.mean(g)), len(g)) for g in groups]


def _merge_levels(levels, atr_value):
    """Merge levels that sit within half an ATR of each other (confluence)."""
    ordered = sorted(levels, key=lambda x: -x["price"])
    groups = []
    for lvl in ordered:
        if groups and abs(groups[-1][0]["price"] - lvl["price"]) <= 0.5 * atr_value:
            groups[-1].append(lvl)
        else:
            groups.append([lvl])
    merged = []
    for g in groups:
        merged.append(
            {
                "price": float(np.mean([m["price"] for m in g])),
                "label": " + ".join(m["label"] for m in g),
                "strength": sum(m["strength"] for m in g),
            }
        )
    return merged


# --------------------------------------------------------------------------
# Technical pillar
# --------------------------------------------------------------------------
def technical_analysis(hist: pd.DataFrame, spy_close: pd.Series | None = None, new_listing: bool = False) -> dict:
    """Score the chart. On short histories, signals that can't be measured are listed as missing,
    honest substitutes are used where one exists, and the score is pulled toward neutral."""
    d = add_indicators(hist)
    n = len(d)
    last = d.iloc[-1]
    price = float(last["Close"])
    rows, missing = [], []

    def add(signal, value, read, pts, mx):
        rows.append({"Signal": signal, "Value": value, "Read": read, "Points": pts, "Max": mx})

    def miss(signal, needs, replaced_by=None):
        missing.append({"signal": signal, "needs": needs, "days_left": max(0, needs - n), "replaced_by": replaced_by})

    sma20, sma50, sma200 = num(last["SMA20"]), num(last["SMA50"]), num(last["SMA200"])
    rsi_v = num(last["RSI"])
    atr_v = num(last["ATR"]) or price * 0.03

    # Volume-weighted average price since listing = the average price paid by everyone who bought since day one.
    vwap = None
    if new_listing and d["Volume"].sum() > 0:
        typical = (d["High"] + d["Low"] + d["Close"]) / 3
        vwap = float((typical * d["Volume"]).sum() / d["Volume"].sum())

    # Long-term trend
    if sma200:
        above = price > sma200
        add("Price vs 200-day average", fmt_pct(price / sma200 - 1, sign=True),
            "Long-term uptrend" if above else "Long-term downtrend", 15 if above else 0, 15)
    elif vwap:
        above = price > vwap
        add("Price vs average price paid since listing", fmt_pct(price / vwap - 1, sign=True),
            "Above it: the average post-listing buyer is in profit" if above
            else "Below it: the average post-listing buyer is under water, which tends to cap rallies",
            15 if above else 0, 15)
        miss("Price vs 200-day average", 200, "price vs average price paid since listing")
    else:
        miss("Price vs 200-day average", 200)

    # Medium-term trend
    if sma50:
        above = price > sma50
        add("Price vs 50-day average", fmt_pct(price / sma50 - 1, sign=True),
            "Medium-term trend intact" if above else "Medium-term weakness", 10 if above else 0, 10)
    elif sma20:
        above = price > sma20
        add("Price vs 20-day average", fmt_pct(price / sma20 - 1, sign=True),
            "Short-term trend up" if above else "Short-term trend down", 10 if above else 0, 10)
        miss("Price vs 50-day average", 50, "price vs 20-day average")
    else:
        miss("Price vs 50-day average", 50)

    if sma50 and sma200:
        golden = sma50 > sma200
        add("50-day vs 200-day average", "Golden cross" if golden else "Death cross",
            "Trend structure is bullish" if golden else "Trend structure is bearish", 10 if golden else 0, 10)
    else:
        miss("50-day vs 200-day average", 200)

    if n > 60 and num(d["SMA50"].iloc[-11]):
        slope = d["SMA50"].iloc[-1] / d["SMA50"].iloc[-11] - 1
        add("50-day average direction (2 weeks)", fmt_pct(slope, 2, sign=True),
            "Rising" if slope > 0 else "Falling", 5 if slope > 0 else 0, 5)
    else:
        miss("50-day average direction", 61)

    # Momentum
    if rsi_v is not None:
        if 45 <= rsi_v <= 65:
            pts, read = 15, "Healthy momentum"
        elif 65 < rsi_v <= 72:
            pts, read = 10, "Strong, getting warm"
        elif rsi_v > 72:
            pts, read = 3, "Overbought, risk of chasing"
        elif 35 <= rsi_v < 45:
            pts, read = 8, "Soft momentum"
        elif 28 <= rsi_v < 35:
            pts, read = 6, "Near oversold"
        else:
            pts, read = 5, "Oversold, bounce possible but trend weak"
        add("RSI (14)", f"{rsi_v:.0f}", read, pts, 15)
    else:
        miss("RSI (14)", 15)

    macd, sig = num(last["MACD"]), num(last["MACD_signal"])
    if macd is not None and sig is not None and n > 40:
        pts, bits = 0, []
        if macd > sig:
            pts += 8
            bits.append("above signal")
        else:
            bits.append("below signal")
        hist_now, hist_prev = num(d["MACD_hist"].iloc[-1]), num(d["MACD_hist"].iloc[-4])
        if hist_now is not None and hist_prev is not None and hist_now > hist_prev:
            pts += 4
            bits.append("histogram rising")
        else:
            bits.append("histogram fading")
        if macd > 0:
            pts += 3
            bits.append("positive")
        add("MACD (12, 26, 9)", f"{macd:.2f}", ", ".join(bits).capitalize(), pts, 15)
    else:
        miss("MACD (12, 26, 9)", 41)

    # Relative strength vs the S&P 500 (dates aligned, not just row counts)
    ret_1m = price / float(d["Close"].iloc[-22]) - 1 if n > 22 else None
    ret_3m = price / float(d["Close"].iloc[-64]) - 1 if n > 64 else None
    rs_3m = None
    lookback = 63 if n > 64 else n - 1
    if spy_close is not None and len(spy_close) > 10 and lookback >= 9:
        start_dt, end_dt = d.index[-1 - lookback], d.index[-1]
        spy_start, spy_end = num(spy_close.asof(start_dt)), num(spy_close.asof(end_dt))
        if spy_start and spy_end:
            stock_ret = price / float(d["Close"].iloc[-1 - lookback]) - 1
            rs_3m = stock_ret - (spy_end / spy_start - 1)
            thr = 0.05 * math.sqrt(lookback / 63)  # a 5% edge over 3 months, scaled down for shorter windows
            if rs_3m > thr:
                pts, read = 10, "Clearly beating the S&P 500"
            elif rs_3m > 0:
                pts, read = 7, "Slightly ahead of the S&P 500"
            elif rs_3m > -thr:
                pts, read = 4, "Slightly behind the S&P 500"
            else:
                pts, read = 0, "Lagging the S&P 500"
            label = "3-month return vs S&P 500" if lookback == 63 else f"Return over {lookback} trading days vs S&P 500"
            add(label, fmt_pct(rs_3m, sign=True), read, pts, 10)

    # Volume: up-day vs down-day volume
    vol_lb = min(20, n - 1)
    if vol_lb >= 9:
        recent = d.tail(vol_lb + 1)
        chg = recent["Close"].diff().iloc[1:]
        vol = recent["Volume"].iloc[1:]
        up_v, dn_v = float(vol[chg > 0].sum()), float(vol[chg < 0].sum())
        if dn_v > 0:
            ratio = up_v / dn_v
            if ratio > 1.3:
                pts, read = 10, "Buyers in control (accumulation)"
            elif ratio > 1.0:
                pts, read = 7, "Mild buying pressure"
            elif ratio > 0.8:
                pts, read = 4, "Mild selling pressure"
            else:
                pts, read = 1, "Sellers in control (distribution)"
            add(f"Up-volume / down-volume ({vol_lb} days)", f"{ratio:.2f}", read, pts, 10)

    # Position in range
    yr = d.tail(252)
    high_52, low_52 = float(yr["High"].max()), float(yr["Low"].min())
    if n >= 252:
        range_label, low_label, high_label = "Position in 52-week range", "52-week low", "52-week high"
    elif new_listing:
        range_label, low_label, high_label = "Position in range since listing", "low since listing", "high since listing"
    else:
        range_label, low_label, high_label = f"Position in {n}-day range", f"{n}-day low", f"{n}-day high"
    if high_52 > low_52:
        pos = (price - low_52) / (high_52 - low_52)
        if pos > 0.8:
            pts, read = 5, "Near the top of the range"
        elif pos > 0.5:
            pts, read = 4, "Upper half of the range"
        elif pos > 0.25:
            pts, read = 2, "Lower half of the range"
        else:
            pts, read = 0, "Near the bottom of the range"
        add(range_label, f"{pos * 100:.0f}%", read, pts, 5)

    earned = sum(r["Points"] for r in rows)
    possible = sum(r["Max"] for r in rows)
    raw = 100 * earned / possible if possible else 50.0
    coverage = min(1.0, possible / FULL_TECH_MAX)
    score = 50 + (raw - 50) * coverage  # fewer signals, less confidence: pulled toward neutral

    if sma50 and sma200 and price > sma50 > sma200:
        trend = "Uptrend"
    elif sma50 and sma200 and price < sma50 < sma200:
        trend = "Downtrend"
    elif not sma200:
        trend = "Not enough history for a long-term trend"
    else:
        trend = "Mixed / sideways"

    extension_atr = (price - sma20) / atr_v if sma20 else 0.0
    bb_u, bb_l = num(last["BB_upper"]), num(last["BB_lower"])
    pct_b = (price - bb_l) / (bb_u - bb_l) if bb_u and bb_l and bb_u > bb_l else 0.5

    # Support / resistance levels
    pivot_lows, pivot_highs = _pivots(d)
    raw_sup, raw_res = [], []
    for p, k in _cluster(pivot_lows):
        raw_sup.append({"price": p, "label": f"swing low ({k}x)", "strength": min(3, k)})
    for p, k in _cluster(pivot_highs):
        raw_res.append({"price": p, "label": f"swing high ({k}x)", "strength": min(3, k)})
    for val, label, strength in (
        (sma20, "20-day avg", 1),
        (sma50, "50-day avg", 2),
        (sma200, "200-day avg", 3),
        (bb_l, "lower Bollinger band", 1),
        (vwap, "average price since listing", 2),
    ):
        if val:
            (raw_sup if val < price else raw_res).append({"price": val, "label": label, "strength": strength})
    raw_sup.append({"price": low_52, "label": low_label, "strength": 2})
    if high_52 > price:
        raw_res.append({"price": high_52, "label": high_label, "strength": 2})
    supports = _merge_levels([s for s in raw_sup if s["price"] < price], atr_v)
    resistances = _merge_levels([r for r in raw_res if r["price"] > price], atr_v)

    last_day = pd.Timestamp(d.index[-1]).date()
    for m in missing:
        m["available_about"] = add_trading_days(last_day, m["days_left"]) if m["days_left"] else None

    prev_close = float(d["Close"].iloc[-2]) if n > 1 else price
    return {
        "score": score,
        "raw_score": raw,
        "coverage": coverage,
        "rows": rows,
        "missing": missing,
        "frame": d,
        "history_days": n,
        "first_date": pd.Timestamp(d.index[0]).date(),
        "new_listing": new_listing,
        "vwap": vwap,
        "price": price,
        "prev_close": prev_close,
        "atr": atr_v,
        "rsi": rsi_v,
        "sma20": sma20,
        "sma50": sma50,
        "sma200": sma200,
        "trend": trend,
        "extension_atr": extension_atr,
        "pct_b": pct_b,
        "high_52w": high_52,
        "low_52w": low_52,
        "range_label": range_label,
        "ret_1m": ret_1m,
        "ret_3m": ret_3m,
        "rs_3m": rs_3m,
        "supports": supports,
        "resistances": resistances,
        "as_of": d.index[-1],
    }


# --------------------------------------------------------------------------
# Fundamental pillar
# --------------------------------------------------------------------------
def fundamental_analysis(info: dict, price: float) -> dict:
    info = info or {}
    rows = []

    def add(metric, value, read, pts, mx):
        rows.append({"Metric": metric, "Value": value, "Read": read, "Points": pts, "Max": mx})

    fpe = num(info.get("forwardPE"))
    if fpe is not None:
        if fpe <= 0:
            add("Forward P/E", f"{fpe:.1f}", "Losses expected", 0, 10)
        elif fpe < 15:
            add("Forward P/E", f"{fpe:.1f}", "Cheap", 10, 10)
        elif fpe < 25:
            add("Forward P/E", f"{fpe:.1f}", "Reasonable", 7, 10)
        elif fpe < 40:
            add("Forward P/E", f"{fpe:.1f}", "Expensive", 4, 10)
        else:
            add("Forward P/E", f"{fpe:.1f}", "Very expensive", 1, 10)

    peg = num(info.get("trailingPegRatio")) or num(info.get("pegRatio"))
    if peg is not None and peg > 0:
        if peg < 1:
            add("PEG ratio", f"{peg:.2f}", "Growth at a discount", 10, 10)
        elif peg < 2:
            add("PEG ratio", f"{peg:.2f}", "Fair for its growth", 7, 10)
        elif peg < 3:
            add("PEG ratio", f"{peg:.2f}", "Pricey for its growth", 4, 10)
        else:
            add("PEG ratio", f"{peg:.2f}", "Expensive for its growth", 1, 10)

    ev_ebitda = num(info.get("enterpriseToEbitda"))
    if ev_ebitda is not None and ev_ebitda > 0:
        if ev_ebitda < 10:
            add("EV / EBITDA", f"{ev_ebitda:.1f}", "Cheap", 8, 8)
        elif ev_ebitda < 20:
            add("EV / EBITDA", f"{ev_ebitda:.1f}", "Moderate", 5, 8)
        else:
            add("EV / EBITDA", f"{ev_ebitda:.1f}", "Rich", 2, 8)

    rg = num(info.get("revenueGrowth"))
    if rg is not None:
        if rg > 0.20:
            add("Revenue growth (yoy)", fmt_pct(rg), "Fast", 10, 10)
        elif rg > 0.10:
            add("Revenue growth (yoy)", fmt_pct(rg), "Solid", 8, 10)
        elif rg > 0:
            add("Revenue growth (yoy)", fmt_pct(rg), "Slow", 5, 10)
        else:
            add("Revenue growth (yoy)", fmt_pct(rg), "Shrinking", 1, 10)

    eg = num(info.get("earningsGrowth"))
    if eg is not None:
        if eg > 0.20:
            add("Earnings growth (yoy)", fmt_pct(eg), "Fast", 10, 10)
        elif eg > 0.10:
            add("Earnings growth (yoy)", fmt_pct(eg), "Solid", 8, 10)
        elif eg > 0:
            add("Earnings growth (yoy)", fmt_pct(eg), "Slow", 5, 10)
        else:
            add("Earnings growth (yoy)", fmt_pct(eg), "Declining", 1, 10)

    pm = num(info.get("profitMargins"))
    if pm is not None:
        if pm > 0.20:
            add("Net profit margin", fmt_pct(pm), "Excellent", 10, 10)
        elif pm > 0.10:
            add("Net profit margin", fmt_pct(pm), "Good", 7, 10)
        elif pm > 0:
            add("Net profit margin", fmt_pct(pm), "Thin", 4, 10)
        else:
            add("Net profit margin", fmt_pct(pm), "Loss-making", 0, 10)

    roe = num(info.get("returnOnEquity"))
    if roe is not None:
        if roe > 0.20:
            add("Return on equity", fmt_pct(roe), "Excellent", 10, 10)
        elif roe > 0.10:
            add("Return on equity", fmt_pct(roe), "Good", 7, 10)
        elif roe > 0:
            add("Return on equity", fmt_pct(roe), "Weak", 4, 10)
        else:
            add("Return on equity", fmt_pct(roe), "Negative", 0, 10)

    de = num(info.get("debtToEquity"))  # Yahoo reports this as a percentage
    if de is not None and de >= 0:
        ratio = de / 100
        if ratio < 0.5:
            add("Debt / equity", f"{ratio:.2f}x", "Low debt", 10, 10)
        elif ratio < 1.0:
            add("Debt / equity", f"{ratio:.2f}x", "Manageable", 7, 10)
        elif ratio < 2.0:
            add("Debt / equity", f"{ratio:.2f}x", "Elevated", 4, 10)
        else:
            add("Debt / equity", f"{ratio:.2f}x", "Heavy debt", 1, 10)

    cr = num(info.get("currentRatio"))
    if cr is not None:
        if cr > 1.5:
            add("Current ratio", f"{cr:.2f}", "Comfortable liquidity", 8, 8)
        elif cr >= 1.0:
            add("Current ratio", f"{cr:.2f}", "Adequate liquidity", 5, 8)
        else:
            add("Current ratio", f"{cr:.2f}", "Tight liquidity", 2, 8)

    fcf = num(info.get("freeCashflow"))
    if fcf is not None:
        add("Free cash flow (ttm)", fmt_big(fcf), "Generating cash" if fcf > 0 else "Burning cash",
            8 if fcf > 0 else 0, 8)

    rec = num(info.get("recommendationMean"))
    n_an = num(info.get("numberOfAnalystOpinions"))
    if rec is not None and (n_an or 0) >= 3:
        if rec <= 1.8:
            add("Analyst consensus (1 = strong buy)", f"{rec:.1f} ({int(n_an)} analysts)", "Strong buy", 10, 10)
        elif rec <= 2.5:
            add("Analyst consensus (1 = strong buy)", f"{rec:.1f} ({int(n_an)} analysts)", "Buy", 7, 10)
        elif rec <= 3.0:
            add("Analyst consensus (1 = strong buy)", f"{rec:.1f} ({int(n_an)} analysts)", "Hold", 4, 10)
        else:
            add("Analyst consensus (1 = strong buy)", f"{rec:.1f} ({int(n_an)} analysts)", "Sell-leaning", 1, 10)

    tgt = num(info.get("targetMeanPrice"))
    if tgt and price and (n_an or 0) >= 3:
        up = tgt / price - 1
        if up > 0.20:
            pts, read = 10, "Large upside to target"
        elif up > 0.10:
            pts, read = 7, "Decent upside to target"
        elif up > 0:
            pts, read = 4, "Little upside left"
        else:
            pts, read = 1, "Trading above target"
        add("Analyst mean target", f"{fmt_price(tgt)} ({fmt_pct(up, sign=True)})", read, pts, 10)

    possible = sum(r["Max"] for r in rows)
    earned = sum(r["Points"] for r in rows)
    enough = len(rows) >= 4
    return {
        "score": (100 * earned / possible) if (possible and enough) else None,
        "rows": rows,
        "note": None if enough else "Not enough fundamental data (common for ETFs, funds and very new listings), so this pillar is left out of the overall score.",
    }


# --------------------------------------------------------------------------
# News pillar (keyword sentiment)
# --------------------------------------------------------------------------
_POS_STRONG = [
    "beats estimates", "beat estimates", "tops estimates", "beats expectations", "raises guidance",
    "raised guidance", "raises outlook", "raises forecast", "lifts guidance", "record revenue",
    "record profit", "upgrade", "upgraded", "upgrades", "fda approval", "buyback",
    "share repurchase", "raises dividend", "dividend hike",
]
_POS = [
    "beat", "beats", "tops", "surge", "surges", "soar", "soars", "jumps", "rallies", "rally",
    "gains", "climbs", "record", "outperform", "bullish", "strong demand", "growth", "expands",
    "expansion", "partnership", "contract", "wins", "approval", "approved", "profit rises",
    "raises", "upbeat", "optimistic", "breakthrough", "all-time high", "buy rating", "overweight",
]
_NEG_STRONG = [
    "misses estimates", "missed estimates", "misses expectations", "cuts guidance", "lowers guidance",
    "lowered guidance", "cuts forecast", "guidance cut", "profit warning", "downgrade", "downgraded",
    "downgrades", "lawsuit", "sec probe", "sec investigation", "fraud", "bankruptcy", "recall",
    "layoffs", "subpoena", "data breach", "antitrust",
]
_NEG = [
    "miss", "misses", "missed", "plunge", "plunges", "tumble", "tumbles", "slump", "slumps", "sinks",
    "falls", "drops", "slides", "bearish", "underperform", "underweight", "sell rating", "probe",
    "investigation", "sued", "fined", "delay", "delayed", "halt", "halted", "weak", "weaker",
    "concern", "concerns", "warns", "warning", "tariff", "tariffs", "cuts", "loss", "losses",
    "decline", "declines", "selloff", "sell-off", "short seller", "resigns", "steps down",
    "outage", "shortfall", "slowdown",
]
_KEY_TERMS = [
    "earnings", "guidance", "acquisition", "acquire", "acquires", "merger", "fda", "lawsuit", "sec",
    "downgrade", "downgrades", "upgrade", "upgrades", "ceo", "buyback", "dividend", "investigation",
    "tariff", "tariffs", "layoffs", "recall",
]


def _rx(words):
    return re.compile(r"\b(" + "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True)) + r")\b")


_RX_POS_STRONG, _RX_POS = _rx(_POS_STRONG), _rx(_POS)
_RX_NEG_STRONG, _RX_NEG = _rx(_NEG_STRONG), _rx(_NEG)
_RX_KEY = _rx(_KEY_TERMS)


def headline_sentiment(text: str) -> float:
    """Return a score in [-1, 1] from finance keywords."""
    t = (text or "").lower()
    pos = 2 * len(_RX_POS_STRONG.findall(t))
    neg = 2 * len(_RX_NEG_STRONG.findall(t))
    t = _RX_POS_STRONG.sub(" ", t)
    t = _RX_NEG_STRONG.sub(" ", t)
    pos += len(_RX_POS.findall(t))
    neg += len(_RX_NEG.findall(t))
    if pos + neg == 0:
        return 0.0
    return (pos - neg) / (pos + neg)


def parse_news(raw) -> list[dict]:
    """Normalise yfinance news (old flat format and newer nested 'content' format)."""
    items = []
    for it in raw or []:
        if not isinstance(it, dict):
            continue
        c = it.get("content") if isinstance(it.get("content"), dict) else it
        title = c.get("title")
        if not title:
            continue
        summary = c.get("summary") or c.get("description") or ""
        when = None
        for key in ("pubDate", "displayTime"):
            if c.get(key):
                try:
                    when = pd.to_datetime(c[key], utc=True)
                    break
                except Exception:
                    pass
        if when is None and it.get("providerPublishTime"):
            try:
                when = pd.to_datetime(int(it["providerPublishTime"]), unit="s", utc=True)
            except Exception:
                pass
        prov = c.get("provider")
        source = prov.get("displayName") if isinstance(prov, dict) else it.get("publisher")
        url = None
        for key in ("canonicalUrl", "clickThroughUrl"):
            v = c.get(key)
            if isinstance(v, dict) and v.get("url"):
                url = v["url"]
                break
        url = url or it.get("link")
        if url and not str(url).startswith("https://"):
            url = None
        items.append({"title": str(title), "summary": str(summary), "time": when, "source": source or "Unknown", "url": url})
    # de-duplicate by title
    seen, out = set(), []
    for x in sorted(items, key=lambda x: x["time"] or pd.Timestamp(0, tz="UTC"), reverse=True):
        k = x["title"].strip().lower()
        if k not in seen:
            seen.add(k)
            out.append(x)
    return out


def news_analysis(raw_news, now_utc: pd.Timestamp) -> dict:
    items = parse_news(raw_news)
    weighted, weights, recent = 0.0, 0.0, 0
    for it in items:
        s = headline_sentiment(it["title"] + ". " + it["summary"][:400])
        it["sentiment"] = s
        it["label"] = "Positive" if s > 0.2 else "Negative" if s < -0.2 else "Neutral"
        it["key"] = bool(_RX_KEY.search(it["title"].lower()))
        age = (now_utc - it["time"]).total_seconds() / 86400 if it["time"] is not None else None
        it["age_days"] = age
        if age is not None and age <= 21:
            w = 0.5 ** (max(age, 0) / 4.0) * (1.5 if it["key"] else 1.0)
            weighted += w * s
            weights += w
            recent += 1
    avg = weighted / weights if weights else 0.0
    confidence = min(1.0, recent / 5)
    score = clamp(50 + 45 * avg * confidence, 5, 95)
    if recent == 0:
        note = "No news in the last 3 weeks, so the news score is neutral."
    elif recent < 3:
        note = f"Only {recent} recent article(s), so the news score is pulled toward neutral."
    else:
        note = None
    return {"score": score, "items": items, "recent": recent, "avg": avg, "note": note}


# --------------------------------------------------------------------------
# Market backdrop
# --------------------------------------------------------------------------
def market_regime(spy_hist) -> dict | None:
    """Is the overall market (S&P 500 via SPY) in an uptrend? Most stocks move with it."""
    if spy_hist is None or len(spy_hist) < 200:
        return None
    c = spy_hist["Close"]
    p, s50, s200 = float(c.iloc[-1]), float(c.rolling(50).mean().iloc[-1]), float(c.rolling(200).mean().iloc[-1])
    vs200 = p / s200 - 1
    if p > s200 and s50 > s200:
        state, text = "uptrend", "The S&P 500 is in an uptrend (above its 200-day average), a supportive backdrop."
    elif p < s200 and s50 < s200:
        state, text = "downtrend", ("The S&P 500 is in a downtrend (below its 200-day average). Most stocks fall with "
                                    "the market in that backdrop, so the app asks for a higher score before calling a buy.")
    else:
        state, text = "mixed", "The S&P 500's trend is mixed: not a clear tailwind or headwind."
    return {"state": state, "text": text, "vs200": vs200}


# --------------------------------------------------------------------------
# Event impact: how THIS stock has actually reacted to events
# --------------------------------------------------------------------------
def _earnings_table(earnings_df):
    if earnings_df is None or not isinstance(earnings_df, pd.DataFrame) or earnings_df.empty:
        return None, None, None
    cols = {c.lower(): c for c in earnings_df.columns}
    est = next((cols[k] for k in cols if "estimate" in k), None)
    rep = next((cols[k] for k in cols if "reported" in k), None)
    sur = next((cols[k] for k in cols if "surprise" in k), None)
    return est, rep, sur


def event_impact(hist: pd.DataFrame, earnings_df, spy_hist, today: date) -> dict:
    c = hist["Close"].astype(float)
    o = hist["Open"].astype(float)
    r = c.pct_change()
    dates64 = hist.index.values.astype("datetime64[D]")
    n = len(hist)

    # --- Earnings-day reactions -------------------------------------------
    reactions = []
    est_col, rep_col, _ = _earnings_table(earnings_df)
    if est_col is not None or rep_col is not None:
        for ts, row in earnings_df.iterrows():
            ts = pd.Timestamp(ts)
            local = ts.tz_convert("America/New_York") if ts.tzinfo else ts
            day = local.date()
            if day >= today:
                continue
            if rep_col is not None and pd.isna(row[rep_col]):
                continue
            hour = local.hour + local.minute / 60
            d64 = np.datetime64(day)
            first_on_or_after = int(np.searchsorted(dates64, d64, "left"))
            first_after = int(np.searchsorted(dates64, d64, "right"))
            if hour >= 16:
                timing, react, base = "after the close", first_after, first_after - 1
            elif 0 < hour < 9.5:
                timing, react, base = "before the open", first_on_or_after, first_on_or_after - 1
            else:  # time not given: measure the two-day window around the date
                timing, react, base = "time not given", first_after, first_on_or_after - 1
            if base < 0 or react >= n or react <= base:
                continue
            move = float(c.iloc[react] / c.iloc[base] - 1)
            gap = float(o.iloc[react] / c.iloc[base] - 1) if react == base + 1 else None
            reactions.append({"date": day, "timing": timing, "gap": gap, "move": move})
    reactions.sort(key=lambda x: x["date"], reverse=True)
    reactions = reactions[:8]

    # Days that were events of any kind (excluded from the "normal day" baseline)
    event_positions = set()
    for x in reactions:
        p = int(np.searchsorted(dates64, np.datetime64(x["date"]), "left"))
        event_positions.update({p, p + 1})
    macro_positions = {}
    for d, kind in MACRO_EVENTS:
        if d >= today or kind == "fed_other":
            continue
        p = int(np.searchsorted(dates64, np.datetime64(d), "left"))
        if p < n and dates64[p] == np.datetime64(d) and p > 0:
            macro_positions.setdefault(kind, []).append(p)
            event_positions.add(p)
    recent = r.iloc[-252:]
    start = n - len(recent)
    normal_vals = [abs(v) for i, v in enumerate(recent.values, start) if i not in event_positions and pd.notna(v)]
    normal_move = float(np.mean(normal_vals)) if normal_vals else None

    earn = {"reactions": reactions, "n": len(reactions)}
    if reactions:
        moves = np.array([x["move"] for x in reactions])
        earn.update({
            "median_abs": float(np.median(np.abs(moves))),
            "avg_abs": float(np.mean(np.abs(moves))),
            "max_abs": float(np.max(np.abs(moves))),
            "worst": float(moves.min()),
            "best": float(moves.max()),
            "ups": int((moves > 0).sum()),
            "ratio": float(np.mean(np.abs(moves)) / normal_move) if normal_move else None,
        })

    # --- Macro-day reactions (Fed, CPI, jobs) --------------------------------
    spy_r = spy_hist["Close"].pct_change() if spy_hist is not None and len(spy_hist) else None
    macro = {}
    for kind in ("fomc", "cpi", "jobs"):
        pos = macro_positions.get(kind, [])
        vals = [abs(float(r.iloc[p])) for p in pos if pd.notna(r.iloc[p])]
        spy_vals = []
        if spy_r is not None:
            for p in pos:
                v = spy_r.get(hist.index[p])
                if v is not None and pd.notna(v):
                    spy_vals.append(abs(float(v)))
        entry = {"n": len(vals), "label": MACRO_LABELS[kind]}
        if len(vals) >= 4 and normal_move:
            entry.update({
                "avg_abs": float(np.mean(vals)),
                "ratio": float(np.mean(vals)) / normal_move,
                "spy_avg_abs": float(np.mean(spy_vals)) if spy_vals else None,
            })
        macro[kind] = entry

    # --- Beta to the market ----------------------------------------------------
    beta = None
    if spy_r is not None:
        joined = pd.concat([r.rename("s"), spy_r.rename("m")], axis=1, join="inner").dropna().tail(252)
        if len(joined) >= 20 and joined["m"].var() > 0:
            beta = float(joined["s"].cov(joined["m"]) / joined["m"].var())

    # --- Overnight gap risk ------------------------------------------------------
    gaps = (o / c.shift(1) - 1).iloc[-252:].dropna()
    gap_info = None
    if len(gaps) >= 5:
        gap_info = {
            "days": int(len(gaps)),
            "share_over_3pct": float((gaps.abs() >= 0.03).mean()),
            "worst": float(gaps.min()),
            "worst_date": pd.Timestamp(gaps.idxmin()).date(),
        }

    return {"earnings": earn, "macro": macro, "normal_move": normal_move, "beta": beta, "gaps": gap_info}


# --------------------------------------------------------------------------
# Events pillar
# --------------------------------------------------------------------------
def upcoming_macro(today: date, days: int = 30, now_hm: tuple | None = None) -> list[dict]:
    """Market events from today on. An event today that has already been released (by ET clock) is skipped."""
    out = []
    for d, kind in MACRO_EVENTS:
        delta = (d - today).days
        if delta == 0 and now_hm is not None and now_hm >= RELEASE_TIME[kind]:
            continue
        if 0 <= delta <= days:
            out.append({"date": d, "days": delta, "trading_days": trading_days_until(today, d),
                        "event": MACRO_LABELS[kind], "kind": kind, "impact": EVENT_IMPACT_LABEL[kind]})
    return out


def known_company_events(symbol: str, today: date, earnings_date: date | None) -> list[dict]:
    out = []
    for ev in KNOWN_EVENTS.get((symbol or "").upper(), []):
        if "date" in ev:
            d = date.fromisoformat(ev["date"])
        elif "after_earnings" in ev and earnings_date and earnings_date <= date.fromisoformat(ev.get("until", "2100-01-01")):
            d = add_trading_days(earnings_date, int(ev["after_earnings"]))
        else:
            continue
        if d >= today:
            out.append({"date": d, "trading_days": trading_days_until(today, d), "event": ev["label"],
                        "kind": ev.get("kind", "company"), "impact": EVENT_IMPACT_LABEL.get(ev.get("kind"), "Medium"),
                        "estimated": "after_earnings" in ev})
    return sorted(out, key=lambda x: x["date"])


def event_analysis(calendar: dict, earnings_df, info: dict, today: date, style: str, impact: dict, symbol: str,
                   now_hm: tuple | None = None) -> dict:
    calendar = calendar or {}
    info = info or {}
    notes = []
    window = EVENT_WINDOW[style]

    # Next earnings date
    candidates = []
    ed = calendar.get("Earnings Date")
    for x in ed if isinstance(ed, (list, tuple)) else [ed]:
        dx = to_date(x)
        if dx and dx >= today:
            candidates.append(dx)
    est_col, rep_col, sur_col = _earnings_table(earnings_df)
    if isinstance(earnings_df, pd.DataFrame) and not earnings_df.empty:
        for idx in earnings_df.index:
            dx = to_date(idx)
            if dx and dx >= today:
                candidates.append(dx)
    if not candidates:
        for key in ("earningsTimestampStart", "earningsTimestamp"):
            dx = to_date(num(info.get(key)))
            if dx and dx >= today:
                candidates.append(dx)
    earnings_date = min(candidates) if candidates else None
    earnings_td = trading_days_until(today, earnings_date) if earnings_date else None
    estimated = bool(info.get("isEarningsDateEstimate"))

    em = impact["earnings"]
    typical = em.get("median_abs") if em["n"] >= 2 else None
    history_txt = ""
    if typical is not None:
        history_txt = (f" On its last {em['n']} reports the stock moved {typical:.1%} (median, either direction), "
                       f"biggest move {em['max_abs']:.1%}.")

    if earnings_td is None:
        score = 70.0
        notes.append("Next earnings date not published yet.")
    elif earnings_td <= 3:
        score = 25.0
        notes.append(f"Earnings in {earnings_td} trading day(s), on {earnings_date:%b %d}. Results can gap the stock "
                     f"either way.{history_txt}")
    elif earnings_td <= window:
        score = (65 - min(25.0, 250 * typical)) if typical is not None else 55.0
        notes.append(f"Earnings on {earnings_date:%b %d}, {earnings_td} trading days away: inside the window that "
                     f"matters for buying now.{history_txt}")
    else:
        score = 85.0
        notes.append(f"Earnings on {earnings_date:%b %d}, {earnings_td} trading days away.{history_txt}")

    # Earnings track record
    surprises = []
    if rep_col and est_col:
        past = earnings_df[earnings_df[rep_col].notna()].sort_index(ascending=False).head(4)
        for idx, row in past.iterrows():
            e, rp = num(row[est_col]), num(row[rep_col])
            s = num(row[sur_col]) if sur_col else None
            surprises.append({"date": to_date(idx), "estimate": e, "reported": rp, "surprise_pct": s,
                              "beat": (rp is not None and e is not None and rp >= e)})
    beats = sum(1 for s in surprises if s["beat"])
    if surprises:
        if beats == len(surprises) and len(surprises) >= 3:
            score += 10
            notes.append(f"Beat EPS estimates in all of the last {len(surprises)} quarters.")
        elif beats >= max(2, len(surprises) - 1):
            score += 5
            notes.append(f"Beat EPS estimates in {beats} of the last {len(surprises)} quarters.")
        elif beats <= 1:
            score -= 10
            notes.append(f"Missed EPS estimates in {len(surprises) - beats} of the last {len(surprises)} quarters.")

    # Ex-dividend
    ex_div = to_date(calendar.get("Ex-Dividend Date")) or to_date(num(info.get("exDividendDate")))
    if ex_div and ex_div < today:
        ex_div = None
    if ex_div and (ex_div - today).days <= 10:
        notes.append(f"Ex-dividend on {ex_div:%b %d}: own it before then to receive the next dividend.")

    # Market-wide events, weighted by how much THIS stock has moved on such days
    macro = upcoming_macro(today, 30, now_hm)
    penalty = 0.0
    for m in [m for m in macro if m["trading_days"] <= 3 and EVENT_PENALTY[m["kind"]] > 0]:
        sens = impact["macro"].get(m["kind"], {}).get("ratio")
        factor = min(2.0, max(0.5, sens)) if sens else 1.0
        penalty += EVENT_PENALTY[m["kind"]] * factor
        short = {"fomc": "Fed-decision", "cpi": "CPI", "jobs": "jobs-report"}[m["kind"]]
        how = f" On past {short} days this stock moved {sens:.1f}x its normal daily amount." if sens else ""
        notes.append(f"{m['event']} on {m['date']:%b %d}.{how}")
    score -= min(15.0, penalty)
    if today > MACRO_CALENDAR_END:
        notes.append("The built-in market calendar has run out of dates; update it in analysis.py.")

    # Scheduled political / policy events with market-wide impact
    for pe in POLICY_EVENTS:
        d = date.fromisoformat(pe["date"])
        if d >= today and pe["impact"] == "High" and trading_days_until(today, d) <= 3:
            score -= 4
            notes.append(f"{pe['title']} on {d:%b %d}.")

    # Company-specific scheduled events (e.g. IPO lock-up releases)
    company = known_company_events(symbol, today, earnings_date)
    for ev in company:
        if ev["trading_days"] <= 3:
            score -= 10
            notes.append(f"{ev['event']} on {ev['date']:%b %d}, {ev['trading_days']} trading day(s) away.")
        elif ev["trading_days"] <= window:
            score -= 5
            notes.append(f"{ev['event']} on {ev['date']:%b %d}.")

    return {
        "score": clamp(score, 5, 95),
        "earnings_date": earnings_date,
        "earnings_td": earnings_td,
        "earnings_days": (earnings_date - today).days if earnings_date else None,
        "earnings_estimated": estimated,
        "typical_earnings_move": typical,
        "ex_div": ex_div,
        "surprises": surprises,
        "macro": macro,
        "company": company,
        "company_source": KNOWN_EVENT_SOURCES.get((symbol or "").upper()),
        "notes": notes,
    }



# --------------------------------------------------------------------------
# Verdict and price plan
# --------------------------------------------------------------------------
def _pick_support(price, atr_v, supports, min_gap, min_strength=1, max_gap=None, fallback=True):
    def ok(s, need_strength):
        if s["price"] > price - min_gap * atr_v:
            return False
        if max_gap is not None and s["price"] < price - max_gap * atr_v:
            return False
        return s["strength"] >= need_strength

    for need in (min_strength, 1):
        cands = [s for s in supports if ok(s, need)]
        if cands:
            return max(cands, key=lambda s: s["price"])
    if not fallback:
        return None
    return {"price": price - (min_gap + 1.0) * atr_v, "label": "volatility pullback (ATR based)", "strength": 1}


def _confirmation_level(price, atr_v, tech):
    for val, label in ((tech["sma50"], "50-day avg"), (tech["sma200"], "200-day avg")):
        if val and val > price:
            return val, label
    above = sorted(tech["resistances"], key=lambda r: r["price"])
    if above:
        return above[0]["price"], above[0]["label"]
    return price + 1.0 * atr_v, "recent range high"


def _plan(entry_low, entry_high, price, atr_v, supports, resistances, analyst_target, stop_atr=1.5):
    mid = (entry_low + entry_high) / 2
    min_gap = max(0.75, stop_atr - 0.75)  # longer horizons keep the stop further from the entry
    window = [s for s in supports if entry_low - (stop_atr + 1.0) * atr_v <= s["price"] <= entry_low - min_gap * atr_v]
    if window:
        s = max(window, key=lambda s: (s["strength"], s["price"]))
        stop, stop_label = s["price"] - 0.25 * atr_v, f"just under {s['label']}"
    else:
        stop, stop_label = entry_low - stop_atr * atr_v, f"{stop_atr:g}x daily range (ATR) below entry"
    risk = max(mid - stop, 1e-9)

    floor = max(price, entry_high) + 0.5 * atr_v
    above = sorted([r for r in resistances if r["price"] >= floor], key=lambda r: r["price"])
    target, target_label = None, None
    # 1) the first real resistance that pays at least 1.5x the risk (but isn't absurdly far)
    for r in above:
        if 1.5 * risk <= r["price"] - mid <= 5 * risk:
            target, target_label = r["price"], r["label"]
            break
    # 2) the analyst target, if it sits in a sensible range
    if target is None and analyst_target and 1.5 * risk <= analyst_target - mid <= 5 * risk:
        target, target_label = analyst_target, "analyst mean target"
    # 3) a nearby resistance even though reward is thin (flagged by the reward:risk note)
    if target is None:
        near = [r for r in above if r["price"] - mid < 1.5 * risk]
        if near:
            target, target_label = near[0]["price"], near[0]["label"]
    # 4) open sky: project twice the risk
    if target is None:
        target, target_label = mid + 2 * risk, "2x risk projection"
    return {
        "entry_low": entry_low,
        "entry_high": entry_high,
        "stop": stop,
        "stop_label": stop_label,
        "target": target,
        "target_label": target_label,
        "rr": (target - mid) / risk,
    }


def make_verdict(overall, tech, fund, news, events, impact, regime, info, style):
    price, atr_v = tech["price"], tech["atr"]
    sup, res = tech["supports"], tech["resistances"]
    analyst_target = num((info or {}).get("targetMeanPrice"))
    t_score = tech["score"]
    n_hist = tech["history_days"]
    stop_atr = STOP_ATR[style]

    blockers = []
    etd = events["earnings_td"]
    if etd is not None and etd <= 3:
        blockers.append(("earnings", f"Earnings report in {etd} trading day(s)"))
    if tech["rsi"] is not None and tech["rsi"] > 72:
        blockers.append(("overbought", f"RSI at {tech['rsi']:.0f} is overbought"))
    if tech["extension_atr"] > 2.5 or tech["pct_b"] > 1.05:
        blockers.append(("extended", f"Price is stretched {tech['extension_atr']:.1f}x ATR above its 20-day average"))
    for ev in events.get("company", []):
        if ev["trading_days"] <= 3:
            blockers.append(("company_event", f"{ev['event']} in {ev['trading_days']} trading day(s)"))
    kinds = {k for k, _ in blockers}
    weak_market = bool(regime and regime["state"] == "downtrend")
    buy_bar = WEAK_MARKET_BUY_THRESHOLD if weak_market else BUY_THRESHOLD
    too_new = n_hist < MIN_DAYS_FOR_BUY
    downtrend = tech["trend"] == "Downtrend" or (tech["sma200"] and price < tech["sma200"])

    alt = None
    if overall < WAIT_THRESHOLD:
        code, title = "AVOID", "Avoid for now"
        lvl, lbl = _confirmation_level(price, atr_v, tech)
        plan = _plan(lvl, lvl + 0.5 * atr_v, price, atr_v, sup, res, analyst_target, stop_atr)
        deep = _pick_support(price, atr_v, sup, 1.5, 2, max_gap=8, fallback=False)
        summary = (f"Too many weak spots to buy today. Revisit only after a daily close above "
                   f"{fmt_price(lvl)} ({lbl}) and a better overall score.")
        if deep:
            alt = f"Major support sits near {fmt_price(deep['price'])} ({deep['label']}); a break below it would be a further warning."

    elif too_new:
        code, title = "WAIT", "Too new to call a buy"
        ready = add_trading_days(pd.Timestamp(tech["as_of"]).date(), MIN_DAYS_FOR_BUY - n_hist)
        vwap = tech.get("vwap")
        intro = (f"Only {n_hist} trading days of price history. The app won't call a buy before {MIN_DAYS_FOR_BUY} "
                 f"(about {ready:%b %d, %Y}), because early prices swing hard while the market finds a level.")
        if vwap and price > vwap:
            s = _pick_support(price, atr_v, sup, 0.5, 1, 6)
            plan = _plan(s["price"] - 0.25 * atr_v, s["price"] + 0.25 * atr_v, price, atr_v, sup, res, analyst_target, stop_atr)
            summary = (f"{intro} Provisional buy level: {fmt_price(plan['entry_low'])} to "
                       f"{fmt_price(plan['entry_high'])} ({s['label']}).")
        else:
            if vwap and vwap > price:
                lvl, lbl = vwap, "average price since listing"
            else:
                lvl, lbl = _confirmation_level(price, atr_v, tech)
            plan = _plan(lvl, lvl + 0.5 * atr_v, price, atr_v, sup, res, analyst_target, stop_atr)
            summary = (f"{intro} Provisional: buy only on a daily close above {fmt_price(lvl)} ({lbl}), "
                       f"which would show buyers back in control.")

    elif overall >= buy_bar and t_score >= 55 and not blockers:
        code, title = "BUY", "Buy zone today"
        plan = _plan(price - 0.5 * atr_v, price, price, atr_v, sup, res, analyst_target, stop_atr)
        summary = (f"Scores line up and nothing blocks an entry. Buying between {fmt_price(plan['entry_low'])} "
                   f"and {fmt_price(plan['entry_high'])} today fits the plan.")
        if plan["rr"] < 1.2 and res:
            ceiling = min(res, key=lambda r: r["price"])
            code, title = "WAIT", "Wait for a cleaner entry"
            s = _pick_support(price, atr_v, sup, 0.75, 1, 4)
            plan = _plan(s["price"] - 0.25 * atr_v, s["price"] + 0.25 * atr_v, price, atr_v, sup, res, analyst_target, stop_atr)
            summary = (f"Good scores, but resistance at {fmt_price(ceiling['price'])} ({ceiling['label']}) sits just "
                       f"overhead, leaving little room. Better entry: {fmt_price(plan['entry_low'])} to "
                       f"{fmt_price(plan['entry_high'])} ({s['label']}).")
            alt = f"Or buy on a daily close above {fmt_price(ceiling['price'])}, which would clear that ceiling."

    elif overall >= BUY_THRESHOLD and t_score >= 55:
        code = "WAIT"
        if kinds == {"earnings"}:
            title = "Wait until after earnings"
            s = _pick_support(price, atr_v, sup, 0.5, 1, 4)
            plan = _plan(s["price"] - 0.25 * atr_v, s["price"] + 0.25 * atr_v, price, atr_v, sup, res, analyst_target, stop_atr)
            summary = (f"The setup is good, but earnings land on {events['earnings_date']:%b %d}. "
                       f"Let the report pass. A dip into {fmt_price(plan['entry_low'])} to "
                       f"{fmt_price(plan['entry_high'])} ({s['label']}) is the buy level.")
            alt = "If results are strong and the stock holds above today's price the session after, re-run the analysis: it may flip to a buy."
        elif blockers:
            title = "Wait for a pullback" if kinds & {"overbought", "extended"} else "Wait for the event to pass"
            s = _pick_support(price, atr_v, sup, 0.75, 1, 4)
            plan = _plan(s["price"] - 0.25 * atr_v, s["price"] + 0.25 * atr_v, price, atr_v, sup, res, analyst_target, stop_atr)
            reason = "it's stretched right now" if kinds & {"overbought", "extended"} else "a scheduled event is days away"
            summary = (f"A strong stock, but {reason}. Buy on a pullback into "
                       f"{fmt_price(plan['entry_low'])} to {fmt_price(plan['entry_high'])} ({s['label']}).")
        else:  # only the weak market holds it back
            title = "Wait: weak market"
            s = _pick_support(price, atr_v, sup, 0.75, 1, 4)
            plan = _plan(s["price"] - 0.25 * atr_v, s["price"] + 0.25 * atr_v, price, atr_v, sup, res, analyst_target, stop_atr)
            summary = (f"A good stock in a falling market. With the S&P 500 in a downtrend the app needs "
                       f"{WEAK_MARKET_BUY_THRESHOLD}+ to buy now (this scores {overall:.0f}). Buy level: "
                       f"{fmt_price(plan['entry_low'])} to {fmt_price(plan['entry_high'])} ({s['label']}).")

    else:
        code = "WAIT"
        if downtrend or t_score < 45:
            title = "Wait for confirmation"
            lvl, lbl = _confirmation_level(price, atr_v, tech)
            plan = _plan(lvl, lvl + 0.5 * atr_v, price, atr_v, sup, res, analyst_target, stop_atr)
            value = _pick_support(price, atr_v, sup, 1.0, 2, max_gap=6, fallback=False)
            summary = (f"The chart is not cooperating yet. Buy on a daily close above {fmt_price(lvl)} "
                       f"({lbl}), which would show the trend turning.")
            if value:
                alt = f"Patient alternative: start small near {fmt_price(value['price'])} ({value['label']}) with a tight stop."
        else:
            title = "Wait for a better price"
            s = _pick_support(price, atr_v, sup, 1.0, 2, 5)
            plan = _plan(s["price"] - 0.25 * atr_v, s["price"] + 0.25 * atr_v, price, atr_v, sup, res, analyst_target, stop_atr)
            summary = (f"Decent, not compelling at today's price. It becomes attractive near "
                       f"{fmt_price(plan['entry_low'])} to {fmt_price(plan['entry_high'])} ({s['label']}).")

    # ---- Event risk while holding: exit timing and gap warning ----------------
    risk_notes = []
    hold = HOLDING_DAYS[style]
    mid = (plan["entry_low"] + plan["entry_high"]) / 2
    stop_dist = (mid - plan["stop"]) / mid
    typical = events.get("typical_earnings_move")
    worst = impact["earnings"].get("worst") if impact["earnings"]["n"] else None
    earnings_in_hold = bool(events["earnings_date"] and etd is not None and etd <= hold and code != "AVOID")
    exit_by = None
    if earnings_in_hold:
        exit_by = previous_trading_day(events["earnings_date"])
        if style.startswith("Swing"):
            risk_notes.append(f"Earnings on {events['earnings_date']:%b %d} fall inside a swing hold. Plan to sell by "
                              f"the close on {exit_by:%b %d}, or hold through it on purpose with a smaller position.")
        if typical is not None and typical >= stop_dist:
            risk_notes.append(f"This stock's typical earnings move ({typical:.1%}) is bigger than the distance to the "
                              f"stop ({stop_dist:.1%}). A gap can open below a stop, so the real loss can exceed the plan.")
    for ev in events.get("company", []):
        if ev["trading_days"] <= hold and code != "AVOID":
            risk_notes.append(f"{ev['event']} on {ev['date']:%b %d}. More shares become sellable that day; how the price "
                              f"reacts varies, so expect bigger swings around it.")
            break
    if weak_market and code != "AVOID":
        risk_notes.append("The S&P 500 is in a downtrend. Most stocks fall with the market, so keep positions smaller.")

    if plan["rr"] < 1.5:
        rr_note = f"Reward-to-risk is only {plan['rr']:.1f} : 1 at this entry. Consider a smaller position."
    else:
        rr_note = None

    # Strengths and concerns from the scored rows
    scored = []
    for r in tech["rows"]:
        scored.append((r["Points"] / r["Max"], f"{r['Signal']}: {_lc_first(r['Read'])}"))
    for r in fund["rows"]:
        scored.append((r["Points"] / r["Max"], f"{r['Metric']}: {_lc_first(r['Read'])}"))
    strengths = [t for ratio, t in sorted(scored, key=lambda x: -x[0]) if ratio >= 0.7][:4]
    concerns = [t for ratio, t in sorted(scored, key=lambda x: x[0]) if ratio <= 0.35][:4]
    if news["score"] >= 60:
        strengths.append("Recent news flow leans positive")
    elif news["score"] <= 40:
        concerns.append("Recent news flow leans negative")
    if regime and regime["state"] == "uptrend":
        strengths.append("Market backdrop: S&P 500 in an uptrend")
    elif weak_market:
        concerns.append("Market backdrop: S&P 500 in a downtrend")
    if too_new:
        concerns.append(f"Only {n_hist} trading days of history: {100 * tech['coverage']:.0f}% of the usual chart signals")
    concerns += [text for _, text in blockers]

    return {
        "code": code,
        "title": title,
        "summary": summary,
        "alt": alt,
        "rr_note": rr_note,
        "risk_notes": risk_notes,
        "exit_by": exit_by if style.startswith("Swing") else None,
        "earnings_in_hold": earnings_in_hold,
        "blockers": blockers,
        "strengths": strengths,
        "concerns": concerns,
        **plan,
    }


def position_plan(verdict: dict, tech: dict, impact: dict, account: float, risk_pct: float, regime: dict | None = None) -> dict | None:
    """How many shares so that hitting the stop loses about `risk_pct`% of the account.
    Halved for each extra risk (new listing, earnings gaps bigger than the stop, falling market), never below a quarter."""
    entry = (verdict["entry_low"] + verdict["entry_high"]) / 2
    per_share = entry - verdict["stop"]
    if not account or account <= 0 or not risk_pct or per_share <= 0:
        return None
    multiplier, reasons = 1.0, []
    if tech["history_days"] < MIN_DAYS_FOR_BUY:
        multiplier *= 0.5
        reasons.append("new listing")
    em = impact["earnings"]
    stop_dist = per_share / entry
    if verdict["earnings_in_hold"] and not verdict.get("exit_by") and em["n"] >= 2 and em["median_abs"] >= stop_dist:
        multiplier *= 0.5
        reasons.append("earnings gaps bigger than the stop distance")
    if regime and regime["state"] == "downtrend":
        multiplier *= 0.5
        reasons.append("S&P 500 in a downtrend")
    multiplier = max(multiplier, 0.25)
    budget = account * risk_pct / 100 * multiplier
    shares = int(budget // per_share)
    capped = False
    if shares * entry > account:
        shares, capped = int(account // entry), True
    gap_loss = None
    if verdict["earnings_in_hold"] and not verdict.get("exit_by") and em["n"] and em["worst"] < 0:
        gap_loss = shares * entry * abs(em["worst"])
    return {
        "entry": entry,
        "shares": shares,
        "value": shares * entry,
        "planned_loss": shares * per_share,
        "planned_loss_pct": 100 * shares * per_share / account,
        "multiplier": multiplier,
        "reasons": reasons,
        "capped": capped,
        "gap_loss": gap_loss,
        "worst_earnings_move": em.get("worst") if em["n"] else None,
    }


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------
def analyse(hist, info, news_raw, calendar, earnings_df, spy_hist, style, now_et, symbol=""):
    """Run every pillar and combine them. `now_et` is a tz-aware New York datetime."""
    n = 0 if hist is None else len(hist)
    if n < MIN_DAYS:
        raise ValueError(f"Only {n} trading day(s) of price history. The app needs at least {MIN_DAYS} to measure "
                         f"anything useful; try again in {MIN_DAYS - n} trading day(s).")
    today = now_et.date()

    # A new listing has less than a year of prices, and (when Yahoo says so) a recent first trade date.
    new_listing = n < 252
    first_trade = None
    ms = num((info or {}).get("firstTradeDateMilliseconds"))
    if ms:
        first_trade = to_date(ms / 1000)
    elif num((info or {}).get("firstTradeDateEpochUtc")):
        first_trade = to_date(num(info["firstTradeDateEpochUtc"]))
    if first_trade and (pd.Timestamp(hist.index[0]).date() - first_trade).days > 30:
        new_listing = False  # older stock with a gap in the data, not a new listing

    spy_close = spy_hist["Close"] if spy_hist is not None and len(spy_hist) else None
    tech = technical_analysis(hist, spy_close, new_listing)
    fund = fundamental_analysis(info, tech["price"])
    news = news_analysis(news_raw, pd.Timestamp(now_et).tz_convert("UTC"))
    impact = event_impact(hist, earnings_df, spy_hist, today)
    regime = market_regime(spy_hist)
    events = event_analysis(calendar, earnings_df, info, today, style, impact, symbol, (now_et.hour, now_et.minute))

    weights = dict(STYLES[style])
    pillar_scores = {
        "technical": tech["score"],
        "fundamental": fund["score"],
        "news": news["score"],
        "events": events["score"],
    }
    active = {k: w for k, w in weights.items() if pillar_scores[k] is not None}
    total_w = sum(active.values())
    overall = sum(pillar_scores[k] * w for k, w in active.items()) / total_w
    used_weights = {k: (active.get(k, 0) / total_w) for k in weights}

    verdict = make_verdict(overall, tech, fund, news, events, impact, regime, info, style)
    return {
        "overall": overall,
        "pillars": pillar_scores,
        "weights": used_weights,
        "technical": tech,
        "fundamental": fund,
        "news": news,
        "events": events,
        "impact": impact,
        "regime": regime,
        "verdict": verdict,
        "style": style,
        "first_trade": first_trade,
    }


# --------------------------------------------------------------------------
# Market event calendar: everything scheduled that can move stocks
#
# Built-in dates were checked against official sources:
#   PPI: bls.gov | Retail sales: census.gov | GDP, PCE: bea.gov
#   ECB: ecb.europa.eu | Bank of Japan: boj.or.jp | Bank of England: Dec 17, 2026 decision
#   NYSE holidays and early closes: nyse.com
# The app also pulls Yahoo Finance's live economic and earnings calendars, which
# fill in anything not listed here (and refresh automatically over time).
# --------------------------------------------------------------------------
_PPI = ["2026-12-15", "2027-01-14", "2027-02-12", "2027-03-12", "2027-04-14", "2027-05-13", "2027-06-11",
        "2027-07-15", "2027-08-10", "2027-09-10", "2027-10-15", "2027-11-12", "2027-12-15"]
_RETAIL = ["2026-12-16", "2027-01-15", "2027-02-17", "2027-03-16", "2027-04-16", "2027-05-14",
           "2027-10-15", "2027-11-16", "2027-12-15"]
_OTHER_US = [
    ("2026-12-23", "08:30", "gdp", "GDP, third estimate for Q3 2026 (BEA)"),
    ("2027-01-28", "08:30", "pce", "Personal income and PCE inflation for December 2026 (BEA)"),
]
# (date, US Eastern time or None, kind, title)
_GLOBAL_CB = [
    ("2026-12-17", "07:00", "foreign_cb", "Bank of England interest-rate decision"),
    ("2026-12-17", "08:15", "foreign_cb", "European Central Bank interest-rate decision and press conference"),
    ("2026-12-18", None, "foreign_cb", "Bank of Japan interest-rate decision (Tokyo midday, overnight for US markets)"),
    ("2027-01-22", None, "foreign_cb", "Bank of Japan interest-rate decision (Tokyo time)"),
    ("2027-03-18", None, "foreign_cb", "Bank of Japan interest-rate decision (Tokyo time)"),
    ("2027-04-27", None, "foreign_cb", "Bank of Japan interest-rate decision (Tokyo time)"),
    ("2027-04-29", "08:15", "foreign_cb", "European Central Bank interest-rate decision and press conference"),
    ("2027-12-16", "08:15", "foreign_cb", "European Central Bank interest-rate decision and press conference"),
]

# Scheduled political and policy events. Keep this list factual and sourced; add new ones as they're set.
POLICY_EVENTS = [
    {"date": "2026-12-11", "time": None, "impact": "High",
     "title": "US government funding deadline: a shutdown can start Dec 12 if Congress doesn't pass funding",
     "source": "Stopgap funding law signed Sep 2, 2026, runs through Dec 11 (reported by Reuters, Bloomberg Government, Newsweek)"},
]

# What each kind of event is and why it can matter. Plain language, no predictions.
EVENT_GUIDE = {
    "fomc": ("Central banks", "High", "The Fed sets US interest rates. A surprise, or a change in its outlook, can move almost every stock, "
             "especially rate-sensitive ones like tech, banks and real estate."),
    "cpi": ("Economy", "High", "The main US inflation reading. Hotter than expected tends to push bond yields up and stocks down; "
            "cooler tends to help."),
    "jobs": ("Economy", "Medium", "Monthly hiring and unemployment. It shapes what investors expect the Fed to do next."),
    "ppi": ("Economy", "Medium", "Wholesale (producer) inflation, often read as an early signal for consumer prices."),
    "retail": ("Economy", "Medium", "How much Americans spent in stores and online. Consumer spending drives most of the US economy, "
               "so retailers and consumer stocks react most."),
    "gdp": ("Economy", "Medium", "The size of the US economy's growth. Later estimates usually move markets less than the first."),
    "pce": ("Economy", "High", "Personal spending and the PCE price index, the inflation measure the Fed targets."),
    "foreign_cb": ("Central banks", "Medium", "A major foreign central bank decision. It mainly moves currencies and bond yields, "
                   "but a big surprise can spill over into US stocks."),
    "fed_other": ("Central banks", "Low", "A Fed meeting without a rate decision."),
    "policy": ("Politics & policy", "High", "A scheduled political or policy deadline. Uncertainty around it can raise volatility; "
               "past government shutdowns also delayed or cancelled official data (the Oct 2025 CPI and jobs reports were cancelled)."),
    "opex": ("Market calendar", "Low", "Monthly stock and index options expire. Trading volume rises and prices can swing near "
             "the close, usually without a lasting effect."),
    "witching": ("Market calendar", "Medium", "Quarterly expiry of stock and index options and futures, plus the S&P index "
                 "quarterly rebalance at the close. Volume spikes and closing prices can jump."),
    "holiday": ("Market calendar", "Info", "US stock market closed."),
    "early_close": ("Market calendar", "Info", "US stock market closes early, at 1:00 p.m. ET. Thin trading can exaggerate moves."),
    "earnings": ("Earnings", "Medium", "A large company reports results. Big names can move their sector, and the biggest can move the index."),
    "econ_other": ("Economy", "Medium", "Economic release from Yahoo Finance's calendar."),
    "user": ("Your events", "Medium", "Added by you."),
}
IMPACT_ORDER = {"High": 0, "Medium": 1, "Low": 2, "Info": 3}


def _third_friday(year: int, month: int) -> date:
    first = date(year, month, 1)
    offset = (4 - first.weekday()) % 7  # Friday = 4
    return first + timedelta(days=offset + 14)


def market_structure_events(start: date, end: date) -> list[dict]:
    """Holidays, early closes and options expirations, computed from rules plus the NYSE holiday list."""
    out = []
    for ds, name in NYSE_HOLIDAYS.items():
        d = date.fromisoformat(ds)
        if start <= d <= end:
            out.append({"date": d, "time": None, "kind": "holiday", "title": f"Market closed: {name}", "source": "NYSE"})
    for ds, name in NYSE_EARLY_CLOSES.items():
        d = date.fromisoformat(ds)
        if start <= d <= end:
            out.append({"date": d, "time": "13:00", "kind": "early_close", "title": f"Early close at 1:00 p.m.: {name}", "source": "NYSE"})
    y, m = start.year, start.month
    while date(y, m, 1) <= end:
        d = _third_friday(y, m)
        while not is_trading_day(d):  # expiry moves to the prior trading day when Friday is a holiday
            d -= timedelta(days=1)
        if start <= d <= end:
            if m in (3, 6, 9, 12):
                out.append({"date": d, "time": "16:00", "kind": "witching",
                            "title": "Quarterly options and futures expiration, and S&P index rebalance at the close",
                            "source": "Exchange rule: third Friday of the quarter's last month"})
            else:
                out.append({"date": d, "time": "16:00", "kind": "opex", "title": "Monthly options expiration",
                            "source": "Exchange rule: third Friday of the month"})
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return out


def builtin_events(start: date, end: date) -> list[dict]:
    out = []
    times = {"fomc": "14:00", "cpi": "08:30", "jobs": "08:30", "fed_other": None}
    for d, kind in MACRO_EVENTS:
        if start <= d <= end:
            title = MACRO_LABELS[kind] + (", with the Fed chair's press conference at 2:30 p.m." if kind == "fomc" else "")
            out.append({"date": d, "time": times[kind], "kind": kind, "title": title,
                        "source": "federalreserve.gov" if kind in ("fomc", "fed_other") else "bls.gov"})
    for lst, kind, title, src in ((_PPI, "ppi", "Producer Price Index (wholesale inflation)", "bls.gov"),
                                  (_RETAIL, "retail", "Retail sales", "census.gov")):
        for ds in lst:
            d = date.fromisoformat(ds)
            if start <= d <= end:
                out.append({"date": d, "time": "08:30", "kind": kind, "title": title, "source": src})
    for ds, t, kind, title in _OTHER_US + _GLOBAL_CB:
        d = date.fromisoformat(ds)
        if start <= d <= end:
            src = "bea.gov" if kind in ("gdp", "pce") else "central bank's published calendar"
            out.append({"date": d, "time": t, "kind": kind, "title": title, "source": src})
    for pe in POLICY_EVENTS:
        d = date.fromisoformat(pe["date"])
        if start <= d <= end:
            out.append({"date": d, "time": pe.get("time"), "kind": "policy", "title": pe["title"], "source": pe["source"],
                        "impact": pe.get("impact")})
    return out + market_structure_events(start, end)


def _find_col(df, *keys, exclude=()):
    for c in df.columns:
        lc = str(c).lower()
        if any(k in lc for k in keys) and not any(x in lc for x in exclude):
            return c
    return None


def _to_et(value):
    """Return (date, 'HH:MM' or None, tz_known) in US Eastern time."""
    try:
        ts = pd.Timestamp(value)
    except Exception:
        return None, None, False
    if pd.isna(ts):
        return None, None, False
    if ts.tzinfo is None:
        return ts.date(), (ts.strftime("%H:%M") if (ts.hour or ts.minute) else None), False
    et = ts.tz_convert("America/New_York")
    return et.date(), (et.strftime("%H:%M") if (et.hour or et.minute) else None), True


_ECON_KIND_RULES = [
    (("fomc", "fed interest rate", "federal funds", "fed rate"), "fomc"),
    (("cpi", "consumer price"), "cpi"),
    (("nonfarm", "non-farm", "unemployment rate", "payroll"), "jobs"),
    (("ppi", "producer price"), "ppi"),
    (("retail sales",), "retail"),
    (("gdp",), "gdp"),
    (("pce", "personal income", "personal spending", "core pce"), "pce"),
]
_FOREIGN_CB_WORDS = ("ecb", "boe", "boj", "bank of japan", "bank of england", "european central bank", "interest rate decision")


_NOTABLE_ECON = ("jobless claims", "consumer sentiment", "consumer confidence", "ism", "pmi", "housing starts",
                 "home sales", "durable goods", "industrial production", "job openings", "jolts", "adp",
                 "fomc minutes", "fed chair", "powell", "warsh", "treasury refunding", "beige book")


def _bank_key(title: str):
    t = title.lower()
    for key, words in (("ecb", ("ecb", "european central bank")), ("boe", ("boe", "bank of england")),
                       ("boj", ("boj", "bank of japan"))):
        if any(w in t for w in words):
            return key
    return None


def parse_yahoo_economic(df) -> list[dict]:
    """Normalise Yahoo's economic-events calendar. Keeps US releases and major central-bank decisions."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return []
    d = df.reset_index()
    c_event = _find_col(d, "event", exclude=("time", "date"))
    c_region = _find_col(d, "region", "country")
    c_time = _find_col(d, "event time", "time", "date", "start")
    c_for = _find_col(d, "for", "period", exclude=("forecast",))
    c_exp = _find_col(d, "expected", "estimate", "consensus", "forecast")
    c_last = _find_col(d, "last", "prior", "previous")
    c_actual = _find_col(d, "actual")
    if not c_event or not c_time:
        return []
    out = []
    for _, r in d.iterrows():
        name = str(r[c_event]).strip()
        region = str(r[c_region]).strip().upper() if c_region else ""
        low = name.lower()
        is_us = region in ("US", "USA", "UNITED STATES", "U.S.") or (not region)
        is_cb = any(w in low for w in _FOREIGN_CB_WORDS) and region in ("EU", "EZ", "EMU", "GB", "UK", "JP", "EUR", "GBP", "JPY")
        if not (is_us or is_cb):
            continue
        day, t, tz_known = _to_et(r[c_time])
        if day is None:
            continue
        kind = "foreign_cb" if is_cb and not is_us else "econ_other"
        if is_us:
            for keys, k in _ECON_KIND_RULES:
                if any(kw in low for kw in keys):
                    kind = k
                    break
        bits = []
        for col, label in ((c_for, "for"), (c_exp, "expected"), (c_last, "prior"), (c_actual, "actual")):
            if col is not None and pd.notna(r[col]) and str(r[col]).strip() not in ("", "nan", "None", "-"):
                bits.append(f"{label} {r[col]}")
        out.append({"date": day, "time": t if tz_known else None, "kind": kind,
                    "title": name + (f" ({region})" if region and not is_us else ""),
                    "source": "Yahoo Finance economic calendar", "extra": ", ".join(bits) or None})
    return out


def parse_yahoo_earnings(df, min_market_cap: float = 50e9, max_items: int = 25) -> list[dict]:
    """Normalise Yahoo's earnings calendar and keep only large companies (the ones that can move the market)."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return []
    d = df.reset_index()
    c_sym = _find_col(d, "symbol", "ticker")
    c_name = _find_col(d, "company", "name", exclude=("event",))
    c_date = _find_col(d, "earnings date", "event start", "start date", "date")
    c_cap = _find_col(d, "marketcap", "market cap", "market_cap")
    c_timing = _find_col(d, "timing", "call time", "time", exclude=("date", "start"))
    c_est = _find_col(d, "eps estimate", "estimate")
    if not c_sym or not c_date:
        return []
    rows = []
    for _, r in d.iterrows():
        cap = num(r[c_cap]) if c_cap else None
        if cap is not None and cap < min_market_cap:
            continue
        day, t, tz_known = _to_et(r[c_date])
        if day is None:
            continue
        timing = str(r[c_timing]).strip() if c_timing and pd.notna(r[c_timing]) else ""
        tl = timing.lower()
        when = ("before the open" if tl in ("bmo", "before market open") or "before" in tl
                else "after the close" if tl in ("amc", "after market close") or "after" in tl else None)
        if when is None and tz_known and t:
            hh = int(t[:2])
            when = "before the open" if hh < 9 else "after the close" if hh >= 16 else None
        sym = str(r[c_sym]).strip().upper()
        name = str(r[c_name]).strip() if c_name and pd.notna(r[c_name]) else sym
        extra = []
        if cap:
            extra.append(f"market cap {fmt_big(cap)}")
        if c_est and pd.notna(r[c_est]) and num(r[c_est]) is not None:
            extra.append(f"EPS estimate {num(r[c_est]):.2f}")
        rows.append({"date": day, "time": None, "kind": "earnings", "symbol": sym, "cap": cap or 0, "when": when,
                     "title": f"{name} ({sym}) earnings" + (f", {when}" if when else ""),
                     "source": "Yahoo Finance earnings calendar", "extra": ", ".join(extra) or None})
    rows.sort(key=lambda x: -x["cap"])
    return rows[:max_items]


_POLITICS_RX = re.compile(
    r"\b(shutdown|tariffs?|sanctions?|war|ceasefire|iran|china|russia|ukraine|israel|taiwan|election|congress|senate|"
    r"house speaker|white house|president|supreme court|executive order|opec|strike|debt ceiling|trade (?:deal|talks|war)|"
    r"treasury|geopolitic\w*|missile|invasion|stimulus|tax bill|regulation|antitrust|impeach\w*|summit)\b", re.I)


def political_headlines(news_items: list[dict], now_utc: pd.Timestamp, days: int = 7, limit: int = 10) -> list[dict]:
    """Recent market headlines that mention political or geopolitical developments.
    These are news, not scheduled events, and are labelled that way in the app."""
    out, seen = [], set()
    for it in news_items:
        if it.get("time") is None or (now_utc - it["time"]).total_seconds() > days * 86400:
            continue
        text = it["title"] + " " + (it.get("summary") or "")[:300]
        hits = sorted({m.lower() for m in _POLITICS_RX.findall(text)})
        key = it["title"].strip().lower()
        if hits and key not in seen:
            seen.add(key)
            out.append({**it, "topics": hits})
    out.sort(key=lambda x: x["time"], reverse=True)
    return out[:limit]


def build_market_calendar(today: date, days: int = 14, now_hm: tuple | None = None, yahoo_econ=None,
                          yahoo_earnings=None, user_events=None, spy_impact: dict | None = None) -> list[dict]:
    """Every known event from today through today + `days`, merged and de-duplicated, newest first by date and time."""
    end = today + timedelta(days=days)
    events = builtin_events(today, end)

    # Yahoo's live economic calendar: attach expected/prior to the matching built-in event, add the rest.
    for y in parse_yahoo_economic(yahoo_econ):
        if not (today <= y["date"] <= end):
            continue
        matches = [e for e in events if e["date"] == y["date"] and e["kind"] == y["kind"] and y["kind"] != "econ_other"
                   and (y["kind"] != "foreign_cb" or _bank_key(e["title"]) == _bank_key(y["title"]))]
        if matches:
            if y.get("extra"):
                for e in matches:
                    e["extra"] = "; ".join(filter(None, [e.get("extra"), f"{y['title']}: {y['extra']}"]))
            continue
        if y["kind"] == "econ_other":
            y["impact"] = "Medium" if any(w in y["title"].lower() for w in _NOTABLE_ECON) else "Low"
        events.append(y)
    for er in parse_yahoo_earnings(yahoo_earnings) if isinstance(yahoo_earnings, pd.DataFrame) else (yahoo_earnings or []):
        if today <= er["date"] <= end:
            events.append(er)
    for ue in user_events or []:
        try:
            d = date.fromisoformat(str(ue["date"]))
        except Exception:
            continue
        if today <= d <= end:
            events.append({"date": d, "time": ue.get("time") or None, "kind": "user", "title": ue["title"],
                           "source": "Added by you", "extra": ue.get("note") or None,
                           "impact": ue.get("impact") or "Medium", "category_override": ue.get("category")})

    # Drop releases that already happened today (by ET clock)
    out = []
    for e in events:
        if e["date"] == today and now_hm and e.get("time"):
            hh, mm = int(e["time"][:2]), int(e["time"][3:5])
            if now_hm >= (hh, mm) and e["kind"] not in ("holiday", "early_close"):
                continue
        category, impact, why = EVENT_GUIDE.get(e["kind"], EVENT_GUIDE["econ_other"])
        e["category"] = e.pop("category_override", None) or category
        e["impact"] = e.get("impact") or impact
        e["why"] = why
        e["trading_days"] = trading_days_until(today, e["date"])
        sens = (spy_impact or {}).get("macro", {}).get(e["kind"], {})
        e["spy_ratio"] = sens.get("ratio")
        e["spy_avg"] = sens.get("avg_abs")
        out.append(e)
    out.sort(key=lambda e: (e["date"], e.get("time") or "99:99", IMPACT_ORDER.get(e["impact"], 9)))
    return out
