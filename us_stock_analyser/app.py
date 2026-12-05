"""
US Stock Analyser
-----------------
Pick a US stock and get a scored read on its technicals, fundamentals, recent
news and upcoming events, plus a verdict: buy today, or the level to buy at.
It also measures how the stock has actually reacted to earnings and to Fed,
inflation and jobs-report days, and sizes positions to cap the loss per trade.

Run with:   streamlit run app.py
Data:       Yahoo Finance via the yfinance package (free, no API key).
Educational tool only. Not financial advice.
"""
from __future__ import annotations

import html
import json
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

import analysis as A

ET = ZoneInfo("America/New_York")

GREEN, RED, AMBER, BLUE, OCHRE, PLUM = "#1E7A5A", "#B23A2E", "#A8670F", "#1A4480", "#B8862B", "#7A4FA0"
TONES = {  # verdict colour, card background
    "BUY": (GREEN, "#E9F4EF"),
    "WAIT": (AMBER, "#FBF2E2"),
    "AVOID": (RED, "#F9EAE7"),
}

EXCHANGES = {"NMS": "Nasdaq", "NGM": "Nasdaq", "NCM": "Nasdaq", "NYQ": "NYSE", "ASE": "NYSE American",
             "PCX": "NYSE Arca", "BTS": "Cboe", "PNK": "OTC"}

POPULAR = {
    "AAPL": "Apple", "MSFT": "Microsoft", "NVDA": "Nvidia", "ANT": "Anthropic", "AMZN": "Amazon", "GOOGL": "Alphabet",
    "META": "Meta Platforms", "TSLA": "Tesla", "AVGO": "Broadcom", "BRK-B": "Berkshire Hathaway",
    "JPM": "JPMorgan Chase", "V": "Visa", "MA": "Mastercard", "LLY": "Eli Lilly", "UNH": "UnitedHealth",
    "JNJ": "Johnson & Johnson", "XOM": "Exxon Mobil", "CVX": "Chevron", "WMT": "Walmart", "COST": "Costco",
    "PG": "Procter & Gamble", "KO": "Coca-Cola", "PEP": "PepsiCo", "HD": "Home Depot", "MCD": "McDonald's",
    "NFLX": "Netflix", "AMD": "AMD", "INTC": "Intel", "QCOM": "Qualcomm", "ORCL": "Oracle",
    "CRM": "Salesforce", "ADBE": "Adobe", "NOW": "ServiceNow", "PLTR": "Palantir", "UBER": "Uber",
    "DIS": "Disney", "BAC": "Bank of America", "GS": "Goldman Sachs", "CAT": "Caterpillar",
    "BA": "Boeing", "NKE": "Nike", "SBUX": "Starbucks", "PFE": "Pfizer", "MRK": "Merck",
    "ABBV": "AbbVie", "T": "AT&T", "VZ": "Verizon", "SPY": "S&P 500 ETF", "QQQ": "Nasdaq-100 ETF",
}


# --------------------------------------------------------------------------
# Small rendering helpers
# --------------------------------------------------------------------------
def h(x) -> str:
    """Escape for HTML blocks. '$' becomes an entity so Streamlit never reads it as maths."""
    return html.escape(str(x)).replace("$", "&#36;")


def md(x) -> str:
    """Escape for Streamlit markdown text."""
    s = str(x)
    for ch in "\\`*_{}[]<>#|$~":
        s = s.replace(ch, "\\" + ch)
    return s


def html_block(s: str) -> None:
    """Render HTML; strip indentation and blank lines so markdown can't turn it into a code block."""
    clean = "\n".join(line.strip() for line in s.splitlines() if line.strip())
    st.markdown(clean, unsafe_allow_html=True)


def show_chart(fig) -> None:
    cfg = {"displayModeBar": False}
    try:
        st.plotly_chart(fig, width="stretch", config=cfg)
    except Exception:
        st.plotly_chart(fig, use_container_width=True, config=cfg)


def show_table(df: pd.DataFrame, **kw) -> None:
    try:
        st.dataframe(df, hide_index=True, width="stretch", **kw)
    except Exception:
        st.dataframe(df, hide_index=True, use_container_width=True, **kw)


def label_for(sym: str) -> str:
    return f"{POPULAR[sym]} ({sym})" if sym in POPULAR else sym


def score_colour(s):
    if s is None:
        return "#8A939C"
    return GREEN if s >= A.BUY_THRESHOLD else AMBER if s >= A.WAIT_THRESHOLD else RED


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Public+Sans:wght@400;500;600;700;800&display=swap');
.sa{font-family:'Public Sans',system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;font-variant-numeric:tabular-nums;}
.sa-head{display:flex;flex-wrap:wrap;align-items:flex-end;justify-content:space-between;gap:8px 24px;margin:0 0 18px;}
.sa-name{font-size:2.15rem;font-weight:800;letter-spacing:-0.025em;line-height:1.1;margin:0;}
.sa-sub{font-size:0.95rem;opacity:0.72;margin-top:6px;}
.sa-price{text-align:right;}
.sa-price .p{font-size:2.15rem;font-weight:700;letter-spacing:-0.02em;line-height:1.1;}
.sa-price .c{font-size:1rem;font-weight:600;margin-top:4px;}
.sa-card{color:#18212B;border-radius:6px;}
.sa-verdict{padding:22px 26px 20px;border-left:8px solid var(--tone);background:var(--bg);}
.sa-vtop{display:flex;justify-content:space-between;gap:16px;align-items:flex-start;}
.sa-when{font-size:0.88rem;color:#4A5561;margin-bottom:2px;}
.sa-title{font-size:2.5rem;font-weight:800;letter-spacing:-0.03em;line-height:1.05;color:var(--tone);margin:0;}
.sa-overall{text-align:right;min-width:92px;}
.sa-overall .n{font-size:2.6rem;font-weight:800;line-height:1;color:var(--tone);}
.sa-overall .l{font-size:0.8rem;color:#4A5561;}
.sa-summary{font-size:1.05rem;line-height:1.55;margin:12px 0 18px;max-width:62ch;}
.sa-plan{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:2px;background:rgba(24,33,43,0.10);border-radius:4px;overflow:hidden;}
.sa-plan div{background:#FFFFFF;padding:10px 12px;}
.sa-plan .k{font-size:0.78rem;color:#4A5561;}
.sa-plan .v{font-size:1.12rem;font-weight:700;margin-top:2px;}
.sa-plan .s{font-size:0.75rem;color:#5B6672;margin-top:2px;}
.sa-notes{margin-top:12px;font-size:0.92rem;line-height:1.5;color:#2D3742;}
.sa-pos{margin-top:10px;}
.sa-pos div{background:#F4F6F8;}
.sa-risk{margin:12px 0 0;padding:10px 14px;background:#FFFFFF;border-left:3px solid #B23A2E;font-size:0.9rem;line-height:1.5;color:#2D3742;}
.sa-risk b{color:#18212B;}
.sa-risk p{margin:3px 0;}
.sa-notes p{margin:4px 0;}
.sa-ladder{background:#FFFFFF;border:1px solid #D9DEE3;padding:16px 14px;}
.sa-ladder .cap{font-size:0.85rem;font-weight:600;color:#4A5561;margin-bottom:8px;}
.sa-lw{position:relative;height:300px;}
.sa-track{position:absolute;left:0;top:0;bottom:0;width:30%;border-left:2px solid #D9DEE3;}
.sa-zone{position:absolute;left:0;right:0;border-top:2px solid var(--tone);border-bottom:2px solid var(--tone);background:var(--zone);}
.sa-tick{position:absolute;left:-2px;right:-14px;height:2px;}
.sa-lab{position:absolute;left:34%;right:0;transform:translateY(-50%);display:flex;justify-content:space-between;gap:8px;font-size:0.9rem;white-space:nowrap;}
.sa-lab .n{color:#4A5561;}
.sa-lab .v{font-weight:700;}
.sa-pillars{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));border:1px solid #D9DEE3;border-radius:6px;background:#FFFFFF;color:#18212B;margin:18px 0 6px;}
.sa-pillar{padding:14px 16px;border-left:1px solid #D9DEE3;}
.sa-pillar:first-child{border-left:none;}
.sa-pillar .t{font-size:0.86rem;font-weight:600;color:#4A5561;}
.sa-pillar .n{font-size:1.7rem;font-weight:800;line-height:1.15;margin-top:2px;}
.sa-pillar .bar{height:6px;background:#EDF0F2;border-radius:3px;margin:8px 0 6px;overflow:hidden;}
.sa-pillar .bar i{display:block;height:100%;border-radius:3px;}
.sa-pillar .w{font-size:0.75rem;color:#5B6672;}
.sa-news{list-style:none;padding:0;margin:0;}
.sa-news li{padding:10px 0;border-bottom:1px solid rgba(128,128,128,0.22);}
.sa-news a{color:inherit;text-decoration:none;font-weight:600;}
.sa-news a:hover{text-decoration:underline;}
.sa-news .meta{font-size:0.8rem;opacity:0.7;margin-top:3px;}
.sa-chip{display:inline-block;font-size:0.72rem;font-weight:700;padding:1px 7px;border-radius:9px;margin-right:6px;vertical-align:1px;}
.sa-foot{font-size:0.8rem;opacity:0.7;margin-top:28px;line-height:1.5;}
.sa-evhead{margin:4px 0 14px;}
.sa-evhead .t{font-size:1.9rem;font-weight:800;letter-spacing:-0.025em;line-height:1.15;}
.sa-evhead .d{font-size:0.95rem;opacity:0.72;margin-top:4px;}
.sa-day{background:#FFFFFF;color:#18212B;border:1px solid #D9DEE3;border-radius:6px;margin:0 0 12px;overflow:hidden;}
.sa-dayh{display:flex;justify-content:space-between;align-items:baseline;gap:12px;padding:10px 16px;background:#F1F3F1;border-bottom:1px solid #D9DEE3;}
.sa-dayh .n{font-weight:700;font-size:1rem;}
.sa-dayh .w{font-size:0.82rem;color:#4A5561;}
.sa-ev{display:grid;grid-template-columns:86px 1fr;gap:4px 14px;padding:11px 16px;border-top:1px solid #EDF0F2;}
.sa-ev:first-of-type{border-top:none;}
.sa-ev .tm{font-size:0.85rem;font-weight:600;color:#4A5561;padding-top:2px;font-variant-numeric:tabular-nums;}
.sa-ev .ti{font-weight:650;font-size:0.98rem;line-height:1.35;}
.sa-ev .wh{font-size:0.85rem;color:#3A4550;line-height:1.45;margin-top:3px;}
.sa-ev .ex{font-size:0.82rem;color:#1A4480;margin-top:3px;}
.sa-ev .src{font-size:0.75rem;color:#6B7580;margin-top:3px;}
.sa-tag{display:inline-block;font-size:0.7rem;font-weight:700;padding:1px 7px;border-radius:9px;margin:0 6px 0 0;vertical-align:2px;}
.sa-imp-High{color:#FFFFFF;background:#B23A2E;}
.sa-imp-Medium{color:#7A4A06;background:#F6E3C4;}
.sa-imp-Low{color:#4A5561;background:#ECEFF2;}
.sa-imp-Info{color:#1A4480;background:#E3EAF4;}
.sa-cat{color:#4A5561;background:#ECEFF2;}
.sa-sum{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));border:1px solid #D9DEE3;border-radius:6px;background:#FFFFFF;color:#18212B;margin:0 0 16px;}
.sa-sum > div{padding:12px 16px;border-left:1px solid #D9DEE3;}
.sa-sum > div:first-child{border-left:none;}
.sa-sum .k{font-size:0.8rem;color:#4A5561;}
.sa-sum .v{font-size:1.05rem;font-weight:700;margin-top:2px;line-height:1.3;}
@media (max-width:760px){.sa-ev{grid-template-columns:1fr;}.sa-sum{grid-template-columns:1fr;}.sa-sum > div{border-left:none;border-top:1px solid #D9DEE3;}.sa-sum > div:first-child{border-top:none;}}
@media (max-width:760px){
.sa-plan{grid-template-columns:repeat(2,minmax(0,1fr));}
.sa-pillars{grid-template-columns:repeat(2,minmax(0,1fr));}
.sa-pillar:nth-child(3){border-left:none;}
.sa-pillar:nth-child(n+3){border-top:1px solid #D9DEE3;}
.sa-title{font-size:2rem;}
.sa-price{text-align:left;}
}
</style>
"""


# --------------------------------------------------------------------------
# Data loading (cached so re-renders don't re-download)
# --------------------------------------------------------------------------
def _safe(fn, default=None):
    try:
        v = fn()
        return default if v is None else v
    except Exception:
        return default


@st.cache_data(ttl=600, show_spinner=False)
def load_history(symbol: str) -> pd.DataFrame:
    df = yf.Ticker(symbol).history(period="2y", interval="1d", auto_adjust=True)
    if df is None or df.empty:
        return pd.DataFrame()
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    return df


@st.cache_data(ttl=900, show_spinner=False)
def load_details(symbol: str) -> dict:
    t = yf.Ticker(symbol)
    info = _safe(lambda: t.info, {}) or {}
    news = _safe(lambda: t.get_news(count=30), None) or _safe(lambda: t.news, []) or []
    cal = _safe(lambda: t.calendar, {})
    if isinstance(cal, pd.DataFrame):  # older yfinance returned a DataFrame
        cal = {str(i): list(r.dropna().values) for i, r in cal.iterrows()} if not cal.empty else {}
    earnings = _safe(lambda: t.get_earnings_dates(limit=12), None)
    return {"info": dict(info), "news": list(news), "calendar": dict(cal or {}), "earnings": earnings}


MEGA_CAPS = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "AVGO", "TSLA", "BRK-B", "JPM", "LLY", "V", "WMT", "ORCL",
             "MA", "COST", "NFLX", "XOM", "JNJ", "HD", "PG", "UNH", "ADBE", "MU", "FDX", "NKE", "ANT"]
EVENTS_FILE = Path(__file__).with_name("my_events.json")


@st.cache_data(ttl=3600, show_spinner=False)
def load_yahoo_calendars(start_iso: str, end_iso: str) -> dict:
    """Yahoo's live economic and earnings calendars (yfinance >= 1.0). Any failure is reported, never hidden."""
    out = {"econ": None, "earnings": None, "problems": []}
    Cal = getattr(yf, "Calendars", None)
    if Cal is None:
        out["problems"].append("this yfinance version has no live calendars (run: pip install -U yfinance)")
        return out
    try:
        cal = Cal(start=start_iso, end=end_iso)
    except Exception as e:
        out["problems"].append(f"calendars unavailable ({type(e).__name__})")
        return out
    try:
        out["econ"] = cal.get_economic_events_calendar(limit=100)
    except Exception as e:
        out["problems"].append(f"economic calendar didn't load ({type(e).__name__})")
    try:
        out["earnings"] = cal.get_earnings_calendar(market_cap=50_000_000_000, limit=100)
    except TypeError:
        out["earnings"] = _safe(lambda: cal.get_earnings_calendar(limit=100), None)
    except Exception as e:
        out["problems"].append(f"earnings calendar didn't load ({type(e).__name__})")
    return out


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def load_megacap_earnings(start_iso: str, end_iso: str) -> list:
    """Fallback when the market-wide earnings calendar fails: check the largest companies one by one."""
    start, end = date.fromisoformat(start_iso), date.fromisoformat(end_iso)
    rows = []
    for sym in MEGA_CAPS:
        cal = _safe(lambda: yf.Ticker(sym).calendar, {}) or {}
        if not isinstance(cal, dict):
            continue
        ed = cal.get("Earnings Date")
        for x in ed if isinstance(ed, (list, tuple)) else [ed]:
            d = A.to_date(x)
            if d and start <= d <= end:
                rows.append({"date": d, "time": None, "kind": "earnings", "symbol": sym,
                             "title": f"{POPULAR.get(sym, sym)} ({sym}) earnings",
                             "source": "Yahoo Finance company calendar", "extra": None})
                break
    return rows


@st.cache_data(ttl=1800, show_spinner=False)
def load_market_news() -> list:
    raw = []
    for sym in ("SPY", "^GSPC", "QQQ", "DIA"):
        t = yf.Ticker(sym)
        raw += _safe(lambda: t.get_news(count=20), None) or _safe(lambda: t.news, []) or []
    search = getattr(yf, "Search", None)
    if search is not None:
        for q in ("stock market", "government shutdown", "tariffs"):
            raw += _safe(lambda: search(q, news_count=15).news, []) or []
    return raw


def load_user_events() -> list:
    try:
        data = json.loads(EVENTS_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_user_events(events: list) -> bool:
    try:
        EVENTS_FILE.write_text(json.dumps(events, indent=2), encoding="utf-8")
        return True
    except Exception:
        return False


def fmt_time(t) -> str:
    if not t:
        return "All day"
    hh, mm = int(t[:2]), int(t[3:5])
    suffix = "a.m." if hh < 12 else "p.m."
    return f"{(hh % 12) or 12}:{mm:02d} {suffix}"


def run_analysis(symbol: str, style: str):
    hist = load_history(symbol)
    if hist.empty:
        raise LookupError(f"No price data came back for “{symbol}”. Check the ticker symbol (for example BRK-B, not BRK.B).")
    details = load_details(symbol)
    spy = _safe(lambda: load_history("SPY"), None)
    result = A.analyse(hist, details["info"], details["news"], details["calendar"],
                       details["earnings"], spy, style, datetime.now(ET), symbol)
    return result, details["info"]


def explain_error(e: Exception) -> str:
    text = f"{type(e).__name__}: {e}"
    if "RateLimit" in text or "Too Many Requests" in text or "429" in text:
        return "Yahoo Finance is limiting requests right now. Wait a minute, then run the analysis again."
    if isinstance(e, (LookupError, ValueError)):
        return str(e)
    return f"Couldn't load data ({text}). Check your internet connection, or update yfinance with: pip install -U yfinance"


def market_status(now: datetime) -> str:
    if now.weekday() >= 5:
        return "US market is closed for the weekend, so “today” means the next session."
    if now.time() < time(9, 30):
        return "Pre-market: prices are from the last close. The plan applies to today's session."
    if now.time() >= time(16, 0):
        return "After the close: the plan applies to the next session."
    return "Market is open. Prices from Yahoo can lag by up to 15 minutes."


# --------------------------------------------------------------------------
# Page sections
# --------------------------------------------------------------------------
def render_header(symbol, info, tech):
    name = info.get("longName") or info.get("shortName") or symbol
    bits = [symbol]
    if info.get("exchange"):
        bits.append(EXCHANGES.get(str(info["exchange"]), str(info["exchange"])))
    if info.get("sector"):
        bits.append(f"{info['sector']}, {info.get('industry', '')}".rstrip(", "))
    if A.num(info.get("marketCap")):
        bits.append(f"market cap {A.fmt_big(A.num(info['marketCap']))}")
    chg = tech["price"] / tech["prev_close"] - 1 if tech["prev_close"] else 0
    col = GREEN if chg >= 0 else RED
    sub = " / ".join(bits)
    as_of = pd.Timestamp(tech["as_of"]).strftime("%b %d, %Y")
    html_block(f"""
    <div class="sa sa-head">
    <div><div class="sa-name">{h(name)}</div><div class="sa-sub">{h(sub)}</div></div>
    <div class="sa-price"><div class="p">{h(A.fmt_price(tech['price']))}</div>
    <div class="c" style="color:{col}">{h(A.fmt_pct(chg, 2, sign=True))} on the day, as of {h(as_of)}</div></div>
    </div>""")
    if info.get("currency") and info.get("currency") != "USD":
        st.warning("This listing doesn't trade in US dollars. The app is tuned for US-listed stocks.")


def render_verdict(res, pos=None):
    v = res["verdict"]
    tone, bg = TONES[v["code"]]
    today = datetime.now(ET)
    notes = []
    if v.get("alt"):
        notes.append(v["alt"])
    if v.get("rr_note"):
        notes.append(v["rr_note"])
    notes_html = "".join(f"<p>{h(n)}</p>" for n in notes)
    entry = f"{A.fmt_price(v['entry_low'])} to {A.fmt_price(v['entry_high'])}"
    html_block(f"""
    <div class="sa sa-card sa-verdict" style="--tone:{tone};--bg:{bg}">
    <div class="sa-vtop">
    <div><div class="sa-when">Verdict for {h(today.strftime('%A, %b %d'))}</div>
    <div class="sa-title">{h(v['title'])}</div></div>
    <div class="sa-overall"><div class="n">{res['overall']:.0f}</div><div class="l">overall score / 100</div></div>
    </div>
    <div class="sa-summary">{h(v['summary'])}</div>
    <div class="sa-plan">
    <div><div class="k">Buy zone</div><div class="v">{h(entry)}</div></div>
    <div><div class="k">Stop-loss</div><div class="v">{h(A.fmt_price(v['stop']))}</div><div class="s">{h(v['stop_label'])}</div></div>
    <div><div class="k">First target</div><div class="v">{h(A.fmt_price(v['target']))}</div><div class="s">{h(v['target_label'])}</div></div>
    <div><div class="k">Reward : risk</div><div class="v">{v['rr']:.1f} : 1</div></div>
    </div>
    {position_html(v, pos)}
    <div class="sa-notes">{notes_html}</div>
    {risk_html(v)}
    </div>""")


def position_html(v, pos) -> str:
    if not pos:
        return ""
    if pos["shares"] <= 0:
        return ('<div class="sa-notes"><p>At your risk setting the stop is too far away to buy even one share. '
                'Raise the account size or the risk per trade, or skip this one.</p></div>')
    cut = "full size" if pos["multiplier"] == 1 else f"{pos['multiplier']:.0%} size: " + ", ".join(pos["reasons"])
    sell_by = v["exit_by"].strftime("%b %d") + " close" if v.get("exit_by") else "no deadline"
    sell_note = "day before earnings" if v.get("exit_by") else "hold while the plan works"
    cap = " (capped at account size)" if pos["capped"] else ""
    return f"""<div class="sa-plan sa-pos">
    <div><div class="k">Position size</div><div class="v">{pos['shares']:,} share{'' if pos['shares'] == 1 else 's'}</div><div class="s">{h(A.fmt_price(pos['value']))}{h(cap)}</div></div>
    <div><div class="k">Loss if stopped</div><div class="v">{h(A.fmt_price(pos['planned_loss']))}</div><div class="s">{pos['planned_loss_pct']:.2f}% of account</div></div>
    <div><div class="k">Sell by</div><div class="v">{h(sell_by)}</div><div class="s">{h(sell_note)}</div></div>
    <div><div class="k">Sizing</div><div class="v" style="font-size:0.95rem">{h(cut)}</div></div>
    </div>"""


def risk_html(v) -> str:
    notes = list(v.get("risk_notes") or [])
    if not notes:
        return ""
    body = "".join(f"<p>{h(n)}</p>" for n in notes)
    return f'<div class="sa-risk"><b>Event risk while you hold</b>{body}</div>' 


def render_context(res):
    regime = res.get("regime")
    tech = res["technical"]
    if regime:
        st.caption(md(f"Market backdrop: {regime['text']}"))
    if tech["history_days"] < 200:
        miss = [m for m in tech["missing"] if m["days_left"] > 0]
        nxt = min(miss, key=lambda m: m["days_left"]) if miss else None
        since = res.get("first_trade") or tech["first_date"]
        lines = [f"**Short price history: {tech['history_days']} trading days (since {since:%b %d, %Y}).** "
                 f"The chart score uses {100 * tech['coverage']:.0f}% of the usual signals, so it is pulled toward "
                 f"neutral (50) by the same share. See the Technical tab for what's missing and when it arrives."]
        if tech["history_days"] < A.MIN_DAYS_FOR_BUY:
            lines.append(f"No \"Buy zone today\" call until {A.MIN_DAYS_FOR_BUY} trading days of history; "
                         f"levels shown are provisional and the position size is halved.")
        if nxt:
            lines.append(f"Next signal to switch on: {md(nxt['signal'])}, around {nxt['available_about']:%b %d}.")
        st.info("  \n".join(lines))


def render_ladder(res):
    v = res["verdict"]
    price = res["technical"]["price"]
    tone, _ = TONES[v["code"]]
    lo = min(v["stop"], price, v["entry_low"])
    hi = max(v["target"], price, v["entry_high"])
    pad = (hi - lo) * 0.10 or price * 0.02
    lo, hi = lo - pad, hi + pad

    def top(x):
        return (hi - x) / (hi - lo) * 100

    marks = [
        ("First target", v["target"], GREEN),
        ("Price now", price, "#18212B"),
        ("Buy zone", (v["entry_low"] + v["entry_high"]) / 2, tone),
        ("Stop-loss", v["stop"], RED),
    ]
    marks.sort(key=lambda m: top(m[1]))
    # nudge labels apart so they never overlap (lines stay at the true price)
    pos = [top(m[1]) for m in marks]
    gap = 11.0
    pos[0] = max(pos[0], 4.0)
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    pos[-1] = min(pos[-1], 96.0)
    for i in range(len(pos) - 2, -1, -1):
        pos[i] = min(pos[i], pos[i + 1] - gap)

    ticks = "".join(
        f'<div class="sa-tick" style="top:{top(val):.2f}%;background:{col}"></div>'
        for name, val, col in marks if name != "Buy zone"
    )
    zone_text = A.fmt_price(v["entry_low"]) + "–" + format(v["entry_high"], ",.2f")
    labels = "".join(
        f'<div class="sa-lab" style="top:{p:.2f}%"><span class="n">{h(name)}</span>'
        f'<span class="v" style="color:{col}">{h(zone_text if name == "Buy zone" else A.fmt_price(val))}</span></div>'
        for (name, val, col), p in zip(marks, pos)
    )
    z_top, z_bot = top(v["entry_high"]), top(v["entry_low"])
    html_block(f"""
    <div class="sa sa-card sa-ladder" style="--tone:{tone};--zone:{tone}22">
    <div class="cap">Where the price sits in the plan</div>
    <div class="sa-lw">
    <div class="sa-track"><div class="sa-zone" style="top:{z_top:.2f}%;height:{max(z_bot - z_top, 1.2):.2f}%"></div>{ticks}</div>
    {labels}
    </div></div>""")


def render_pillars(res):
    names = [("technical", "Technical"), ("fundamental", "Fundamental"), ("news", "News"), ("events", "Events")]
    cells = []
    for key, label in names:
        s = res["pillars"][key]
        w = res["weights"][key]
        col = score_colour(s)
        num_txt = "n/a" if s is None else f"{s:.0f}"
        width = 0 if s is None else s
        weight_txt = "left out (no data)" if s is None else f"counts {w * 100:.0f}% of overall"
        cells.append(f"""<div class="sa-pillar"><div class="t">{label}</div>
        <div class="n" style="color:{col}">{num_txt}</div>
        <div class="bar"><i style="width:{width:.0f}%;background:{col}"></i></div>
        <div class="w">{weight_txt}</div></div>""")
    html_block(f'<div class="sa sa-pillars">{"".join(cells)}</div>')


def render_reasons(res):
    v = res["verdict"]
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Working for it**")
        st.markdown("\n".join(f"- {md(s)}" for s in v["strengths"]) or "Nothing stands out.")
    with c2:
        st.markdown("**Working against it**")
        st.markdown("\n".join(f"- {md(s)}" for s in v["concerns"]) or "No major red flags.")


def price_chart(res, symbol):
    tech = res["technical"]
    v = res["verdict"]
    tone, _ = TONES[v["code"]]
    d = tech["frame"].tail(130)
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.025,
                        row_heights=[0.58, 0.12, 0.15, 0.15])
    fig.add_trace(go.Candlestick(x=d.index, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"],
                                 name=symbol, increasing_line_color=GREEN, decreasing_line_color=RED,
                                 increasing_fillcolor=GREEN, decreasing_fillcolor=RED, showlegend=False), 1, 1)
    for col, colour, name in (("SMA20", OCHRE, "20-day avg"), ("SMA50", BLUE, "50-day avg"), ("SMA200", PLUM, "200-day avg")):
        fig.add_trace(go.Scatter(x=d.index, y=d[col], mode="lines", line=dict(color=colour, width=1.5), name=name), 1, 1)
    fig.add_hrect(y0=v["entry_low"], y1=v["entry_high"], fillcolor=tone, opacity=0.18, line_width=0,
                  annotation_text="Buy zone", annotation_position="top left", row=1, col=1)
    fig.add_hline(y=v["stop"], line=dict(color=RED, dash="dash", width=1.2), row=1, col=1,
                  annotation_text=f"Stop {A.fmt_price(v['stop'])}", annotation_position="bottom right")
    fig.add_hline(y=v["target"], line=dict(color=GREEN, dash="dash", width=1.2), row=1, col=1,
                  annotation_text=f"Target {A.fmt_price(v['target'])}", annotation_position="top right")
    vol_cols = [GREEN if c >= o else RED for o, c in zip(d["Open"], d["Close"])]
    fig.add_trace(go.Bar(x=d.index, y=d["Volume"], marker_color=vol_cols, opacity=0.55, name="Volume", showlegend=False), 2, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d["RSI"], line=dict(color=BLUE, width=1.4), name="RSI", showlegend=False), 3, 1)
    fig.add_hline(y=70, line=dict(color=RED, width=0.8, dash="dot"), row=3, col=1)
    fig.add_hline(y=30, line=dict(color=GREEN, width=0.8, dash="dot"), row=3, col=1)
    hist_cols = [GREEN if x >= 0 else RED for x in d["MACD_hist"].fillna(0)]
    fig.add_trace(go.Bar(x=d.index, y=d["MACD_hist"], marker_color=hist_cols, opacity=0.6, name="MACD histogram", showlegend=False), 4, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d["MACD"], line=dict(color=BLUE, width=1.3), name="MACD", showlegend=False), 4, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d["MACD_signal"], line=dict(color=OCHRE, width=1.3), name="Signal", showlegend=False), 4, 1)

    lo = min(float(d["Low"].min()), v["stop"])
    hi = max(float(d["High"].max()), v["target"])
    pad = (hi - lo) * 0.04
    fig.update_yaxes(range=[lo - pad, hi + pad], row=1, col=1, title_text="Price")
    fig.update_yaxes(title_text="Vol", row=2, col=1, showticklabels=False)
    fig.update_yaxes(title_text="RSI", row=3, col=1, range=[0, 100], tickvals=[30, 50, 70])
    fig.update_yaxes(title_text="MACD", row=4, col=1)
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])], rangeslider_visible=False)
    fig.update_layout(height=720, margin=dict(l=8, r=8, t=36, b=8), hovermode="x unified",
                      legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
                      font=dict(family="Public Sans, system-ui, sans-serif"))
    return fig


def tab_technical(res):
    tech = res["technical"]
    rows = pd.DataFrame(tech["rows"])
    if not rows.empty:
        rows["Points"] = rows.apply(lambda r: f"{r['Points']} / {r['Max']}", axis=1)
        show_table(rows[["Signal", "Value", "Read", "Points"]])
    st.markdown(
        f"Trend: **{md(tech['trend'])}**. Daily volatility (ATR 14): **{md(A.fmt_price(tech['atr']))}**. "
        f"{md(tech['range_label'].replace('Position in ', '').capitalize())}: **{md(A.fmt_price(tech['low_52w']))}** to **{md(A.fmt_price(tech['high_52w']))}**. "
        f"1-month return {md(A.fmt_pct(tech['ret_1m'], sign=True))}, 3-month {md(A.fmt_pct(tech['ret_3m'], sign=True))}."
    )
    if tech["missing"]:
        st.markdown(f"**Signals not available yet** (this stock has {tech['history_days']} trading days of history; "
                    f"the score above uses {100 * tech['coverage']:.0f}% of the full signal set)")
        show_table(pd.DataFrame([{
            "Signal": m["signal"],
            "Needs": f"{m['needs']} trading days",
            "Available": "now" if not m["days_left"] else f"in {m['days_left']} trading days (about {m['available_about']:%b %d, %Y})",
            "Used instead": m["replaced_by"] or "nothing (left out)",
        } for m in tech["missing"]]))
        st.caption("Dates count weekdays only, so market holidays can push them back a day or two.")
    price = tech["price"]
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Support below**")
        sup = sorted(tech["supports"], key=lambda s: -s["price"])[:5]
        if sup:
            show_table(pd.DataFrame([{"Level": A.fmt_price(s["price"]), "From price": A.fmt_pct(s["price"] / price - 1, sign=True),
                                      "What it is": s["label"], "Strength": "●" * min(5, s["strength"])} for s in sup]))
        else:
            st.caption("No support found below the current price in the last year.")
    with c2:
        st.markdown("**Resistance above**")
        resi = sorted(tech["resistances"], key=lambda r: r["price"])[:5]
        if resi:
            show_table(pd.DataFrame([{"Level": A.fmt_price(r["price"]), "From price": A.fmt_pct(r["price"] / price - 1, sign=True),
                                      "What it is": r["label"], "Strength": "●" * min(5, r["strength"])} for r in resi]))
        else:
            st.caption("Trading at a 52-week high: no overhead resistance in the last year.")


def tab_fundamental(res, info):
    fund = res["fundamental"]
    snap = []
    for label, key, kind in (("Trailing P/E", "trailingPE", "x"), ("Price / book", "priceToBook", "x"),
                             ("Operating margin", "operatingMargins", "pct"), ("Beta", "beta", "x"),
                             ("Dividend yield", "trailingAnnualDividendYield", "pct")):
        val = A.num(info.get(key))
        if val is not None:
            snap.append(f"{label} {A.fmt_pct(val) if kind == 'pct' else f'{val:.2f}'}")
    if snap:
        st.caption(md(". ".join(snap)) + ".")
    if fund["note"]:
        st.info(fund["note"])
    if fund["rows"]:
        df = pd.DataFrame(fund["rows"])
        df["Points"] = df.apply(lambda r: f"{r['Points']} / {r['Max']}", axis=1)
        show_table(df[["Metric", "Value", "Read", "Points"]])
    st.caption("Thresholds are market-wide rules of thumb. Some sectors (banks, utilities, REITs) naturally carry more debt "
               "or lower growth, so compare against peers before acting.")


def tab_news(res):
    news = res["news"]
    st.markdown(f"News score **{news['score']:.0f}** from {news['recent']} article(s) in the last 3 weeks. "
                "Newer stories and ones about earnings, guidance, deals or legal issues count more.")
    if news["note"]:
        st.caption(md(news["note"]))
    items = news["items"][:15]
    if not items:
        st.info("Yahoo Finance returned no headlines for this stock.")
        return
    chip = {"Positive": (GREEN, "#E2F1EA"), "Negative": (RED, "#F7E3DF"), "Neutral": ("#4A5561", "#ECEFF2")}
    lis = []
    for it in items:
        fg, bg = chip[it["label"]]
        when = it["time"].tz_convert(ET).strftime("%b %d, %I:%M %p") if it["time"] is not None else "date unknown"
        title = h(it["title"])
        title_html = f'<a href="{h(it["url"])}" target="_blank" rel="noopener">{title}</a>' if it["url"] else f"<b>{title}</b>"
        key = " Key story." if it["key"] else ""
        lis.append(f'<li><span class="sa-chip" style="color:{fg};background:{bg}">{it["label"]}</span>{title_html}'
                   f'<div class="meta">{h(it["source"])}, {h(when)}.{key}</div></li>')
    html_block(f'<ul class="sa sa-news">{"".join(lis)}</ul>')
    st.caption("Sentiment is read from finance keywords in the headline and summary. It catches the obvious tone, "
               "not sarcasm or nuance, so skim the key stories yourself.")


def tab_events(res):
    ev = res["events"]
    imp = res["impact"]
    if ev["earnings_date"]:
        est = " (date estimated by Yahoo, not yet confirmed by the company)" if ev["earnings_estimated"] else ""
        st.markdown(f"**Next earnings report:** {ev['earnings_date']:%A, %b %d, %Y}, in {ev['earnings_td']} trading "
                    f"day(s){md(est)}.")
    else:
        st.markdown("**Next earnings report:** not published yet.")
    if ev["ex_div"]:
        st.markdown(f"**Next ex-dividend date:** {ev['ex_div']:%b %d, %Y}.")
    for n in ev["notes"]:
        st.markdown(f"- {md(n)}")

    if ev["company"]:
        st.markdown("**Company-specific scheduled events**")
        show_table(pd.DataFrame([{
            "Date": e["date"].strftime("%a, %b %d, %Y") + (" (est.)" if e.get("estimated") else ""),
            "Event": e["event"],
            "In": f"{e['trading_days']} trading day(s)",
        } for e in ev["company"]]))
        if ev.get("company_source"):
            st.caption(md(ev["company_source"]))

    st.markdown("**Market-moving events in the next 2 weeks**")
    now = datetime.now(ET)
    cal = A.build_market_calendar(now.date(), 14, (now.hour, now.minute), None, None, load_user_events(), None)
    cal = [e for e in cal if e["impact"] in ("High", "Medium", "Info")]
    if cal:
        rows = []
        for e in cal:
            sens = imp["macro"].get(e["kind"], {}).get("ratio")
            rows.append({"Date": e["date"].strftime("%a, %b %d"), "Time (ET)": fmt_time(e.get("time")),
                         "Event": e["title"], "Impact": e["impact"],
                         "This stock on past such days": f"{sens:.1f}x a normal day" if sens else ""})
        show_table(pd.DataFrame(rows))
        st.caption("The full list, with earnings, political news and your own events, is on the Upcoming events page.")
    else:
        st.caption("No high- or medium-impact scheduled events in the next 2 weeks.")

    st.markdown("### How this stock has actually reacted to events")
    st.caption("Measured from this stock's own daily prices. Past reactions don't guarantee future ones, "
               "but they show how big the swings tend to be.")
    normal = imp.get("normal_move")
    em = imp["earnings"]
    if em["n"]:
        st.markdown(
            f"**Earnings days.** Over the last {em['n']} report(s) the stock moved a median **{em['median_abs']:.1%}** "
            f"on the reaction day (up {em['ups']} times, down {em['n'] - em['ups']}). Biggest drop "
            f"**{em['worst']:+.1%}**, biggest rise {em['best']:+.1%}"
            + (f". That's about {em['ratio']:.0f}x a normal day's move of {normal:.1%}." if em.get("ratio") and normal else ".")
        )
        show_table(pd.DataFrame([{
            "Report date": x["date"].strftime("%b %d, %Y"),
            "Released": x["timing"],
            "Opening gap": "n/a" if x["gap"] is None else f"{x['gap']:+.1%}",
            "Day's move": f"{x['move']:+.1%}",
        } for x in em["reactions"]]))
        if em["n"] < 4:
            st.caption("Small sample: treat these numbers as rough.")
    else:
        st.markdown("**Earnings days.** No past earnings reactions in the available price history yet.")

    mrows = []
    for kind, m in imp["macro"].items():
        if m.get("ratio"):
            mrows.append({"Event type": m["label"], "Days measured": m["n"],
                          "Avg move that day": f"{m['avg_abs']:.2%}",
                          "Normal day": f"{normal:.2%}",
                          "Sensitivity": f"{m['ratio']:.1f}x",
                          "S&P 500 same days": "n/a" if m.get("spy_avg_abs") is None else f"{m['spy_avg_abs']:.2%}"})
    if mrows:
        st.markdown("**Fed, inflation and jobs-report days**")
        show_table(pd.DataFrame(mrows))
        st.caption("Sensitivity above 1.0x means this stock tends to swing more than usual on those days. "
                   "The app uses it to weight upcoming events.")
    else:
        st.markdown("**Fed, inflation and jobs-report days.** Not enough price history to measure yet "
                    "(needs at least 4 past events of a type).")

    facts = []
    if imp.get("beta") is not None:
        b = imp["beta"]
        facts.append(f"Beta to the S&P 500: **{b:.2f}**. When the market moves 1%, this stock has moved about "
                     f"{b:.1f}% on average, so market-wide shocks hit it {'harder than' if b > 1.1 else 'less than' if b < 0.9 else 'about as hard as'} the index.")
    g = imp.get("gaps")
    if g:
        facts.append(f"Overnight gaps: on {g['share_over_3pct']:.0%} of the last {g['days']} trading days the stock "
                     f"opened 3% or more away from the prior close. The worst gap was {g['worst']:+.1%} "
                     f"({g['worst_date']:%b %d, %Y}). Stop-loss orders can't protect against gaps.")
    for f_ in facts:
        st.markdown(f"- {md(f_).replace(chr(92) + '*', '*')}")

    if ev["surprises"]:
        st.markdown("**Earnings track record (last reported quarters)**")
        show_table(pd.DataFrame([{
            "Quarter reported": s_["date"].strftime("%b %d, %Y") if s_["date"] else "n/a",
            "EPS estimate": "n/a" if s_["estimate"] is None else f"{s_['estimate']:.2f}",
            "EPS reported": "n/a" if s_["reported"] is None else f"{s_['reported']:.2f}",
            "Surprise": "n/a" if s_["surprise_pct"] is None else f"{s_['surprise_pct']:+.1f}%",
            "Result": "Beat" if s_["beat"] else "Miss",
        } for s_ in ev["surprises"]]))


def tab_method(res):
    w = res["weights"]
    style = res["style"]
    st.markdown(f"""
**How the overall score is built.** Four pillars are each scored 0 to 100, then blended using your horizon
({style.lower()}): technical {w['technical'] * 100:.0f}%, fundamental {w['fundamental'] * 100:.0f}%,
news {w['news'] * 100:.0f}%, events {w['events'] * 100:.0f}%. A pillar with no data is left out and the rest are reweighted.

**Technical** checks trend (50- and 200-day averages), momentum (RSI, MACD), performance against the S&P 500, whether
volume is heavier on up or down days, and where the price sits in its range. Each signal needs a minimum amount of
history. When some can't be measured yet (a new listing), the app uses honest substitutes where they exist, such as
the average price paid since listing, and pulls the score toward neutral in proportion to what's missing.

**Fundamental** checks valuation, growth, profitability, balance-sheet health and analyst views.

**News** reads the tone of the last three weeks of headlines, weighting fresh and high-impact stories more.

**Events: measured, not assumed.** The app looks back through this stock's own prices and measures how much it
actually moved on its past earnings days and on past Fed-decision, CPI and jobs-report days, compared with a normal day.
Upcoming events count against buying now if they fall within {A.EVENT_WINDOW[style]} trading days for your horizon, and
they count more for stocks that have historically reacted hard. Company-specific events the data feed doesn't carry,
such as IPO lock-up releases, are listed in `analysis.py` with their source.

**Market backdrop.** When the S&P 500 is in a downtrend (below its 200-day average, with the 50-day below the
200-day), most stocks fall with it, so the app needs {A.WEAK_MARKET_BUY_THRESHOLD}+ instead of {A.BUY_THRESHOLD}+ to say buy.

**The verdict.** "Buy zone today" needs: overall score {A.BUY_THRESHOLD}+ ({A.WEAK_MARKET_BUY_THRESHOLD}+ in a falling
market), technical 55+, at least {A.MIN_DAYS_FOR_BUY} trading days of history, no earnings or company event in the next 3
trading days, RSI under 72, the price not stretched far above its 20-day average, and at least 1.2 : 1 reward to risk.
Otherwise you get a named buy level: a pullback to solid support, or a close above the level that confirms the trend.

**Stops and targets.** The stop sits under the nearest solid support, or a set number of daily ranges (ATR) below the
entry when there's none: {A.STOP_ATR['Swing trade (weeks)']:g}x for swing trades, {A.STOP_ATR['Balanced (months)']:g}x
balanced, {A.STOP_ATR['Long-term (years)']:g}x long-term, because longer holds need room for normal noise. The target is
the next resistance that pays at least 1.5x the risk.

**Upcoming events page.** Lists everything scheduled for the next 14 days that can move stocks: Fed and foreign
central-bank decisions, US economic releases, political deadlines, large-company earnings, options expirations and
market holidays. Each entry says why it matters and, for Fed, CPI and jobs days, how much the S&P 500 has actually
moved on such days before. Political and world headlines are shown separately, clearly labelled as news rather than
scheduled events, and you can add events you're tracking yourself.

**Position size (to limit losses).** Shares are chosen so that hitting the stop costs about your chosen % of the
account. The size is halved for each extra risk: a new listing, earnings gaps bigger than the stop distance (when you
plan to hold through the report), or a falling market. It never drops below a quarter, and never exceeds your account.
Stops can't protect against overnight gaps, which is why the app shows this stock's real past gaps.
""")


def render_single(symbol, style, account=None, risk_pct=None):
    with st.spinner(f"Analysing {symbol}..."):
        try:
            res, info = run_analysis(symbol, style)
        except Exception as e:
            st.error(explain_error(e))
            return
    render_header(symbol, info, res["technical"])
    st.caption(market_status(datetime.now(ET)))
    render_context(res)
    pos = A.position_plan(res["verdict"], res["technical"], res["impact"], account, risk_pct, res["regime"])
    c1, c2 = st.columns([1.75, 1])
    with c1:
        render_verdict(res, pos)
    with c2:
        render_ladder(res)
    render_pillars(res)
    render_reasons(res)
    show_chart(price_chart(res, symbol))
    t1, t2, t3, t4, t5 = st.tabs(["Technical", "Fundamental", "News", "Events", "How it scores"])
    with t1:
        tab_technical(res)
    with t2:
        tab_fundamental(res, info)
    with t3:
        tab_news(res)
    with t4:
        tab_events(res)
    with t5:
        tab_method(res)


def render_events_page():
    now = datetime.now(ET)
    today = now.date()
    end = today + timedelta(days=14)
    html_block(f"""<div class="sa sa-evhead"><div class="t">What could move the market in the next 2 weeks</div>
    <div class="d">{h(today.strftime('%a, %b %d'))} to {h(end.strftime('%a, %b %d, %Y'))}. All times US Eastern.</div></div>""")

    c1, c2 = st.columns([2, 1])
    with c1:
        cats = st.multiselect("Show", ["Central banks", "Economy", "Politics & policy", "Earnings", "Market calendar", "Your events"],
                              default=["Central banks", "Economy", "Politics & policy", "Earnings", "Market calendar", "Your events"])
    with c2:
        level = st.radio("Impact level", ["High only", "High and medium", "Everything"], index=1, horizontal=True)
    allowed = {"High only": {"High", "Info"}, "High and medium": {"High", "Medium", "Info"},
               "Everything": {"High", "Medium", "Low", "Info"}}[level]

    with st.spinner("Loading calendars..."):
        live = load_yahoo_calendars(today.isoformat(), end.isoformat())
        earnings = live["earnings"]
        used_fallback = False
        if earnings is None or (isinstance(earnings, pd.DataFrame) and earnings.empty):
            earnings = load_megacap_earnings(today.isoformat(), end.isoformat())
            used_fallback = True
        spy = _safe(lambda: load_history("SPY"), None)
        spy_impact = A.event_impact(spy, None, None, today) if spy is not None and len(spy) > 60 else None
        user_events = load_user_events()
        events = A.build_market_calendar(today, 14, (now.hour, now.minute), live["econ"], earnings, user_events, spy_impact)

    shown = [e for e in events if e["category"] in cats and e["impact"] in allowed]
    high = [e for e in events if e["impact"] == "High"]
    next5 = [e for e in high if e["trading_days"] <= 5]
    closed = [e for e in events if e["kind"] in ("holiday", "early_close")]
    by_day = {}
    for e in events:
        if e["impact"] in ("High", "Medium"):
            by_day[e["date"]] = by_day.get(e["date"], 0) + 1
    busiest = max(by_day.items(), key=lambda kv: kv[1]) if by_day else None
    html_block(f"""<div class="sa sa-sum">
    <div><div class="k">High-impact events, next 5 trading days</div><div class="v">{len(next5)}{h(': ' + ', '.join(sorted({e['date'].strftime('%b %d') for e in next5}))) if next5 else ''}</div></div>
    <div><div class="k">Busiest day</div><div class="v">{h(busiest[0].strftime('%a, %b %d') + f' ({busiest[1]} events)') if busiest else 'None'}</div></div>
    <div><div class="k">Market closed or short days</div><div class="v">{h(', '.join(e['date'].strftime('%b %d') for e in closed)) if closed else 'None in this window'}</div></div>
    </div>""")

    if not shown:
        st.info("No events match these filters. Widen the impact level or add categories.")
    days = {}
    for e in shown:
        days.setdefault(e["date"], []).append(e)
    for d, evs in days.items():
        td = A.trading_days_until(today, d)
        when = "today" if d == today else ("market closed" if not A.is_trading_day(d) else f"in {td} trading day{'s' if td != 1 else ''}")
        rows = []
        for e in evs:
            meas = ""
            if e.get("spy_ratio") and e.get("spy_avg"):
                meas = (f"On past such days the S&P 500 moved {e['spy_avg']:.2%} on average, "
                        f"{e['spy_ratio']:.1f}x a normal day.")
            tlabel = {"before the open": "Before open", "after the close": "After close"}.get(e.get("when"), fmt_time(e.get("time")))
            parts = [f'<div class="tm">{h(tlabel)}</div><div>',
                     f'<div class="ti"><span class="sa-tag sa-imp-{h(e["impact"])}">{h(e["impact"])}</span>'
                     f'<span class="sa-tag sa-cat">{h(e["category"])}</span>{h(e["title"])}</div>',
                     f'<div class="wh">{h(e["why"])}</div>' if e["kind"] != "user" else ""]
            if e.get("extra"):
                parts.append(f'<div class="ex">{h(e["extra"])}</div>')
            if meas:
                parts.append(f'<div class="ex">{h(meas)}</div>')
            parts.append(f'<div class="src">Source: {h(e["source"])}</div></div>')
            rows.append(f'<div class="sa-ev">{"".join(parts)}</div>')
        html_block(f"""<div class="sa sa-day"><div class="sa-dayh"><span class="n">{h(d.strftime('%A, %b %d'))}</span>
        <span class="w">{h(when)}</span></div>{''.join(rows)}</div>""")

    notes = ["Built-in dates (Fed, CPI, jobs, PPI, retail sales, GDP, global central banks, holidays, political deadlines) "
             "were checked against official schedules. Expiration dates follow exchange rules."]
    if live["problems"]:
        notes.append("Yahoo's live calendars: " + "; ".join(live["problems"]) + ". Showing the verified built-in schedule"
                     + (" and earnings for the largest companies." if used_fallback else "."))
    elif used_fallback:
        notes.append("Market-wide earnings calendar was empty, so earnings are checked for the largest companies only.")
    else:
        notes.append("Other economic releases and earnings come from Yahoo Finance's live calendars, which can change.")
    notes.append("Measured S&P 500 reactions use the index fund SPY's own past prices on those event days.")
    st.caption(md(" ".join(notes)))

    # Political and geopolitical news
    st.markdown("### Political and world news to watch")
    st.caption("Recent market headlines that mention politics, policy or world events. These are news reports, "
               "not scheduled events, so check the details before acting on them.")
    with st.spinner("Scanning market news..."):
        items = A.parse_news(load_market_news())
        pol = A.political_headlines(items, pd.Timestamp(now).tz_convert("UTC"), days=7, limit=10)
    if pol:
        lis = []
        for it in pol:
            title = h(it["title"])
            link = f'<a href="{h(it["url"])}" target="_blank" rel="noopener">{title}</a>' if it.get("url") else f"<b>{title}</b>"
            topics = "".join(f'<span class="sa-tag sa-cat">{h(t)}</span>' for t in it["topics"][:4])
            when = it["time"].tz_convert(ET).strftime("%b %d, %I:%M %p")
            lis.append(f'<li>{topics}{link}<div class="meta">{h(it["source"])}, {h(when)}.</div></li>')
        html_block(f'<ul class="sa sa-news">{"".join(lis)}</ul>')
    else:
        st.info("No political or world-event headlines in the market news feed over the last 7 days.")

    # Your own events
    st.markdown("### Add an event you're tracking")
    st.caption(f"For things the feeds don't carry: a court ruling, a vote, a summit, a company's investor day. "
               f"Saved on this computer in {EVENTS_FILE.name}, next to app.py.")
    with st.form("add_event", clear_on_submit=True):
        f1, f2, f3 = st.columns([1, 2, 1])
        with f1:
            ev_date = st.date_input("Date", value=today + timedelta(days=1), min_value=today)
        with f2:
            ev_title = st.text_input("What's happening", placeholder="e.g. Senate vote on the funding bill")
        with f3:
            ev_impact = st.selectbox("How big an impact?", ["High", "Medium", "Low"], index=1)
        f4, f5 = st.columns([1, 3])
        with f4:
            ev_cat = st.selectbox("Category", ["Politics & policy", "Economy", "Central banks", "Earnings", "Your events"], index=0)
        with f5:
            ev_note = st.text_input("Note or source (optional)", placeholder="e.g. Reuters, Dec 3")
        if st.form_submit_button("Add event"):
            if not ev_title.strip():
                st.warning("Give the event a short description first.")
            else:
                user_events.append({"date": ev_date.isoformat(), "title": ev_title.strip(), "impact": ev_impact,
                                    "category": ev_cat, "note": ev_note.strip() or None})
                if save_user_events(user_events):
                    st.rerun()
                else:
                    st.error(f"Couldn't save to {EVENTS_FILE}. Check that the folder is writable.")
    upcoming_user = [(i, e) for i, e in enumerate(user_events) if str(e.get("date", "")) >= today.isoformat()]
    for i, e in upcoming_user:
        cc1, cc2 = st.columns([5, 1])
        with cc1:
            st.markdown(f"{md(e['date'])}: {md(e['title'])} ({md(e.get('impact', 'Medium'))} impact)")
        with cc2:
            if st.button("Remove", key=f"rm_{i}"):
                user_events.pop(i)
                save_user_events(user_events)
                st.rerun()


def render_compare(symbols, style):
    rows, failed = [], []
    bar = st.progress(0.0, text="Starting...")
    for i, sym in enumerate(symbols):
        bar.progress(i / len(symbols), text=f"Analysing {sym}...")
        try:
            res, info = run_analysis(sym, style)
        except Exception as e:
            failed.append(f"{sym}: {explain_error(e)}")
            continue
        v, p = res["verdict"], res["pillars"]
        rows.append({
            "Ticker": sym,
            "Company": info.get("shortName") or POPULAR.get(sym, sym),
            "Price": round(res["technical"]["price"], 2),
            "Overall": round(res["overall"]),
            "Technical": round(p["technical"]),
            "Fundamental": None if p["fundamental"] is None else round(p["fundamental"]),
            "News": round(p["news"]),
            "Events": round(p["events"]),
            "Verdict": v["title"],
            "Buy zone": f"{A.fmt_price(v['entry_low'])} to {A.fmt_price(v['entry_high'])}",
            "Stop": round(v["stop"], 2),
            "Target": round(v["target"], 2),
            "Sell by": v["exit_by"].strftime("%b %d") if v.get("exit_by") else "",
            "History (days)": res["technical"]["history_days"],
        })
    bar.empty()
    for f in failed:
        st.warning(f)
    if not rows:
        return
    df = pd.DataFrame(rows).sort_values("Overall", ascending=False)
    cfg = {k: st.column_config.ProgressColumn(k, min_value=0, max_value=100, format="%d")
           for k in ("Overall", "Technical", "Fundamental", "News", "Events")}
    cfg.update({k: st.column_config.NumberColumn(k, format="$%.2f") for k in ("Price", "Stop", "Target")})
    show_table(df, column_config=cfg)
    st.caption("Sorted by overall score. Switch to “Analyse one stock” for the full breakdown and chart of any of these.")


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="US Stock Analyser", page_icon="📈", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("### US Stock Analyser")
        mode = st.radio("What do you want to do?", ["Analyse one stock", "Compare stocks", "Upcoming events (2 weeks)"])
        style = st.radio("Your time horizon", list(A.STYLES), index=1,
                         help="Changes how much each pillar counts. Short horizons lean on the chart; long ones on the business.")
        if mode == "Upcoming events (2 weeks)":
            st.caption("Fed and central-bank decisions, economic data, political deadlines, big-company earnings and "
                       "market holidays for the next 14 days.")
        elif mode == "Analyse one stock":
            pick = st.selectbox("Pick a stock", list(POPULAR), format_func=label_for)
            typed = st.text_input("Or type any US ticker", placeholder="e.g. SOFI, CELH, ARM")
            if st.button("Analyse stock", type="primary"):
                st.session_state["active"] = (typed.strip().upper() or pick)
        else:
            picks = st.multiselect("Stocks to compare (up to 8)", list(POPULAR), default=["AAPL", "MSFT", "NVDA", "AMZN"],
                                   format_func=label_for, max_selections=8)
            extra = st.text_input("Add other tickers, comma separated", placeholder="e.g. SOFI, CELH")
            if st.button("Compare stocks", type="primary"):
                extras = [x.strip().upper() for x in extra.split(",") if x.strip()]
                st.session_state["compare"] = list(dict.fromkeys(picks + extras))[:8]
        st.divider()
        st.markdown("**Risk per trade**")
        account = st.number_input("Account size ($)", min_value=0.0, value=10000.0, step=1000.0,
                                  help="Used only to size positions. Nothing is stored or sent anywhere.")
        risk_pct = st.slider("Max loss per trade (% of account)", 0.25, 3.0, 1.0, 0.25,
                             help="If the stop is hit, this is roughly what you lose. Many traders use 0.5% to 2%.")
        st.divider()
        st.caption("Data from Yahoo Finance (may be delayed). Refreshes every 10 minutes.")
        if st.button("Refresh data now"):
            st.cache_data.clear()
            st.rerun()

    if mode == "Upcoming events (2 weeks)":
        render_events_page()
    elif mode == "Analyse one stock":
        symbol = st.session_state.get("active")
        if not symbol:
            st.markdown("## Pick a stock to analyse")
            st.markdown("Choose a company in the sidebar, or type any US ticker, then press **Analyse stock**. "
                        "You'll get a score for its chart, business, news and upcoming events, and a clear call: "
                        "buy today, or the price to wait for.")
        else:
            render_single(symbol, style, account, risk_pct)
    else:
        symbols = st.session_state.get("compare")
        if not symbols:
            st.markdown("## Compare stocks side by side")
            st.markdown("Pick up to 8 stocks in the sidebar and press **Compare stocks** to rank them by overall score.")
        else:
            render_compare(symbols, style)

    html_block("""<div class="sa sa-foot">Educational tool, not financial advice. Scores are rule-based heuristics on
    public data that can be delayed, incomplete or wrong. Check figures with your broker and consider a licensed
    adviser before investing.</div>""")


if __name__ == "__main__":
    main()
