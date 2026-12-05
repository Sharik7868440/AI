# US Stock Analyser

Pick a US stock and get, in one screen:

- **A verdict for today**: "Buy zone today", or the exact price to wait for (a pullback level, or a breakout level that would confirm the trend), with a stop-loss, a first target and the reward-to-risk ratio.
- **A position size** that caps your loss: enter your account size and the most you're willing to lose per trade (e.g. 1%), and the app tells you how many shares to buy so that hitting the stop costs about that much.
- **Four scores (0 to 100)**: technical, fundamental, news and events, blended according to your time horizon.
- **Measured event impact**: how this particular stock actually moved on its past earnings days and on past Fed, inflation (CPI) and jobs-report days, its beta to the market, and its real overnight gaps.
- **A chart** with the buy zone, stop and target drawn on it, plus moving averages, volume, RSI and MACD.
- **Compare mode** to rank up to 8 stocks side by side.
- **Upcoming events page**: everything scheduled in the next 2 weeks that can move stocks (see below).

Data comes live from Yahoo Finance through the free `yfinance` package. No API key or account needed.

## Run it

You need Python 3.10 or newer.

```bash
cd stock_analyser
pip install -r requirements.txt
streamlit run app.py
```

On Windows, if `python`/`pip` aren't recognised, use `py -m pip install -r requirements.txt` and `py -m streamlit run app.py`.

## Upcoming events (next 2 weeks)

Choose **Upcoming events (2 weeks)** in the sidebar. You get a day-by-day list from today through 14 days ahead:

| Category | What's included | Where the dates come from |
|---|---|---|
| Central banks | Fed decisions and press conferences; ECB, Bank of England, Bank of Japan decisions | Built in, checked against each central bank's calendar |
| Economy | CPI, jobs report, PPI, retail sales, GDP, PCE, plus other releases with expected and prior figures | Built in from bls.gov, census.gov and bea.gov; extras from Yahoo's live economic calendar |
| Politics & policy | Scheduled deadlines such as government funding (shutdown) dates | Built in with sources (`POLICY_EVENTS` in `analysis.py`) |
| Earnings | Companies worth $50B+ reporting in the window, with before-open or after-close timing | Yahoo's live earnings calendar (falls back to checking the largest companies one by one) |
| Market calendar | Market holidays, early closes, monthly options expiration, quarterly expiration and S&P rebalance days | NYSE holiday list and exchange rules |
| Your events | Anything you add with the form on the page | Saved in `my_events.json` next to `app.py` |

Each event shows its impact level, a plain-language note on why it matters, and, for Fed, CPI and jobs days, how much the S&P 500 has actually moved on such days in the past. Below the calendar, **Political and world news to watch** lists recent market headlines about politics, policy and world events. They're labelled as news, not scheduled events.

A stock's own Events tab shows the same 2-week list, with how much that stock has moved on past Fed, CPI and jobs days.

## How it protects you from losses

| Risk | What the app does |
|---|---|
| Earnings report about to land | No "buy today" within 3 trading days of a report. For swing trades, gives a **sell-by date** (the close before the report). Warns when the stock's typical earnings move is bigger than your stop distance, since a gap can open below a stop. |
| Fed, CPI or jobs-report day | Lowers the events score when one is within 3 trading days, weighted by how hard **this stock** has moved on such days before. |
| Falling market | When the S&P 500 is below its 200-day average, it needs a score of 70+ (not 65+) to say buy, and halves the position size. |
| New listing (IPO) | Uses only the signals the history supports, lists what's missing and when it arrives, pulls the score toward neutral, never says "buy today" before 60 trading days, and halves the position size. |
| IPO lock-up releases | Listed as company events with their source (built in for ANT; add others in `KNOWN_EVENTS` in `analysis.py`). |
| Stop too tight for your horizon | Stops sit under real support, or 1.5x / 2x / 3x the daily range (ATR) for swing / balanced / long-term holds, so normal noise doesn't shake you out. |

Position-size cuts stack (each halves the size) but never go below a quarter, and the position never exceeds your account.

## How the verdict works

"Buy zone today" needs all of these:

- An overall score of 65+ (70+ in a falling market) and a technical score of 55+.
- At least 60 trading days of price history.
- No earnings report or company event (such as a lock-up release) in the next 3 trading days.
- RSI under 72, and the price not stretched far above its 20-day average.
- At least 1.2 : 1 reward to risk.

Otherwise it names the level to wait for. Below 50 overall it says "Avoid for now", with the level that would make it worth revisiting. The "How it scores" tab in the app explains every rule.

## Keep in mind

- Measured event reactions come from past prices. They show how big the swings tend to be, not which way the next one will go.
- Stop-loss orders can't protect against overnight gaps, which is why the app shows each stock's real past gaps.
- Yahoo data can be delayed up to 15 minutes and is occasionally missing fields.
- News tone is read from finance keywords, so it catches the obvious mood, not nuance.
- The built-in event dates in `analysis.py` were checked against federalreserve.gov, bls.gov, census.gov, bea.gov, the ECB and Bank of Japan calendars and nyse.com, including shutdown-delayed releases. Some dates that couldn't be verified are left out on purpose rather than guessed. Political deadlines change often: add new ones to `POLICY_EVENTS`, or use the form on the events page.
- Yahoo's live calendars need yfinance 1.0 or newer. If they don't load, the page says so and shows the verified built-in schedule.
- If data stops loading, update the data library with `pip install -U yfinance`.

## Files

- `app.py` is the Streamlit interface.
- `analysis.py` is the scoring engine, calendars and rules (no network code, so you can test it on its own).
- `.streamlit/config.toml` sets the colour theme.

---

Educational tool, not financial advice. Scores and rules are heuristics on public data that can be delayed, incomplete or wrong. Do your own research and consider a licensed adviser before investing.
