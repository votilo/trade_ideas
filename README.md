# Trade Ideas

A cross-asset idea generator built on a macro-liquidity framework: liquidity first, look 6–18 months ahead, act only when price confirms, concentrate on the strongest ideas, and cut quickly when wrong. It ranks long and short ideas across **equity indices and sectors, US and Hong Kong stocks, bonds, FX, and commodities and Bitcoin**. It doesn't trade. Its output is a research list.

## Run it

```bash
pip install yfinance pandas numpy
python trade_ideas.py                    # live data → trade_ideas_output/trade_ideas_<date>.html
python trade_ideas.py --no-fundamentals  # skip per-stock fundamentals (about 1 min instead of 5–10)
python trade_ideas.py --demo             # synthetic data, no internet needed
python trade_ideas.py --site             # also writes index.html (used by GitHub Pages)
```

Open the HTML report in your browser. Each run also saves a CSV of every instrument, plus `latest_ideas.csv`, which the next run uses for the "what changed" section.

Data sources. All are free; three use optional keys you set as environment variables:

| Source | What it adds | Key |
|---|---|---|
| Yahoo Finance (`yfinance`) | Prices, analyst EPS revisions, fallback fundamentals and headlines | none |
| FRED | Fed, yields, CPI, net liquidity, credit spreads, ECB and Bank of Japan balance sheets, global rates | `FRED_API_KEY` (recommended) |
| Finnhub | Analyst rating trends, earnings dates, company headlines (US stocks) | `FINNHUB_API_KEY` |
| SEC EDGAR | Official revenue and operating margin from filings, trailing 12 months, plus insider open-market purchases from Form 4 filings (US filers) | none; set `SEC_CONTACT_EMAIL` to your email, which SEC asks for |
| CFTC | Speculator positioning for futures, FX, Treasuries, Bitcoin and index futures; flags crowded trades | none |

```bash
export FRED_API_KEY=...
export FINNHUB_API_KEY=...
export SEC_CONTACT_EMAIL=you@example.com
```

If any source fails, the script skips it and carries on. Hong Kong stocks use Yahoo data only.

## How it thinks

**Conviction comes from the thesis. Price only sets the timing.**

1. **Liquidity regime.** Six inputs: Fed direction, yield curve, real Fed funds rate, US net liquidity, high-yield credit spreads, and global liquidity (ECB + Bank of Japan balance sheets). The score is the average vote, from −1 to +1. ON at +0.4 or higher (for example 5 of 6 inputs easy), OFF at −0.4 or lower, otherwise NEUTRAL. The regime sets how many best ideas to hold (6, 4 or 3).
2. **Evidence.** Every instrument collects forward-looking facts, and each one votes long or short. You see the actual numbers.
   - Stocks: change in analyst EPS forecasts over 90 days, analyst rating trend (Finnhub), revenue growth and operating margin trend from SEC filings (Yahoo as fallback), forward vs trailing EPS, relative strength vs the index over 3 months (S&P 500, or the Hang Seng for Hong Kong stocks: +1 if ahead by more than 5 points, −1 if behind by more than 5), plus the regime.
   - Insider buying (US stocks, SEC Form 4): counts as +1 only for meaningful open-market purchases (code P) in the last 90 days: 2 or more insiders, the CEO or CFO buying $100k+, any purchase of $500k+, or an insider adding 10%+ to their holding. Sales, option exercises and stock awards are ignored, because insiders sell for many reasons unrelated to the outlook. Parsed filings are cached in `form4_cache.json`, so only the first run is slow.
   - Futures, FX, Treasuries, Bitcoin, S&P and Nasdaq: CFTC positioning. Speculators' net position in the top 15% of 3 years counts against more of the same (crowded); the bottom 15% counts in favour (room to cover).
   - Bonds: Fed, inflation and credit direction. FX: interest-rate gaps plus risk-on/safe-haven behaviour. Gold: real yields and the dollar.
3. **Conviction** = (supporting − ½ × opposing) ÷ max(total weight, 4). It uses no price data. The six liquidity inputs share one combined weight of 3, because they describe one backdrop; every other fact weighs 1. Full marks need 4 agreeing independent facts (5 for single stocks, which have more possible facts). An idea qualifies at 40+ with at least 2 independent supporting facts. In practice:
   - When liquidity is mixed, only ideas with their own evidence (stocks, bonds, FX) qualify; index bets need a clear regime.
   - When conviction ties, the idea with more room relative to its risk ranks first.
4. **Timing state** shows whether the trade is starting now or has already happened:

| State | Meaning | What to do |
|---|---|---|
| FRESH | Price confirmed within 15 trading days: a close at least 0.25 ATR beyond the 50-day average in the thesis direction, with the 200-day on the same side | The move is young |
| CONFIRMED | Confirmed 16–60 trading days ago | Still valid |
| MATURE | Confirmed more than 60 trading days ago | Much of the move has happened |
| STRETCHED | More than 3 ATR past the 50-day average | Wait for a pullback |
| EARLY | Thesis in place, price not yet | Act only on the trigger level shown |
| CONTRADICTED | Price is against the thesis | The market disagrees |

   - **The 50-day cross has a buffer:** a close just a hair over the average doesn't count, and once confirmed, only a close 0.25 ATR back on the other side undoes it. Chop around the line doesn't flip the state or restart the clock. Change it with `CROSS_BUFFER`.

5. **Best ideas** are FRESH or CONFIRMED only, ranked by conviction, with at most 3 stocks and 2 per other asset class. **Next up** shows the strongest EARLY ideas, each with a trigger level.
6. **Each idea card** shows a 1-year chart, every fact for and against, the entry, a stop (beyond the 50-day average + 1 ATR), a size that risks 1% of capital, the room left to the 52-week extreme in multiples of risk, and what would prove it wrong.
7. **What changed** compares with the previous run: NEW, TRIGGERED (EARLY → confirmed), UPGRADED, DOWNGRADED, and a "get out" list for active ideas whose thesis flipped, whose price stopped confirming, or whose stop was hit.
8. **Unexplained moves** lists big trends with no thesis in the model. These aren't ideas. They're prompts to go and find out why.

9. **Already priced in.** The 2-year yield minus the Fed funds rate shows what the market already expects the Fed to do. For bond ideas it counts as evidence: if more than 0.75pp of cuts are already priced in, that votes against buying bonds, because most of the rally has happened.
10. **Upcoming events.** The next Fed decisions and CPI releases (official dates from federalreserve.gov and bls.gov) appear at the top. Any idea gets an "event risk" flag when one is within 10 days. **Update the `EVENTS` list in the script once a year.**
11. **Separate bets.** Best ideas whose daily returns moved together over the last 6 months (correlation 0.6 or higher, direction-adjusted) are grouped. For example, short Nasdaq plus long Bitcoin can be one liquidity bet. Size each group as one position.
12. **Scorecard.** Each idea is logged in `idea_log.csv` when it first qualifies (and again only after 30 days), then scored after 1 week, 1 month and 3 months: hit rate, average return in the idea's direction, and how often the stop was hit, by timing state and conviction band. This shows whether high conviction and FRESH timing actually work. It needs a few months of daily runs before the numbers mean much.

**Without FRED** (for example on a network that blocks it), the regime has only 3 inputs and some evidence is missing, so conviction scores come out lower. That's deliberate. A free FRED API key restores the full evidence.

## Themes: spotting a sector trend early

Section 4 of the report tracks 23 themes. Each one is a basket of stocks that share one driver, such as memory chips, AI power, gold miners, defence or crypto stocks. Every run builds an equal-weight index for each basket and checks four gates:

| Gate | Test |
|---|---|
| 1 · Driver | Analysts are raising next-year EPS across the basket: median revision +3% or more over 90 days, with 60%+ of members revised up (Yahoo EPS trend) |
| 2 · Price | The basket is above a rising 50-day average and has beaten the S&P 500 over 3 months. Its relative-strength line is above its own 50-day, and 60%+ of members are above their 50-day (breadth) |
| 3 · Behaviour | On the S&P 500's down days over the last 3 months, the basket falls less on average. Bad news doesn't break it |
| 4 · Exit flags | Stretched (more than 3× the members' typical daily range above the 50-day, or 40%+ above the 200-day). Breadth fading near the high. The leader closes below its 50-day. Relative strength drops 3%+ in 20 days. Analysts cutting estimates while price holds up |

Stages:
- **EMERGING**: passed gate 2 within the last 30 trading days. This is the one to watch.
- **STRONG**: gate 2 has held for over 30 trading days, with few flags.
- **STRETCHED**: the trend is intact but far above its 50-day. Wait for a pullback before adding.
- **LATE**: the trend is intact but has 2 or more exit flags.
- **WATCH**: building, but not yet confirmed.
- **NEUTRAL**: no clear trend.
- **WEAK**: below the 200-day, or badly lagging the S&P 500.

Each theme names its **leader** (the best 3-month performer among its most-traded members) and its most-traded stock. The glance box at the top lists themes that just entered gate 2 and any that turned late-stage. "Since last run" shows themes that entered or dropped out of gate 2. Results are saved to `themes.csv`, and `latest_themes.csv` is used for the next run's comparison.

Gate 2 is the core test. Gate 1 needs Yahoo EPS data (skipped with `--no-fundamentals`, shown as –). The full run adds about 2–4 minutes for the theme stocks' EPS revisions.

## Crypto section

Section 5 of the report covers crypto. Data comes from Hyperliquid's public API: daily prices, funding and open interest for every perp. No key is needed, and it works from GitHub's US servers, which Binance and Bybit block. If Hyperliquid fails, the section uses Yahoo prices without funding or open interest. BTC dominance comes from CoinGecko when it's reachable.

- **Regime** (BTC):
  - **UPTREND**: above a rising daily MA120.
  - **DOWNTREND**: below a falling MA120.
  - **RANGE**: 20-day range under 12% and MA20 within 2% of MA50. The averages are converging, so wait for the break.
  - **MIXED**: anything else.

  It also shows BTC versus its MA200 and weekly MA30, ETH/BTC over 30 days, BTC dominance, the share of liquid alts above their 50-day and MA120, and open-interest-weighted funding. Each regime comes with a one-line playbook. An FOMC or CPI release within 3 days adds a no-heavy-leverage warning.
- **Sectors**: Layer 1s, memes, AI, DeFi, privacy, exchange and perp DEX, storage, Layer 2s, payments, plus majors as the benchmark. Each is an equal-weight basket, compared with BTC over 7 and 30 days.
  - **LEADING**: beating BTC over 30 days, with 60%+ of members above their 50-day.
  - **IMPROVING**: beating BTC this week.
  - **LAGGING** and **WEAK** for the rest.

  Each sector names its leader.
- **Leader board**: every perp with $20m+ open interest, ranked on strength versus BTC over 30 days (plus 7 and 90 days), breakouts and the MA120. Tags:
  - **BREAKOUT**: new 30-day high on 1.5× volume.
  - **CROWDED LONGS**: funding over 40% a year.
  - **SQUEEZE FUEL**: negative funding while price is up 10%+ in a week.
  - **THIN**: under $10m open interest.

  The open-interest read compares price and open interest day on day: new longs, short covering, new shorts or long liquidation. **Max leverage** keeps an isolated-margin liquidation beyond 3 ATR, capped at 5x for BTC/ETH and 3x for alts.
- **Warnings**: crowded longs, leaders being liquidated, and thin coins moving 25%+ in a week (don't short these).

Open-interest changes need history. Each run saves a snapshot to `crypto_oi.csv` (last 120 days), so 1-day changes appear from the second daily run and 7-day changes after a week. Per-coin and per-sector results are saved to `crypto_coins.csv` and `crypto_sectors.csv`. Use `--no-crypto` to skip the section.

## Reading the report

- **Today at a glance** (top) shows the regime, best ideas, next up (with trigger levels), themes that just entered gate 2, the crypto regime and leaders, anything to get out of, event risk and the scorecard headline. Tap an idea to jump to its card.
- **A market strip** under the regime shows S&P 500, Hang Seng, US 10-year, 2s10s, dollar index, gold, WTI and Bitcoin with today's change.
- **Markets (section 1)** is a card board: global indices, US index futures, Treasury yields, curve and credit spreads, FX, commodity futures and crypto. Each card shows the last close, the day's change, a 3-month line, and the 1-month and year-to-date change. Yields and spreads move in basis points. Each group folds. The same numbers are saved to `markets.csv`.
- **The menu bar** stays at the top while you scroll.
- **Best-idea cards** show the chart, evidence, timing and plan. Next-up cards keep the evidence folded.
- **All ideas, unexplained moves, alerts and method** are folded: tap to open. On a phone, tables turn into stacked rows.

## Ways to run it

### 1. Your Mac (manual)
See "Run it" above. Good for testing and changing the code.

### 2. GitHub Actions: automatic every weekday, report on your phone (recommended)
The engine runs on GitHub's free cloud computers at 06:30 Macau/HK time, Tuesday–Saturday (after each US close), saves the results, and publishes the report as a web page. GitHub's servers are in the US, so FRED is usually reachable from there, unlike your network.

One-time setup (about 10 minutes, all in the browser):
1. **Create a repository** on github.com (New → name it e.g. `trade-ideas`).
   - **Public**: the report gets a free web link (GitHub Pages), but anyone can see it.
   - **Private**: free Pages for private repos needs GitHub Pro. Without it, you open `docs/latest_report.html` from the repo yourself.
2. **Upload the files**: Add file → Upload files → drag in `trade_ideas.py`, `README.md` and `.gitignore`. On a Mac, press Cmd+Shift+. to show hidden files. Then commit.
3. **Add the workflow**: Actions tab → "set up a workflow yourself" → name the file `trade_ideas.yml` → paste in the contents of `.github/workflows/trade_ideas.yml` → commit.
4. **Keys.** Settings → Secrets and variables → Actions → New repository secret. Add `FRED_API_KEY`, `FINNHUB_API_KEY` and `SEC_CONTACT_EMAIL` (your email).
5. **First run**: Actions → Trade Ideas → Run workflow. It takes about 5–10 minutes; afterwards a `docs/` folder appears.
6. **Publish (public repo)**: Settings → Pages → Source "Deploy from a branch" → branch `main`, folder `/docs` → Save. After a minute your report is at `https://YOUR_USERNAME.github.io/trade-ideas/`. Bookmark it on your phone.

Notes:
- Each run saves `latest_ideas.csv`, so the "what changed" section keeps working from day to day. Only the last 20 dated reports are kept.
- If a run fails with "Only N instruments downloaded", Yahoo blocked the cloud server that day. Press Run workflow again later.
- If saving fails with a permission error: Settings → Actions → General → Workflow permissions → "Read and write permissions".
- GitHub sometimes starts scheduled runs 10–30 minutes late. That's normal.

### 3. Google Colab: in a browser, no install
Open colab.research.google.com → File → Upload notebook → `trade_ideas_colab.ipynb`, then run the cells top to bottom. Good for an occasional run from any computer.

## Pre-market and after hours

- **After hours on the morning report:** each idea card shows its latest after-hours trade (the run is at 5:30pm New York, after most earnings releases), with a flag if it's through the trigger, beyond the stop, or gapping more than 1 ATR.
- **Pre-market check:** a quick second run about 50 minutes before the US open (8:40am New York, so after 8:30am data releases like CPI and payrolls). It writes `premarket.html` (linked as "Pre-market" in the report menu): index futures, the morning's ideas against pre-market prices, and a fresh Markets board. Run it by hand with `python3 trade_ideas.py --premarket --force`, or on GitHub by typing `premarket` in the Run workflow box.
- **Not covered:** the overnight session (8pm–4am New York, e.g. Futu's overnight trading) isn't in free data. Index futures trade nearly 24 hours, so the futures cards show overnight sentiment.
- **Volume filter:** an extended-hours move on less than 5% of the stock's normal daily volume is greyed out as "thin trading, likely noise", with no flag. On earnings days the flag shows anyway, because those gaps happen on real volume. Change the threshold with `EXT_MIN_VOL`.
- A trigger crossed pre-market is not a signal on its own: the rule still needs a daily close.

## Stock universe

By default the stock screen covers every liquid NYSE and Nasdaq listing, including ADRs of foreign companies, not just the large caps in the built-in list. Each run works through a funnel:

1. **Listings:** every NYSE/Nasdaq ticker the SEC knows (~5,000; warrants, units and preferreds removed).
2. **Liquid:** price ≥ $5 and ≥ $20m traded a day on average over 50 days.
3. **Trending:** price is FRESH, CONFIRMED or EARLY in either direction.
4. **SEC filings:** revenue and margin trends read for the survivors.
5. **Shortlist (200):** the names with the best early evidence get the slow checks: EPS revisions, Form 4 insider buying and analyst trends.

Scanned stocks only appear when they have a thesis, and they're tagged **scan** in the report. Best ideas allow up to 3 stocks (2 for other asset classes). The funnel numbers are printed at the top of "All ideas".

- **Run time:** the broad scan takes about 20–40 minutes on GitHub (it runs at night, so that doesn't matter). For a quick local run use `python3 trade_ideas.py --universe core` (built-in list only, ~5 minutes).
- **Tuning:** change `SCAN` near the top of the file (exchanges, minimum price, minimum dollar volume, shortlist size) and `CLASS_CAP` for the best-idea slots per asset class.
- **Hong Kong:** only the built-in Hong Kong names are covered; there's no free full HKEX list with fundamentals.

## Options plan

Each Best idea and Next up card has an **Options plan**. The structure depends on how expensive options are: implied volatility (the at-the-money option about 90 days out) compared with realised volatility (the average of 20- and 60-day):

| Implied vs realised | Structure | Why |
| --- | --- | --- |
| Under 0.9× (cheap) | Long call or put, about 0.60 delta, ~90 days | Own the convexity; in-the-money keeps time decay low |
| 0.9–1.25× (fair) | Debit spread: buy ~0.60 delta, sell at the target | The sold option pays for part of the bought one |
| Over 1.25× (rich) | Credit spread, ~45 days, short strike at your stop | Sell expensive premium; you keep it if the thesis level holds |

- **What the card shows:** the legs (strike, expiry, mid price, implied vol, open interest), max loss and gain, the breakeven with the market-implied chance of finishing past it, and how many contracts keep the max loss within 1% of `ACCOUNT_SIZE` (default $100,000). To change it on GitHub, set a repository variable called `ACCOUNT_SIZE` (Settings → Secrets and variables → Actions → Variables).
- **Exit rule:** close if the idea's stop is hit, which is the same level as the underlying idea. Credit spreads: take profit at 50% of max gain. Review with 21 days left.
- **Futures, FX and indices** use a liquid US ETF instead: GLD for gold, SLV, USO, BNO, UNG, CPER, IBIT for Bitcoin, UUP, FXE, FXB, FXA, FXY/FXF/FXC (these move opposite to USD/JPY, USD/CHF and USD/CAD, so the card flips calls and puts), EWH for the Hang Seng. Hong Kong single stocks get no plan: there's no free option data.
- **Warnings** appear for thin strikes (low open interest or a wide bid-ask spread: use a limit order at mid), earnings before expiry (implied vol usually drops right after), and FOMC or CPI before expiry.
- **Prices are from the run time,** after the US close. Re-price before trading. For Next up ideas, the plan is what to use if the trigger fires.
- `options_plan.csv` has the same data. Skip the whole step with `--no-options`.

## Check a past trade

Shows what the engine would have said on the day you entered, using only information available then, and what happened afterwards.

```bash
python3 trade_ideas.py --check HPE --date 2026-10-01 --side long
```

From your phone on GitHub: Actions → Trade Ideas → Run workflow → type `HPE 2026-10-01 long` in the box → Run. The result is at `docs/check_latest.html` (or `https://YOUR_USERNAME.github.io/trade-ideas/check_latest.html` with Pages).

The report shows:
- **Then:** the thesis, conviction, timing state and the stop it would have set. It uses only SEC filings already published, insider filings and analyst ratings up to that day, and the regime from data up to that day. Yahoo EPS revisions are left out because no history exists for them.
- **Since:** your return, the best and worst points, and whether the stop was hit.
- **Now:** today's thesis and timing, with a hold or exit read.

Any ticker works, even ones not in the daily list. One trade is a sanity check, not proof; the scorecard is the real test.

## TradingView
Every run writes two files:
- `tradingview_watchlist.txt`: in TradingView, open the watchlist menu → **Import list**. It creates sections for Best ideas, Next up and Other active ideas.
- `tradingview_alerts.csv` (also shown as section 9 of the report): the price levels to set as alerts.
  - **TRIGGER**: an EARLY idea becomes active.
  - **PULLBACK**: better entry for a STRETCHED idea.
  - **STOP**: the idea is wrong.

  TradingView can't import alerts in bulk, so set these by hand on the important ones.

Symbols are converted from Yahoo format (for example `0700.HK` → `HKEX:700`, `GC=F` → `COMEX:GC1!`). Check them the first time; if one doesn't resolve, search it in TradingView and fix `TV_MAP` at the top of the TradingView section of the script.

## Customise

- **Universe**: edit the `UNIVERSE` list at the top of the file. Each row is (ticker, name, asset class, macro driver, benchmark). You could add more Hong Kong names, A-share ETFs, or anything Yahoo carries.
- **Themes**: edit the `THEMES` list (search for it in the file). One line per theme: (key, name, ETF or None, members, driver note). Use Yahoo tickers; Korean (`.KS`) and Hong Kong (`.HK`) stocks work. A theme needs at least 2 members with 210+ days of prices.
- **Crypto sectors**: edit `CRYPTO_SECTORS` (Hyperliquid perp names; 1,000-unit coins start with k, e.g. `kPEPE`). Names Hyperliquid doesn't list are skipped. `CRYPTO_MIN_OI`, `CRYPTO_THIN_OI` and `CRYPTO_LEV_CAP` set the liquidity floors and leverage caps.
- **Markets board**: edit the `MONITOR` list near the top of the file. One line per card: (group, label, source, id, unit). Source is `"y"` for a Yahoo ticker, `"f"` for a FRED series, or `"calc"` for a spread or ratio of two of them. Delete a line to remove a card, copy one to add a card. `MONITOR_STRIP` picks the cards in the strip at the top.
- **Risk**: `RISK_PER_IDEA` (default 1%) and `TOP_N` (number of best ideas per regime).
- **Thresholds**: in `macro_regime()`, `macro_view()` and `fundamental_score()`.

## Troubleshooting (Mac)

- **`python: command not found`**: use `python3`.
- **One-time certificate setup** for Python from python.org: run `/Applications/Python\ 3.14/Install\ Certificates.command` (match your version number). Without it, secure (HTTPS) downloads can fail.
- **`Too many open files` / `unable to open database file` / `Could not resolve host`**: all three come from hitting macOS's open-file limit. The script now raises the limit itself and downloads in small batches. If it still happens, run `ulimit -n 4096` in the same Terminal window first.
- **FRED timeouts**: the script switches to Yahoo-based estimates after 3 failures. A free FRED API key (`export FRED_API_KEY=...`) often gets through.
- **Fewer than half the instruments downloaded**: the script stops on purpose rather than write a misleading report. Check your connection and run it again.

## Limits

- Yahoo data is unofficial and sometimes has gaps. Check prices before acting.
- The FX rate-gap signal uses OECD monthly 3-month rates, which can arrive 1–2 months late. If they're older than 5 months, the script reports them as stale and leaves them out.
- The rules are a framework, not a proven system. They haven't been backtested as a stock-selection system. The earlier macro backtest only supports the liquidity and trend parts.
- This is a research tool, not investment advice.
