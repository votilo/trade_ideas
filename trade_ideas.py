#!/usr/bin/env python3
"""
Trade Ideas -- a cross-asset idea generator built on a macro-liquidity framework.

It does not trade. It ranks long/short ideas across stocks, bonds, FX and commodities by asking
the same five questions of every instrument:

  1. Liquidity    -> a macro regime score (Fed, curve, real rate, net liquidity, credit spreads,
                     global central banks) and an asset-specific macro view
  2. Look ahead   -> forward-looking inputs: policy direction, inflation direction, rate differentials,
                     earnings revisions, margin trends, insider buying, positioning
  3. Confirm      -> price trend must agree with the thesis before an idea is active
  4. Concentrate  -> conviction = how many independent signals agree; only the top few become "best ideas"
  5. Get out      -> an exit list versus the previous run, plus a stop level and a risk-based size per idea

Data: free sources, no API keys -- Yahoo Finance (via the yfinance package) and FRED's public CSV links.
Run:
    pip install yfinance pandas numpy
    python trade_ideas.py                 # live data, writes report to ./trade_ideas_output/
    python trade_ideas.py --demo          # synthetic data, to see how it works offline
    python trade_ideas.py --no-fundamentals   # skip per-stock fundamentals (much faster)

Not investment advice. Ideas are screens for further research, not signals to trade blindly.
"""
from __future__ import annotations

import argparse, datetime as dt, html, io, json, math, os, sys, time, urllib.request
import numpy as np
import pandas as pd

# ============================================================================ universe
# (ticker, name, asset class, macro driver, benchmark for relative strength)
# drivers: equity_cyc | equity_def | stock | duration | short_rates | inflation | credit |
#          fx_xxxusd:<CCY> | fx_usdxxx:<CCY> | usd_index | gold | industrial | liquidity | none
UNIVERSE = [
    # --- equity indices & countries
    ("SPY", "S&P 500", "Equities", "equity_cyc", "SPY"),
    ("QQQ", "Nasdaq 100", "Equities", "equity_cyc", "SPY"),
    ("IWM", "US small caps", "Equities", "equity_cyc", "SPY"),
    ("EWJ", "Japan", "Equities", "equity_cyc", "ACWI"),
    ("EWG", "Germany", "Equities", "equity_cyc", "ACWI"),
    ("EWU", "UK", "Equities", "equity_cyc", "ACWI"),
    ("FXI", "China large caps", "Equities", "equity_cyc", "ACWI"),
    ("EWH", "Hong Kong", "Equities", "equity_cyc", "ACWI"),
    ("EWT", "Taiwan", "Equities", "equity_cyc", "ACWI"),
    ("EWY", "Korea", "Equities", "equity_cyc", "ACWI"),
    ("INDA", "India", "Equities", "equity_cyc", "ACWI"),
    ("EWZ", "Brazil", "Equities", "equity_cyc", "ACWI"),
    # --- US sectors
    ("XLK", "Tech sector", "Equities", "equity_cyc", "SPY"),
    ("SMH", "Semiconductors", "Equities", "equity_cyc", "SPY"),
    ("XLF", "Financials", "Equities", "equity_cyc", "SPY"),
    ("XLI", "Industrials", "Equities", "equity_cyc", "SPY"),
    ("XLY", "Consumer discretionary", "Equities", "equity_cyc", "SPY"),
    ("XLE", "Energy", "Equities", "equity_cyc", "SPY"),
    ("XLB", "Materials", "Equities", "equity_cyc", "SPY"),
    ("XLC", "Communication", "Equities", "equity_cyc", "SPY"),
    ("XLV", "Health care", "Equities", "equity_def", "SPY"),
    ("XLP", "Consumer staples", "Equities", "equity_def", "SPY"),
    ("XLU", "Utilities", "Equities", "equity_def", "SPY"),
    ("XLRE", "Real estate", "Equities", "equity_def", "SPY"),
    # --- single stocks: US mega/large caps
    *[(t, t, "Stocks", "stock", "SPY") for t in [
        "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AVGO", "AMD", "TSM", "ASML", "ORCL",
        "CRM", "ADBE", "NFLX", "LLY", "UNH", "JNJ", "ABBV", "NVO", "JPM", "GS", "MS", "BAC", "V", "MA",
        "COST", "WMT", "HD", "MCD", "NKE", "XOM", "CVX", "CAT", "DE", "GE", "BA", "LIN", "UBER", "PLTR",
        "COIN", "MU", "INTC", "QCOM", "BRK-B"]],
    # --- single stocks: Hong Kong
    *[(t, n, "Stocks", "stock", "^HSI") for t, n in [
        ("0700.HK", "Tencent"), ("9988.HK", "Alibaba"), ("3690.HK", "Meituan"), ("1810.HK", "Xiaomi"),
        ("1211.HK", "BYD"), ("0005.HK", "HSBC"), ("1299.HK", "AIA"), ("0388.HK", "HKEX"),
        ("0939.HK", "CCB"), ("0941.HK", "China Mobile"), ("2318.HK", "Ping An"), ("9618.HK", "JD.com"),
        ("1024.HK", "Kuaishou"), ("0883.HK", "CNOOC"), ("0016.HK", "SHK Properties")]],
    # --- bonds (ETFs: long = long the bond = short yields)
    ("SHY", "US 1-3y Treasuries", "Bonds", "short_rates", None),
    ("IEF", "US 7-10y Treasuries", "Bonds", "duration", None),
    ("TLT", "US 20y+ Treasuries", "Bonds", "duration", None),
    ("TIP", "US TIPS (inflation-linked)", "Bonds", "inflation", None),
    ("LQD", "US investment-grade credit", "Bonds", "credit", None),
    ("HYG", "US high-yield credit", "Bonds", "credit", None),
    ("EMB", "EM USD sovereign debt", "Bonds", "credit", None),
    # --- FX
    ("DX-Y.NYB", "US Dollar Index", "FX", "usd_index", None),
    ("EURUSD=X", "EUR/USD", "FX", "fx_xxxusd:EUR", None),
    ("GBPUSD=X", "GBP/USD", "FX", "fx_xxxusd:GBP", None),
    ("AUDUSD=X", "AUD/USD", "FX", "fx_xxxusd:AUD", None),
    ("NZDUSD=X", "NZD/USD", "FX", "fx_xxxusd:NZD", None),
    ("USDJPY=X", "USD/JPY", "FX", "fx_usdxxx:JPY", None),
    ("USDCAD=X", "USD/CAD", "FX", "fx_usdxxx:CAD", None),
    ("USDCHF=X", "USD/CHF", "FX", "fx_usdxxx:CHF", None),
    ("USDCNH=X", "USD/CNH", "FX", "none", None),
    # --- commodities (futures, front month)
    ("GC=F", "Gold", "Commodities", "gold", None),
    ("SI=F", "Silver", "Commodities", "gold", None),
    ("HG=F", "Copper", "Commodities", "industrial", None),
    ("CL=F", "WTI crude oil", "Commodities", "industrial", None),
    ("BZ=F", "Brent crude oil", "Commodities", "industrial", None),
    ("NG=F", "Natural gas", "Commodities", "none", None),
    ("ZC=F", "Corn", "Commodities", "none", None),
    ("ZW=F", "Wheat", "Commodities", "none", None),
    ("ZS=F", "Soybeans", "Commodities", "none", None),
    ("BTC-USD", "Bitcoin (liquidity asset)", "Commodities", "liquidity", None),
]
BENCHMARKS = ["SPY", "ACWI", "^HSI"]  # + PROXY_TICKERS, downloaded too

# FRED series (public CSV, no key). 3m interbank rates are OECD monthly series used for FX differentials.
FRED = {
    "fed_funds": "DFF", "ust2y": "DGS2", "ust10y": "DGS10", "real10y": "DFII10", "cpi": "CPIAUCSL",
    "fed_assets": "WALCL", "tga": "WTREGEN", "rrp": "RRPONTSYD", "hy_spread": "BAMLH0A0HYM2",
    "r3m_USD": "IR3TIB01USM156N", "r3m_EUR": "IR3TIB01EZM156N", "r3m_GBP": "IR3TIB01GBM156N",
    "r3m_JPY": "IR3TIB01JPM156N", "r3m_AUD": "IR3TIB01AUM156N", "r3m_CAD": "IR3TIB01CAM156N",
    "r3m_CHF": "IR3TIB01CHM156N", "r3m_NZD": "IR3TIB01NZM156N",
    "ecb_assets": "ECBASSETSW", "boj_assets": "JPNASSETS",   # global liquidity: ECB and Bank of Japan balance sheets
    # used by the Markets monitor only
    "ust3m": "DGS3MO", "ust5y": "DGS5", "ust30y": "DGS30", "be10y": "T10YIE", "ig_spread": "BAMLC0A0CM",
    # liquidity regime v2
    "nfci": "NFCI", "sofr": "SOFR", "iorb": "IORB", "ioer": "IOER", "m2": "M2SL",
}

# ============================================================================ MARKETS MONITOR - edit freely
# One row per line: (group, label, source, id, unit[, fallback Yahoo ticker])
#   source "y"    = Yahoo ticker            e.g. "^GSPC", "GC=F", "BTC-USD"
#          "f"    = a key of the FRED dict  e.g. "ust2y"
#          "calc" = (op, a, b[, scale]) with op "-" or "/" and a/b any Yahoo ticker or FRED key
#   unit   "px"  = price, changes in %      "yld" = rate in %, changes in basis points
#          "pts" = level, changes in points (VIX)
# Delete a line to remove a row; copy a line to add one. Groups appear in the order first used.
MONITOR = [
    ("Global indices", "Dow Jones", "y", "^DJI", "px"),
    ("Global indices", "Nasdaq", "y", "^IXIC", "px"),
    ("Global indices", "S&P 500", "y", "^GSPC", "px"),
    ("Global indices", "Russell 2000", "y", "^RUT", "px"),
    ("Global indices", "Hang Seng", "y", "^HSI", "px"),
    ("Global indices", "HS Tech (3033 ETF)", "y", "3033.HK", "px"),
    ("Global indices", "Shanghai Composite", "y", "000001.SS", "px"),
    ("Global indices", "Nikkei 225", "y", "^N225", "px"),
    ("Global indices", "KOSPI", "y", "^KS11", "px"),
    ("Global indices", "ASX 200", "y", "^AXJO", "px"),
    ("Global indices", "Singapore STI", "y", "^STI", "px"),
    ("Global indices", "DAX", "y", "^GDAXI", "px"),
    ("Global indices", "FTSE 100", "y", "^FTSE", "px"),
    ("Global indices", "CAC 40", "y", "^FCHI", "px"),
    ("Global indices", "VIX", "y", "^VIX", "pts"),
    ("Index futures", "Dow futures", "y", "YM=F", "px"),
    ("Index futures", "Nasdaq 100 futures", "y", "NQ=F", "px"),
    ("Index futures", "S&P 500 futures", "y", "ES=F", "px"),
    ("Rates", "Fed funds", "f", "fed_funds", "yld"),
    ("Rates", "US 3-month", "f", "ust3m", "yld", "^IRX"),
    ("Rates", "US 2-year", "f", "ust2y", "yld"),
    ("Rates", "US 5-year", "f", "ust5y", "yld", "^FVX"),
    ("Rates", "US 10-year", "f", "ust10y", "yld", "^TNX"),
    ("Rates", "US 30-year", "f", "ust30y", "yld", "^TYX"),
    ("Rates", "10y real yield", "f", "real10y", "yld"),
    ("Rates", "10y breakeven", "f", "be10y", "yld"),
    ("Spreads", "2s10s curve", "calc", ("-", "ust10y", "ust2y"), "yld"),
    ("Spreads", "3m10s curve", "calc", ("-", "ust10y", "ust3m"), "yld"),
    ("Spreads", "High-yield spread", "f", "hy_spread", "yld"),
    ("Spreads", "Inv-grade spread", "f", "ig_spread", "yld"),
    ("FX", "Dollar index", "y", "DX-Y.NYB", "px"),
    ("FX", "USD/HKD", "y", "HKD=X", "px"),
    ("FX", "HKD/CNY", "calc", ("/", "CNY=X", "HKD=X"), "px"),
    ("FX", "EUR/USD", "y", "EURUSD=X", "px"),
    ("FX", "USD/JPY", "y", "USDJPY=X", "px"),
    ("FX", "GBP/USD", "y", "GBPUSD=X", "px"),
    ("FX", "USD/CNY", "y", "CNY=X", "px"),
    ("FX", "AUD/USD", "y", "AUDUSD=X", "px"),
    ("Commodity futures", "Gold", "y", "GC=F", "px"),
    ("Commodity futures", "Silver", "y", "SI=F", "px"),
    ("Commodity futures", "Copper", "y", "HG=F", "px"),
    ("Commodity futures", "WTI crude", "y", "CL=F", "px"),
    ("Commodity futures", "Brent crude", "y", "BZ=F", "px"),
    ("Commodity futures", "Natural gas", "y", "NG=F", "px"),
    ("Commodity futures", "Copper/gold ×1000", "calc", ("/", "HG=F", "GC=F", 1000), "px"),
    ("Crypto", "Bitcoin", "y", "BTC-USD", "px"),
    ("Crypto", "Ethereum", "y", "ETH-USD", "px"),
    ("Crypto", "Solana", "y", "SOL-USD", "px"),
]
# rows shown in the strip at the top of the report (by label)
MONITOR_STRIP = ["S&P 500", "Hang Seng", "US 10-year", "2s10s curve", "Dollar index", "Gold", "WTI crude", "Bitcoin"]  # glance strip

FINNHUB_KEY = os.environ.get("FINNHUB_API_KEY", "")
CROSS_BUFFER = 0.25                # a 50-day cross counts on a close >= 0.25 ATR beyond the average
RISK_PER_IDEA = 0.01      # suggested risk per idea: 1% of capital lost if the stop is hit
TOP_N = {"ON": 6, "NEUTRAL": 4, "OFF": 3}   # how many "best ideas" to concentrate in, by regime
ACCOUNT_SIZE = float(os.environ.get("ACCOUNT_SIZE", 100_000))
# Rule set. v1 = the frozen baseline (branch v1-frozen). v2 = the version built after the first backtest review:
#   regime as a risk budget (no best ideas against it, half risk in NEUTRAL), CONFIRMED before FRESH, earnings facts
#   counted as one group, volatility-capped position size, and expected value (from the backtest's walk-forward
#   outcome table) instead of the 3:1 gate. Both are kept so the backtest can compare them on the same data.
RULES = os.environ.get("RULES", "v1").lower()
# What the report does. "regime" (default since the monthly backtest): stock selection is switched off - it did not beat
# random picks, and conviction ranked trades slightly backwards. Only the liquidity regime, its playbook, the markets
# monitor, crypto and your positions are shown. "full" turns the idea engine back on (repository variable MODE=full).
MODE = os.environ.get("MODE", "regime").lower()
EARN_GROUP_CAP = 2.0       # v2: EPS revisions, ratings, revenue, margins and forward EPS together count as at most 2 facts
VOL_BUDGET = 0.05          # v2: one position may add at most 5% of the account in annualised volatility
REGIME_RISK = {"with": 1.0, "neutral": 0.5, "against": 0.0}   # v2 risk multiplier for best ideas
EV_TABLE: dict = {}        # v2: outcome table written by backtest.py (docs/data/ev_table.json)
# Broad stock scan: every NYSE/Nasdaq listing (incl. ADRs) that passes these filters, on top of the core list.
SCAN = {"exchanges": ("NYSE", "Nasdaq"), "min_price": 5.0, "min_dollar_vol": 20e6,   # 50-day average $ traded
        "shortlist": 200}                                                            # names that get the slow data
CLASS_CAP = {"Stocks": 3}            # best-idea slots per asset class (others: 2)   # only used to turn the 1% risk budget into option contracts

# ============================================================================ data: live
def fetch_fred(series_id: str, start: str, timeout: int = 12) -> pd.Series:
    """FRED via the official API if FRED_API_KEY is set (free key), else the public CSV link."""
    key = os.environ.get("FRED_API_KEY")
    if key:
        url = (f"https://api.stlouisfed.org/fred/series/observations?series_id={series_id}"
               f"&api_key={key}&file_type=json&observation_start={start}")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            obs = json.loads(r.read().decode())["observations"]
        s = pd.Series({pd.Timestamp(o["date"]): o["value"] for o in obs})
        return pd.to_numeric(s, errors="coerce").dropna()
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={start}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        df = pd.read_csv(io.StringIO(r.read().decode()))
    df.columns = ["date", "value"]
    s = pd.to_numeric(df["value"], errors="coerce")
    s.index = pd.to_datetime(df["date"])
    return s.dropna()

def load_macro_live(start: str, keys: list | None = None) -> dict[str, pd.Series]:
    out, fails = {}, 0
    for k, sid in FRED.items():
        if keys is not None and k not in keys:
            continue
        for attempt in range(2):
            try:
                out[k] = fetch_fred(sid, start); fails = 0
                break
            except Exception as e:
                err = e.__class__.__name__
                time.sleep(1)
        else:
            fails += 1
            print(f"  ! FRED {sid} unavailable ({err}); that input is skipped")
            if fails >= 3 and not out:
                print("  ! FRED looks unreachable from this network - switching to Yahoo proxies.\n"
                      "    Tip: get a free FRED API key (fred.stlouisfed.org/docs/api/api_key.html) and run\n"
                      "    export FRED_API_KEY=yourkey   before the script; it uses a different address.")
                break
    return out

# Yahoo tickers used as stand-ins when FRED series are missing
PROXY_TICKERS = ["^IRX", "^TNX", "HYG", "IEF", "TIP"]

def fill_macro_gaps(macro: dict, prices: dict) -> tuple[dict, list[str]]:
    """Replace missing FRED inputs with market-based proxies from Yahoo. Returns (macro, notes)."""
    m, notes = dict(macro), []
    close = lambda t: prices[t]["Close"] if t in prices else None
    if "fed_funds" not in m and close("^IRX") is not None:
        m["fed_funds"] = close("^IRX"); notes.append("Fed funds ≈ 13-week T-bill yield (^IRX)")
    if "ust10y" not in m and close("^TNX") is not None:
        m["ust10y"] = close("^TNX"); notes.append("10y yield from ^TNX")
    if "hy_spread" not in m and close("HYG") is not None and close("IEF") is not None:
        hy, ie = close("HYG").align(close("IEF"), join="inner")
        m["hy_spread"] = -np.log(hy / ie) * 100 / 3.5       # HYG lagging IEF ~ spreads widening (pp, rough)
        m["_self_ref_hy"] = {"HYG", "IEF"}
        notes.append("HY spread change ≈ HYG vs IEF relative performance")
    if "real10y" not in m and close("TIP") is not None:
        m["real10y"] = -np.log(close("TIP")) * 100 / 6.5    # TIPS price falling ~ real yields rising (pp, rough)
        m["_self_ref_real"] = {"TIP"}
        notes.append("10y real-yield change ≈ TIPS ETF price (duration ~6.5)")
    missing = [k for k in ("cpi", "fed_assets") if k not in m]
    if missing:
        notes.append("no Yahoo proxy for CPI or net liquidity - those votes are skipped")
    if not any(k.startswith("r3m_") for k in m):
        notes.append("no FX rate-gap data - FX ideas fall back to trend only")
    return m, notes

def load_history_max(tickers: list[str], out_dir: str) -> dict[str, pd.DataFrame]:
    """Full daily history (for the regime backtest)."""
    yf = _setup_yfinance(out_dir)
    out = {}
    for t in tickers:
        try:
            d = yf.download(t, period="max", interval="1d", auto_adjust=True, progress=False, threads=False, timeout=30)
            if isinstance(d.columns, pd.MultiIndex): d.columns = d.columns.get_level_values(0)
            if not d.empty: out[t] = d[["Open", "High", "Low", "Close"]].dropna()
        except Exception:
            pass
        time.sleep(0.5)
    return out

def raise_open_file_limit():
    """macOS allows only 256 open files per program by default; parallel downloads can exhaust that."""
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = 4096 if hard == resource.RLIM_INFINITY else min(4096, hard)
        if soft < target:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    except Exception:
        pass

def _setup_yfinance(out_dir: str):
    import warnings, yfinance as yf
    warnings.filterwarnings("ignore", module="yfinance")          # pandas deprecation noise from yfinance
    warnings.filterwarnings("ignore", message=".*inplace keyword.*")
    cache = os.path.join(out_dir, ".yf_cache")
    os.makedirs(cache, exist_ok=True)
    try:
        yf.set_tz_cache_location(cache)                           # a cache folder we know is writable
    except Exception:
        pass
    return yf

def load_prices_live(tickers: list[str], out_dir: str = "trade_ideas_output", batch: int = 10, quiet: bool = False) -> dict[str, pd.DataFrame]:
    yf = _setup_yfinance(out_dir)
    out = {}
    def grab(batch, threads):
        try:
            raw = yf.download(batch, period="2y", interval="1d", auto_adjust=True, group_by="ticker",
                              progress=False, threads=threads, timeout=20)
        except Exception:
            return
        for t in batch:
            try:
                d = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
                d = d[[c for c in ("Open", "High", "Low", "Close", "Volume") if c in d.columns]].dropna(subset=["Open", "High", "Low", "Close"])
                if len(d) > 60:
                    out[t] = d
            except Exception:
                pass
    for i in range(0, len(tickers), batch):                       # small batches, few connections at once
        grab(tickers[i:i + batch], threads=4)
        time.sleep(0.3)
        if quiet and (i // batch) % 40 == 39:
            print(f"  ... {i + batch}/{len(tickers)} tickers, {len(out)} with data")
    retry = [t for t in tickers if t not in out]
    if retry and len(retry) <= 60:
        print(f"  retrying {len(retry)} tickers one by one ...")
        for t in retry:
            grab([t], threads=False)
    missing = [t for t in tickers if t not in out]
    if missing and not quiet:
        print(f"  ! no price data for: {', '.join(missing)}")
    print(f"  prices loaded for {len(out)}/{len(tickers)} tickers")
    return out

# ============================================================================ broad stock scan
_TICK_OK = __import__("re").compile(r"^[A-Z]{1,5}(-[A-Z])?$")

def load_us_listings(out_dir: str) -> dict[str, str]:
    """{ticker: company name} for every NYSE/Nasdaq listing the SEC knows (US companies and ADRs).
    Cached so a failed download falls back to the last good list."""
    cache = dpath(out_dir, "us_listings.json")
    try:
        js = _get_json("https://www.sec.gov/files/company_tickers_exchange.json", {"User-Agent": SEC_UA})
        f = js.get("fields") or ["cik", "name", "ticker", "exchange"]
        i_c, i_n, i_t, i_x = (f.index(k) for k in ("cik", "name", "ticker", "exchange"))
        seen, out = set(), {}
        for row in js["data"]:
            t, x, cik = str(row[i_t] or "").upper(), row[i_x], row[i_c]
            if x not in SCAN["exchanges"] or not _TICK_OK.match(t) or cik in seen:
                continue
            if len(t) == 5 and t[-1] in "WUR":          # warrants, units, rights
                continue
            seen.add(cik); out[t] = str(row[i_n]).title()
        json.dump(out, open(cache, "w"))
        return out
    except Exception as e:
        print(f"  ! SEC listings unavailable ({e.__class__.__name__}); using the last saved list")
        try:
            return json.load(open(cache))
        except Exception:
            return {}

def dollar_volume(d: pd.DataFrame, n: int = 50) -> float:
    if "Volume" not in d or d["Volume"].tail(n).isna().all():
        return float("nan")
    return float((d["Close"] * d["Volume"]).tail(n).mean())

def scan_funnel(prices: dict, core: set, names: dict) -> tuple[list[str], dict]:
    """Liquidity + timing filter. Returns (survivors, stats)."""
    st = {"listed": len(names), "with_prices": 0, "liquid": 0, "trending": 0, "liquid_list": [], "ipo_list": []}
    keep = []
    for t, d in prices.items():
        if t in core or t not in names:
            continue
        st["with_prices"] += 1
        if len(d) < 20 or float(d["Close"].iloc[-1]) < SCAN["min_price"]:
            continue
        dv = dollar_volume(d, min(50, len(d)))
        if not dv >= SCAN["min_dollar_vol"]:
            continue
        if len(d) < 210:                                  # too young for the 200-day: recent IPO
            st["ipo_list"].append(t)
            if len(d) >= 60: st["liquid_list"].append(t)
            continue
        st["liquid"] += 1; st["liquid_list"].append(t)
        pf = price_frame(d)
        if any(timing(pf, s_)["state"] in ("FRESH", "CONFIRMED", "EARLY") for s_ in (1, -1)):
            keep.append(t)
    st["trending"] = len(keep)
    return keep, st

def scan_shortlist(cands: list[str], prices: dict, macro: dict, funds: dict, R: dict, n: int) -> list[str]:
    """Rank candidates on the cheap evidence (regime + SEC filings) before spending the slow data on them."""
    scored = []
    for t in cands:
        f = funds.get(t, {})
        pf = price_frame(prices[t])
        dv = dollar_volume(prices[t])
        if f:
            E = macro_evidence("stock", R, macro, prices, f, t)
            d, conv, *_ = score_thesis(E, "stock")
            if d == 0 or timing(pf, d)["state"] not in ("FRESH", "CONFIRMED", "EARLY"):
                continue
            scored.append((1, conv, dv, t))
        else:          # no SEC numbers (many ADRs): keep the most liquid confirmed trends, Yahoo data may fill in
            if any(timing(pf, s_)["state"] in ("FRESH", "CONFIRMED") for s_ in (1, -1)):
                scored.append((0, 0, dv, t))
    scored.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
    with_sec = [x for x in scored if x[0] == 1][: int(n * 0.8)]
    without = [x for x in scored if x[0] == 0][: n - len(with_sec)]
    return [x[3] for x in with_sec + without]

DEMO_SCAN = ["NTRA", "HPE", "WWD", "CPNG", "TEVA", "GGAL", "MELI", "VST", "CEG", "APP", "AXON", "FICO", "DECK", "ANET",
             "CRWD", "DDOG", "NET", "SNOW", "SHOP", "SE", "NU", "CELH", "ELF", "ONON", "DKNG", "RCL", "CCL", "FTNT", "PANW",
             "TOST", "HOOD", "SOFI", "RKLB", "CAVA", "WING", "DUOL", "TTD", "ZS", "MDB", "TEAM", "HUBS", "ROKU", "PINS",
             "SNAP", "LYFT", "DASH", "ABNB", "EXPE", "BKNG", "ULTA", "LULU", "CMG", "DPZ", "YUM", "SBUX", "TGT", "DG",
             "DLTR", "KR", "SFM", "BJ", "CASY", "MUSA", "WSM", "RH", "TSCO", "ORLY", "AZO", "GPC", "POOL", "BLDR", "MLM",
             "VMC", "URI", "PWR", "EME", "FIX", "STRL", "MTZ", "J", "ACM", "TT", "CARR", "LII", "GNRC", "HUBB", "ETN",
             "VRT", "NVT", "AYI", "WCC", "GWW", "FAST", "MSM", "SNA", "ITW", "DOV", "PH", "ROK", "AME", "IEX", "XYL"]

def load_fundamentals_live(tickers: list[str]) -> dict[str, dict]:
    """Best-effort forward-looking fundamentals per stock. Any field that fails is left out."""
    yf = _setup_yfinance("trade_ideas_output")
    out = {}
    for n, t in enumerate(tickers, 1):
        f = {}
        try:
            tk = yf.Ticker(t)
            info = tk.info or {}
            f["revenue_growth"] = info.get("revenueGrowth")
            f["fwd_eps"], f["ttm_eps"] = info.get("forwardEps"), info.get("trailingEps")
            f["sector"], f["industry"], f["mcap"] = info.get("sector"), info.get("industry"), info.get("marketCap")
            f["short_float"], f["fwd_pe"], f["ps"] = info.get("shortPercentOfFloat"), info.get("forwardPE"), info.get("priceToSalesTrailing12Months")
            f["target_mean"], f["n_analysts"], f["beta"] = info.get("targetMeanPrice"), info.get("numberOfAnalystOpinions"), info.get("beta")
            f["target_high"], f["target_low"] = info.get("targetHighPrice"), info.get("targetLowPrice")
            try:  # analyst revisions to next fiscal year EPS
                et = tk.get_eps_trend() if hasattr(tk, "get_eps_trend") else tk.eps_trend
                if et is not None and len(et):
                    row = et.loc["+1y"] if "+1y" in et.index else et.iloc[-1]
                    f["eps_now"], f["eps_90d"] = float(row["current"]), float(row["90daysAgo"])
            except Exception:
                pass
            try:  # operating margin, last 4 quarters vs the 4 before
                q = tk.quarterly_income_stmt
                if q is not None and q.shape[1] >= 5:
                    rev = q.loc["Total Revenue"].astype(float)
                    op = q.loc["Operating Income"].astype(float)
                    k = min(8, q.shape[1])
                    recent, prior = slice(0, 4), slice(4, k)
                    f["margin_now"] = op.iloc[recent].sum() / rev.iloc[recent].sum()
                    f["margin_prev"] = op.iloc[prior].sum() / rev.iloc[prior].sum()
            except Exception:
                pass
        except Exception:
            pass
        out[t] = f
        if n % 10 == 0:
            print(f"  fundamentals {n}/{len(tickers)}")
            time.sleep(0.5)
    return out

# ============================================================================ data: extra sources (optional keys)
def _get_json(url: str, headers: dict | None = None, timeout: int = 20):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

def is_us_stock(t: str) -> bool:
    return not t.endswith(".HK")

# --- Finnhub (FINNHUB_API_KEY): analyst recommendation trends, earnings dates, headlines. US stocks only here.
FH = "https://finnhub.io/api/v1"

def load_finnhub(stocks: list[str], key: str) -> tuple[dict, dict]:
    """Returns ({ticker: {'rec_now', 'rec_3m'}}, {ticker: earnings_date}). Free plan: ~60 calls/min, so we pace."""
    recs, earn = {}, {}
    today = dt.date.today()
    try:   # one call for the whole earnings calendar, next 45 days
        cal = _get_json(f"{FH}/calendar/earnings?from={today}&to={today + dt.timedelta(days=45)}&token={key}")
        wanted = set(stocks)
        for e in cal.get("earningsCalendar", []):
            sym = (e.get("symbol") or "").replace(".", "-")
            if sym in wanted and e.get("date"):
                d = dt.date.fromisoformat(e["date"])
                earn[sym] = min(d, earn.get(sym, d))
    except Exception as e:
        print(f"  ! Finnhub earnings calendar unavailable ({e.__class__.__name__})")
    score = lambda p: (2 * p.get("strongBuy", 0) + p.get("buy", 0) - p.get("sell", 0) - 2 * p.get("strongSell", 0)) / \
        max(1, sum(p.get(k, 0) for k in ("strongBuy", "buy", "hold", "sell", "strongSell")))
    fails = 0
    for t in stocks:
        try:
            rows = _get_json(f"{FH}/stock/recommendation?symbol={t.replace('-', '.')}&token={key}")
            rows = sorted(rows, key=lambda r: r.get("period", ""), reverse=True)   # newest first
            if len(rows) >= 4:
                recs[t] = {"rec_now": score(rows[0]), "rec_3m": score(rows[3]), "rec_n": sum(rows[0].get(k, 0) for k in ("strongBuy", "buy", "hold", "sell", "strongSell"))}
            fails = 0
        except Exception:
            fails += 1
            if fails >= 3:
                print("  ! Finnhub not answering - skipping analyst trends"); break
        time.sleep(1.1)
    print(f"  Finnhub: analyst trends for {len(recs)} stocks, {len(earn)} upcoming earnings dates")
    return recs, earn

def load_news(tickers: list[str], key: str, per: int = 3) -> dict:
    """Recent headlines (last 7 days) for a short list of tickers. Headline + source + link only."""
    out, today = {}, dt.date.today()
    for t in tickers:
        try:
            rows = _get_json(f"{FH}/company-news?symbol={t.replace('-', '.')}&from={today - dt.timedelta(days=7)}&to={today}&token={key}")
            rows = sorted(rows, key=lambda r: r.get("datetime", 0), reverse=True)
            out[t] = [{"headline": r.get("headline", "")[:160], "source": r.get("source", ""), "url": r.get("url", ""),
                       "date": dt.datetime.utcfromtimestamp(r.get("datetime", 0)).strftime("%d %b")} for r in rows[:per] if r.get("headline")]
        except Exception:
            pass
        time.sleep(1.1)
    return out

def yahoo_news(tickers: list[str], per: int = 3) -> dict:
    """Fallback headlines from Yahoo (no key). Handles both old and new yfinance news formats."""
    out = {}
    try:
        import yfinance as yf
    except Exception:
        return out
    for t in tickers:
        try:
            items = yf.Ticker(t).news or []
            rows = []
            for it in items[:per]:
                c = it.get("content", it)
                url = (c.get("canonicalUrl") or {}).get("url") if isinstance(c.get("canonicalUrl"), dict) else c.get("link", "")
                prov = c.get("provider", {})
                rows.append({"headline": (c.get("title") or "")[:160], "source": prov.get("displayName", "") if isinstance(prov, dict) else c.get("publisher", ""),
                             "url": url or "", "date": str(c.get("pubDate", ""))[:10]})
            out[t] = [r for r in rows if r["headline"]]
        except Exception:
            pass
    return out

# --- SEC EDGAR (no key; SEC asks for a contact in the User-Agent): official revenue and operating income, US filers.
SEC_UA = os.environ.get("SEC_CONTACT_EMAIL", "trade-ideas personal-research@example.com")
REV_CONCEPTS = ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet",
                "RevenueFromContractWithCustomerIncludingAssessedTax"]

def _qkey(end: dt.date) -> tuple:
    """Calendar quarter a fiscal period belongs to (shifted 20 days so 52/53-week year-ends land correctly)."""
    e = end - dt.timedelta(days=20)
    return (e.year, (e.month - 1) // 3 + 1)

def _qprev(k: tuple, n: int = 1) -> tuple:
    y, q = k
    for _ in range(n):
        y, q = (y, q - 1) if q > 1 else (y - 1, 4)
    return (y, q)

def quarterly_series(concept: dict, asof: str | None = None) -> dict:
    """{(year, q): value} built from each fact's start/end dates (~3-month periods), keeping the latest filing
    made on or before `asof`. Q4 is rebuilt as the fiscal year minus the three quarters before it.
    (SEC's 'frame' tags can't be used point-in-time: they sit only on the most recent filing of each period.)"""
    entries = concept.get("units", {}).get("USD", [])
    q, fy = {}, {}
    for e in entries:
        filed = e.get("filed", "")
        if asof and filed > asof:                       # point-in-time: ignore filings made after `asof`
            continue
        try:
            st, en = dt.date.fromisoformat(e["start"]), dt.date.fromisoformat(e["end"])
            days, k = (en - st).days, _qkey(en)
        except (KeyError, ValueError):                  # no dates: fall back to the frame tag (CY2025Q3 / CY2025)
            fr = e.get("frame", "")
            if len(fr) == 8 and fr.startswith("CY") and fr[6] == "Q":
                days, k = 91, (int(fr[2:6]), int(fr[7]))
            elif len(fr) == 6 and fr.startswith("CY"):
                days, k = 365, (int(fr[2:6]), 4)
            else:
                continue
        bucket = q if 80 <= days <= 100 else fy if 350 <= days <= 380 else None
        if bucket is None:
            continue
        if k not in bucket or filed >= bucket[k][0]:
            bucket[k] = (filed, float(e["val"]))
    q = {k: v for k, (f, v) in q.items()}
    for k, (f, v) in fy.items():
        prev = [_qprev(k, i) for i in (1, 2, 3)]
        if k not in q and all(p_ in q for p_ in prev):
            q[k] = v - sum(q[p_] for p_ in prev)
    return q

def ttm_pair(q: dict):
    """Sum of the last 4 quarters and of the 4 before, if 8 consecutive quarters exist."""
    if len(q) < 8:
        return None
    keys = sorted(q)
    last = keys[-1]
    seq = []
    y, k = last
    for _ in range(8):
        if (y, k) not in q:
            return None
        seq.append(q[(y, k)])
        y, k = (y, k - 1) if k > 1 else (y - 1, 4)
    return sum(seq[:4]), sum(seq[4:]), f"{last[0]}Q{last[1]}"

_CIK = {}

def sec_cik_map() -> dict:
    if not _CIK:
        mp = _get_json("https://www.sec.gov/files/company_tickers.json", {"User-Agent": SEC_UA})
        _CIK.update({v["ticker"].upper(): int(v["cik_str"]) for v in mp.values()})
    return _CIK

def load_sec(stocks: list[str], asof: str | None = None) -> dict:
    out = {}
    try:
        cik = sec_cik_map()
    except Exception as e:
        print(f"  ! SEC ticker list unavailable ({e.__class__.__name__}); set SEC_CONTACT_EMAIL if this repeats")
        return out
    for t in stocks:
        c = cik.get(t.upper()) or cik.get(t.upper().replace("-", "."))
        if not c:
            continue                                   # e.g. foreign filers (TSM, ASML, NVO) file IFRS 20-Fs
        try:
            allf = _get_json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{c:010d}.json", {"User-Agent": SEC_UA})["facts"]
            facts = allf.get("us-gaap", {})
            sh = [e for e in allf.get("dei", {}).get("EntityCommonStockSharesOutstanding", {}).get("units", {}).get("shares", [])
                  if not asof or e.get("filed", "") <= asof]
            best = None
            for name in REV_CONCEPTS:
                if name in facts:
                    p = ttm_pair(quarterly_series(facts[name], asof))
                    if p and (best is None or p[2] > best[2]):
                        best = p
            rec = {}
            if best and best[1] > 0:
                rec["sec_rev_growth"], rec["sec_period"] = best[0] / best[1] - 1, best[2]
                oi = ttm_pair(quarterly_series(facts["OperatingIncomeLoss"], asof)) if "OperatingIncomeLoss" in facts else None
                if oi and oi[2] == best[2] and best[0] > 0:
                    rec["sec_margin_now"], rec["sec_margin_prev"] = oi[0] / best[0], oi[1] / best[1]
            if sh:
                last_filed = max(e.get("filed", "") for e in sh)
                rec["shares"] = sum(float(e["val"]) for e in sh if e.get("filed", "") == last_filed)   # all share classes
            if rec:
                out[t] = rec
        except Exception:
            pass
        time.sleep(0.15)                               # SEC fair-access: stay well under 10 requests/second
    print(f"  SEC EDGAR: filings data for {len(out)} US stocks")
    return out

# --- SEC Form 4 insider transactions (no key). Only open-market PURCHASES count as evidence; sales are ignored
# because insiders sell for many non-informative reasons (taxes, diversification, pre-set 10b5-1 plans).
import xml.etree.ElementTree as ET

def _xv(node, path):
    """Text of <path>/value (Form 4 wraps most fields in <value>), or of <path> itself."""
    el = node.find(path + "/value")
    if el is None:
        el = node.find(path)
    return (el.text or "").strip() if el is not None and el.text else ""

def parse_form4(xml_text: str) -> list[dict]:
    root = ET.fromstring(xml_text)
    rel = root.find("reportingOwner/reportingOwnerRelationship")
    owner = _xv(root, "reportingOwner/reportingOwnerId/rptOwnerName")
    title = _xv(rel, "officerTitle") if rel is not None else ""
    is_dir = _xv(rel, "isDirector") in ("1", "true") if rel is not None else False
    is_off = _xv(rel, "isOfficer") in ("1", "true") if rel is not None else False
    out = []
    for tx in root.findall("nonDerivativeTable/nonDerivativeTransaction"):
        code = _xv(tx, "transactionCoding/transactionCode")
        try:
            sh = float(_xv(tx, "transactionAmounts/transactionShares") or 0)
            px = float(_xv(tx, "transactionAmounts/transactionPricePerShare") or 0)
            after = float(_xv(tx, "postTransactionAmounts/sharesOwnedFollowingTransaction") or 0)
        except ValueError:
            continue
        out.append({"owner": owner, "title": title, "director": is_dir, "officer": is_off, "code": code,
                    "ad": _xv(tx, "transactionAmounts/transactionAcquiredDisposedCode"),
                    "date": _xv(tx, "transactionDate"), "shares": sh, "price": px, "after": after})
    return out

def load_insiders(stocks: list[str], out_dir: str, days: int = 90, max_filings: int = 25, asof: dt.date | None = None) -> dict:
    """{ticker: summary of open-market insider buying in the last `days`}. Parsed filings are cached on disk,
    so later runs only download new Form 4s."""
    cache_path = dpath(out_dir, "form4_cache.json")
    try:
        cache = json.load(open(cache_path))
    except Exception:
        cache = {}
    try:
        cik = sec_cik_map()
    except Exception as e:
        print(f"  ! SEC ticker list unavailable ({e.__class__.__name__})")
        return {}
    ref = asof or dt.date.today()
    cutoff = ref - dt.timedelta(days=days)
    out, fetched = {}, 0
    for t in stocks:
        c = cik.get(t.upper()) or cik.get(t.upper().replace("-", "."))
        if not c:
            continue
        try:
            rec = _get_json(f"https://data.sec.gov/submissions/CIK{c:010d}.json", {"User-Agent": SEC_UA})["filings"]["recent"]
            time.sleep(0.12)
        except Exception:
            continue
        txs, n = [], 0
        for acc, fdate, form, doc in zip(rec["accessionNumber"], rec["filingDate"], rec["form"], rec["primaryDocument"]):
            if form != "4" or not (cutoff <= dt.date.fromisoformat(fdate) <= ref):
                continue
            n += 1
            if n > max_filings:
                break
            if acc not in cache:
                url = f"https://www.sec.gov/Archives/edgar/data/{c}/{acc.replace('-', '')}/{doc.split('/')[-1]}"
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": SEC_UA})
                    with urllib.request.urlopen(req, timeout=20) as r:
                        cache[acc] = parse_form4(r.read().decode("utf-8", "ignore"))
                    fetched += 1
                except Exception:
                    cache[acc] = []
                time.sleep(0.12)                    # SEC fair access: < 10 requests/second
            txs += cache[acc]
        buys = [x for x in txs if x["code"] == "P" and x["ad"] == "A" and x["shares"] > 0 and x["price"] > 0
                and x["date"] and cutoff <= dt.date.fromisoformat(x["date"][:10]) <= ref]
        if buys:
            by = {}
            for b in buys:
                d_ = by.setdefault(b["owner"], {"value": 0.0, "shares": 0.0, "after": 0.0, "title": b["title"]})
                d_["value"] += b["shares"] * b["price"]; d_["shares"] += b["shares"]; d_["after"] = max(d_["after"], b["after"])
            top_role = any(any(k in (v["title"] or "").upper() for k in ("CHIEF EXECUTIVE", "CEO", "CHIEF FINANCIAL", "CFO"))
                           for v in by.values())
            big_add = any(v["after"] > v["shares"] and v["shares"] / (v["after"] - v["shares"]) >= 0.10 for v in by.values())
            out[t] = {"buyers": len(by), "value": sum(v["value"] for v in by.values()), "ceo_cfo": top_role,
                      "big_add": big_add, "last": max(b["date"][:10] for b in buys)}
    try:
        json.dump(cache, open(cache_path, "w"))
    except Exception:
        pass
    print(f"  SEC Form 4: open-market insider buying found at {len(out)} of {len(stocks)} US stocks ({fetched} new filings read)")
    return out

def insider_evidence(ins: dict | None) -> list[dict]:
    """+1 for meaningful open-market buying: 2+ insiders, or CEO/CFO buying $100k+, or any buy of $500k+,
    or an insider adding 10%+ to their holding."""
    if not ins:
        return []
    v = ins["value"]
    strong = ins["buyers"] >= 2 or (ins["ceo_cfo"] and v >= 100_000) or v >= 500_000 or ins["big_add"]
    if not strong:
        return []
    who = f"{ins['buyers']} insider{'s' if ins['buyers'] > 1 else ''}" + (" incl. CEO/CFO" if ins["ceo_cfo"] else "")
    val = f"${v / 1e6:.1f}M" if v >= 1e6 else f"${v / 1e3:.0f}k"
    very = (ins["buyers"] >= 2 and ins["ceo_cfo"]) or v >= 1_000_000
    return [ev(f"Insider open-market buying, 90 days (SEC Form 4): {who}, latest {ins['last']}", val, 1, s=1.0 if very else 0.6)]

# --- CFTC Commitments of Traders (no key): speculators' net positioning, weekly. Legacy futures-only report.
COT_CODES = {   # Yahoo ticker -> (CFTC contract market code, sign: +1 if COT long = long this ticker)
    "GC=F": ("088691", 1), "SI=F": ("084691", 1), "HG=F": ("085692", 1), "CL=F": ("067651", 1), "BZ=F": ("067651", 1),
    "NG=F": ("023651", 1), "ZC=F": ("002602", 1), "ZW=F": ("001602", 1), "ZS=F": ("005602", 1),
    "EURUSD=X": ("099741", 1), "GBPUSD=X": ("096742", 1), "AUDUSD=X": ("232741", 1), "NZDUSD=X": ("112741", 1),
    "USDJPY=X": ("097741", -1), "USDCAD=X": ("090741", -1), "USDCHF=X": ("092741", -1), "DX-Y.NYB": ("098662", 1),
    "SHY": ("042601", 1), "IEF": ("043602", 1), "TLT": ("020601", 1), "BTC-USD": ("133741", 1),
    "SPY": ("13874A", 1), "QQQ": ("209742", 1),
}

def load_cot(years: int = 3) -> dict:
    """{ticker: {'pct': percentile of net spec positioning over ~3 years, 'net': net/OI, 'date', 'market'}}."""
    import zipfile
    frames = []
    for y in range(dt.date.today().year - years + 1, dt.date.today().year + 1):
        try:
            req = urllib.request.Request(f"https://www.cftc.gov/files/dea/history/deacot{y}.zip", headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=40) as r:
                z = zipfile.ZipFile(io.BytesIO(r.read()))
            name = next(n for n in z.namelist() if n.lower().endswith(".txt"))
            frames.append(pd.read_csv(z.open(name), low_memory=False, dtype={"CFTC Contract Market Code": str}))
        except Exception as e:
            print(f"  ! CFTC {y} file unavailable ({e.__class__.__name__})")
    if not frames:
        return {}
    df = pd.concat(frames, ignore_index=True)
    df.columns = [c.strip() for c in df.columns]
    code_col, date_col = "CFTC Contract Market Code", "As of Date in Form YYYY-MM-DD"
    df[code_col] = df[code_col].astype(str).str.strip().str.zfill(6)   # keep leading zeros (088691)
    df[date_col] = pd.to_datetime(df[date_col])
    out = {}
    for t, (code, sign) in COT_CODES.items():
        sub = df[df[code_col] == code].sort_values(date_col)
        if len(sub) < 52:
            continue
        net = sign * (sub["Noncommercial Positions-Long (All)"] - sub["Noncommercial Positions-Short (All)"]) / sub["Open Interest (All)"]
        net = net.tail(156)
        out[t] = {"pct": float((net <= net.iloc[-1]).mean()), "net": float(net.iloc[-1]),
                  "date": sub[date_col].iloc[-1].strftime("%d %b"), "market": str(sub["Market and Exchange Names"].iloc[-1]).strip()}
    print(f"  CFTC: positioning for {len(out)} markets (latest report {max((v['date'] for v in out.values()), default='n/a')})")
    return out

# ============================================================================ data: demo (synthetic)
def make_demo(tickers: list[str], seed: int = 7):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=520)
    prices = {}
    for t in tickers + BENCHMARKS:
        drift = rng.normal(0.0002, 0.0007)
        vol = 0.02 if t not in ("SHY",) else 0.002
        r = rng.normal(drift, vol, len(idx))
        close = 100 * np.exp(np.cumsum(r))
        hi = close * (1 + np.abs(rng.normal(0, vol / 2, len(idx))))
        lo = close * (1 - np.abs(rng.normal(0, vol / 2, len(idx))))
        prices[t] = pd.DataFrame({"Open": close, "High": hi, "Low": lo, "Close": close,
                                  "Volume": rng.lognormal(13.5, 1.0) * np.ones(len(idx))}, index=idx)
    d = pd.date_range(end=pd.Timestamp.today(), periods=2400, freq="D")
    lin = lambda a, b: pd.Series(np.linspace(a, b, len(d)) + np.cumsum(rng.normal(0, abs(b - a) / 300 + abs(a) * 0.0015, len(d))), index=d)
    m = pd.date_range(end=pd.Timestamp.today(), periods=80, freq="MS")
    mlin = lambda a, b: pd.Series(np.linspace(a, b, len(m)), index=m)
    macro = {"fed_funds": lin(5.3, 3.6), "ust2y": lin(4.8, 3.5), "ust10y": lin(4.3, 4.4),
             "real10y": lin(2.1, 1.8), "cpi": pd.Series(np.linspace(300, 324, len(m)), index=m),
             "fed_assets": lin(7.6e6, 6.7e6), "tga": lin(750, 800), "rrp": lin(600, 20),
             "hy_spread": lin(4.0, 3.1), "r3m_USD": mlin(5.4, 3.8), "r3m_EUR": mlin(3.9, 2.0),
             "r3m_GBP": mlin(5.3, 3.9), "r3m_JPY": mlin(0.0, 0.7), "r3m_AUD": mlin(4.3, 3.7),
             "r3m_CAD": mlin(5.0, 2.7), "r3m_CHF": mlin(1.7, 0.0), "r3m_NZD": mlin(5.6, 3.0),
             "ecb_assets": lin(6.9e6, 6.3e6), "boj_assets": mlin(7.5e6, 7.3e6),
             "ust3m": lin(5.4, 3.7), "ust5y": lin(4.2, 3.8), "ust30y": lin(4.4, 4.7), "be10y": lin(2.3, 2.3), "ig_spread": lin(1.3, 0.85),
             "nfci": lin(-0.3, -0.5), "sofr": lin(5.31, 3.62), "iorb": lin(5.30, 3.65), "m2": pd.Series(np.linspace(20e3, 22.5e3, len(m)), index=m)}
    fund = {t: {"revenue_growth": rng.normal(0.08, 0.12), "fwd_eps": 5 + rng.normal(0.5, 1),
                "ttm_eps": 5.0, "eps_now": 6 + rng.normal(0, 0.3), "eps_90d": 6.0,
                "margin_now": 0.2 + rng.normal(0, 0.03), "margin_prev": 0.2,
                "sector": "Technology", "industry": ["Semiconductors", "Software—Infrastructure", "Medical Devices", "Specialty Retail"][hash(t) % 4],
                "mcap": float(np.exp(rng.uniform(np.log(5e8), np.log(3e12)))),
                "short_float": float(rng.uniform(0.01, 0.25)), "fwd_pe": float(rng.uniform(8, 45)), "target_mean": None, "target_high": None, "target_low": None,
                "n_analysts": int(rng.integers(3, 45)), "beta": float(rng.uniform(0.6, 2.0))}
            for t in tickers}
    return prices, macro, fund

# ============================================================================ helpers
def sgn(x, eps=0.0):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return 0
    return 1 if x > eps else (-1 if x < -eps else 0)

def last(s: pd.Series | None):
    return None if s is None or s.dropna().empty else float(s.dropna().iloc[-1])

def change(s: pd.Series | None, days: int):
    """Change in level over the last `days` calendar days (None if not enough data)."""
    if s is None or s.dropna().empty:
        return None
    s = s.dropna()
    past = s[s.index <= s.index[-1] - pd.Timedelta(days=days)]
    return None if past.empty else float(s.iloc[-1] - past.iloc[-1])

def pct(x, d=1):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:+.{d}f}%"

# ============================================================================ macro regime
def macro_regime(m: dict[str, pd.Series]) -> dict:
    ff = m.get("fed_funds")
    cpi = m.get("cpi")
    infl = infl_6m_ago = None
    if cpi is not None and len(cpi) > 19:
        yoy = cpi.pct_change(12) * 100
        infl, infl_6m_ago = float(yoy.iloc[-1]), float(yoy.iloc[-7])
    conds = []   # (key, label, value text, vote +1/-1/0, explanation)

    d_ff = change(ff, 182)
    conds.append(("fed", "Fed not tightening (6m change in Fed funds)",
                  f"{d_ff:+.2f}pp" if d_ff is not None else "n/a",
                  0 if d_ff is None else (1 if d_ff <= 0 else -1), "Policy rate falling or flat = easier money"))
    curve = (last(m.get("ust10y")) - last(ff)) if last(ff) is not None and last(m.get("ust10y")) is not None else None
    conds.append(("curve", "Yield curve positive (10y minus Fed funds)",
                  f"{curve:+.2f}pp" if curve is not None else "n/a",
                  0 if curve is None else (1 if curve > 0 else -1), "Policy not restrictive versus long rates"))
    real = (last(ff) - infl) if last(ff) is not None and infl is not None else None
    conds.append(("real", "Real Fed funds below 2%", f"{real:.2f}%" if real is not None else "n/a",
                  0 if real is None else (1 if real < 2 else -1), "Fed funds minus CPI inflation"))
    nl = None
    if all(k in m for k in ("fed_assets", "tga", "rrp")):
        bn = lambda x: x / 1000 if x.dropna().median() > 50_000 else x   # FRED mixes $m (WALCL, WTREGEN) and $bn (RRP)
        w = bn(m["fed_assets"]).resample("W").last()
        nl_series = (w - bn(m["tga"]).resample("W").last().reindex(w.index).ffill()
                     - bn(m["rrp"]).resample("W").last().reindex(w.index).ffill()).dropna()
        nl = change(nl_series, 91)
    conds.append(("netliq", "Net liquidity rising (Fed assets − TGA − RRP, 13 weeks)",
                  f"{nl:+,.0f}bn" if nl is not None else "n/a",
                  0 if nl is None else sgn(nl), "Dollars actually reaching markets"))
    g = []
    for k_ in ("ecb_assets", "boj_assets"):
        ser = m.get(k_)
        if ser is not None and len(ser.dropna()) > 4:
            ser = ser.dropna(); past = ser[ser.index <= ser.index[-1] - pd.Timedelta(days=91)]
            if len(past):
                g.append(float(ser.iloc[-1] / past.iloc[-1] - 1))
    gl = float(np.mean(g)) if g else None
    conds.append(("global", "Global liquidity rising (ECB + Bank of Japan balance sheets, 3 months)",
                  f"{gl:+.1%}" if gl is not None else "n/a",
                  0 if gl is None else sgn(gl, 0.005), "Liquidity is global, not just the Fed"))
    d_hy = change(m.get("hy_spread"), 91)
    conds.append(("credit", "Credit spreads tightening (HY spread, 3 months)",
                  f"{d_hy:+.2f}pp" if d_hy is not None else "n/a",
                  0 if d_hy is None else -sgn(d_hy, 0.05), "Credit markets confirm or deny the Fed"))
    priced = (last(m.get("ust2y")) - last(ff)) if (m.get("ust2y") is not None and last(ff) is not None) else None
    votes = [c[3] for c in conds if c[3] != 0]
    score = float(np.mean(votes)) if votes else 0.0
    label = "ON" if score >= 0.4 else ("OFF" if score <= -0.4 else "NEUTRAL")   # ON = clearly easy, e.g. 5 of 6 inputs
    return {"score": score, "label": label, "conditions": conds, "d_ff": d_ff, "infl": infl,
            "d_infl": None if infl is None else infl - infl_6m_ago, "d_hy": d_hy,
            "d_real10": change(m.get("real10y"), 91), "d_10y": change(m.get("ust10y"), 91), "priced": priced}

def fx_differential(m: dict, ccy: str):
    """6-month change in (foreign 3m rate − US 3m rate): + means the foreign central bank is turning
    relatively hawkish. Returns (vote, text)."""
    f, u = m.get(f"r3m_{ccy}"), m.get("r3m_USD")
    if f is None or u is None or len(f) < 8 or len(u) < 8:
        return 0, "rate differential n/a"
    if (pd.Timestamp.today() - max(f.index[-1], u.index[-1])).days > 150:
        return 0, f"{ccy} rate data stale (last {f.index[-1]:%b %Y})"
    diff = (f - u.reindex(f.index).ffill()).dropna()
    if len(diff) < 7:
        return 0, "rate differential n/a"
    chg = float(diff.iloc[-1] - diff.iloc[-7])
    return sgn(chg, 0.1), f"{ccy}–USD 3m rate gap {chg:+.2f}pp over 6m"

# ============================================================================ evidence (the thesis)
# Every macro or fundamental fact is one line of evidence with a vote: +1 supports LONG, -1 supports SHORT.
# Conviction comes ONLY from this evidence. Price is used afterwards, for timing, never for conviction.

REGIME_WEIGHT = 3.0   # all liquidity inputs together count as 3 facts: they describe one shared backdrop

def ev(label: str, value: str, vote: int, w: float = 1.0, s: float = 1.0) -> dict:
    """One fact. vote = direction (+1/-1/0), w = weight (independent facts = 1), s = strength 0.3-1.0."""
    return {"label": label, "value": value, "vote": int(vote), "w": float(w), "s": round(float(s), 2)}

# --- graded strength: how strong is a 'yes'? For stocks, measured against all stocks checked in the same run
#     (0.3 = weakest that still counts, 1.0 = top of the pack). Fallback when there's no comparison set: fixed bands.
STRENGTH_BANDS = {"eps_rev": (0.01, 0.20), "rec": (0.10, 0.50), "rev_g": (0.10, 0.40), "margin": (0.005, 0.04),
                  "fwd_eps": (0.10, 0.50), "rs": (0.05, 0.30)}       # (threshold for a vote, 'very strong' level)
STRENGTH_REF: dict = {}

def strength(kind: str, x: float) -> float:
    if x is None or not np.isfinite(x):
        return 1.0
    ref = STRENGTH_REF.get(kind, {}).get(1 if x > 0 else -1)
    if ref is not None and len(ref) >= 15:
        pct = float(np.searchsorted(ref, abs(x), side="right")) / len(ref)
        return 0.3 + 0.7 * min(max(pct, 0.0), 1.0)
    lo, hi = STRENGTH_BANDS.get(kind, (0, 1))
    return 0.3 + 0.7 * min(max((abs(x) - lo) / (hi - lo), 0.0), 1.0) if hi > lo else 1.0

def stock_raw_facts(f: dict, rs: float | None = None) -> dict:
    """The raw numbers behind each stock fact (same rules as fundamental_evidence)."""
    out = {}
    if f.get("eps_now") and f.get("eps_90d"):
        out["eps_rev"] = f["eps_now"] / f["eps_90d"] - 1
    if f.get("rec_now") is not None and f.get("rec_3m") is not None:
        out["rec"] = f["rec_now"] - f["rec_3m"]
    g = f.get("sec_rev_growth") if f.get("sec_rev_growth") is not None else f.get("revenue_growth")
    if g is not None:
        out["rev_g"] = g
    if f.get("sec_margin_now") is not None and f.get("sec_margin_prev") is not None:
        out["margin"] = f["sec_margin_now"] - f["sec_margin_prev"]
    elif f.get("margin_now") is not None and f.get("margin_prev") is not None:
        out["margin"] = f["margin_now"] - f["margin_prev"]
    if f.get("fwd_eps") and f.get("ttm_eps") and f["ttm_eps"] > 0:
        out["fwd_eps"] = f["fwd_eps"] / f["ttm_eps"] - 1
    if rs is not None:
        out["rs"] = rs
    return out

def set_strength_ref(funds: dict, prices: dict, tickers: list[str]):
    """Distribution of each fact across today's stocks, split by sign, for percentile strength."""
    vals: dict = {}
    for t in tickers:
        for k, x in stock_raw_facts(funds.get(t, {}), relative_strength(t, prices)).items():
            if x is not None and np.isfinite(x):
                vals.setdefault(k, {}).setdefault(1 if x > 0 else -1, []).append(abs(float(x)))
    STRENGTH_REF.clear()
    for k, d_ in vals.items():
        STRENGTH_REF[k] = {sg: np.sort(np.array(v)) for sg, v in d_.items()}

def regime_evidence(R: dict, flip: int = 1) -> list[dict]:
    """Liquidity inputs as evidence (they share one combined weight). v2 votes are graded: sign = direction, size = strength."""
    lines = [(lab, val, float(vote)) for _, lab, val, vote, _ in R["conditions"] if abs(float(vote)) >= 0.05]
    w = REGIME_WEIGHT / len(lines) if lines else 1.0
    return [ev(lab, val, (1 if g > 0 else -1) * flip, w, s=min(1.0, max(0.3, abs(g)))) for lab, val, g in lines]

def fundamental_evidence(f: dict) -> list[dict]:
    out = []
    if f.get("eps_now") and f.get("eps_90d"):
        rev = f["eps_now"] / f["eps_90d"] - 1
        out.append(ev("Next-year EPS estimate, change over 90 days", f"{rev:+.1%}", sgn(rev, 0.01), s=strength("eps_rev", rev)))
    if f.get("rec_now") is not None and f.get("rec_3m") is not None:      # Finnhub
        dr = f["rec_now"] - f["rec_3m"]
        out.append(ev(f"Analyst ratings trend, 3 months ({f.get('rec_n', '?')} analysts, Finnhub)", f"{dr:+.2f}", sgn(dr, 0.1), s=strength("rec", dr)))
    if f.get("sec_rev_growth") is not None:                                 # SEC filings beat Yahoo when available
        g = f["sec_rev_growth"]
        out.append(ev(f"Revenue growth, trailing 12m y/y (SEC filings to {f.get('sec_period', '')})", f"{g:+.0%}", 1 if g > 0.10 else (-1 if g < 0 else 0), s=strength("rev_g", g)))
    elif f.get("revenue_growth") is not None:
        g = f["revenue_growth"]
        out.append(ev("Revenue growth (latest quarter, y/y)", f"{g:+.0%}", 1 if g > 0.10 else (-1 if g < 0 else 0), s=strength("rev_g", g)))
    if f.get("sec_margin_now") is not None and f.get("sec_margin_prev") is not None:
        dm = f["sec_margin_now"] - f["sec_margin_prev"]
        out.append(ev("Operating margin, trailing 12m vs prior 12m (SEC filings)", f"{dm * 100:+.1f}pp", sgn(dm, 0.005), s=strength("margin", dm)))
    elif f.get("margin_now") is not None and f.get("margin_prev") is not None:
        dm = f["margin_now"] - f["margin_prev"]
        out.append(ev("Operating margin, last 4Q vs prior 4Q", f"{dm * 100:+.1f}pp", sgn(dm, 0.005), s=strength("margin", dm)))
    if f.get("fwd_eps") and f.get("ttm_eps") and f["ttm_eps"] > 0:
        fg = f["fwd_eps"] / f["ttm_eps"] - 1
        out.append(ev("Forward EPS vs trailing EPS", f"{fg:+.0%}", 1 if fg > 0.10 else (-1 if fg < 0 else 0), s=strength("fwd_eps", fg)))
    return [e for e in out if e["vote"] != 0]

def cot_evidence(cot: dict | None) -> list[dict]:
    """Crowding check: speculators' net position in the top/bottom 15% of 3 years counts against more of the same."""
    if not cot:
        return []
    p = cot["pct"]
    if p >= 0.85:
        return [ev(f"Positioning: speculators net long, {p:.0%} percentile of 3 years (CFTC {cot['date']}) — crowded", f"{cot['net']:+.0%} of OI", -1)]
    if p <= 0.15:
        return [ev(f"Positioning: speculators net short, {p:.0%} percentile of 3 years (CFTC {cot['date']}) — room to cover", f"{cot['net']:+.0%} of OI", 1)]
    return []

def macro_evidence(driver: str, R: dict, macro: dict, prices: dict, fund: dict | None, ticker: str) -> list[dict]:
    s = R["score"]
    reg_line = ev("Liquidity regime (6-input score)", f"{R['label']} {s:+.2f}", sgn(s, 0.19))
    hy_ok = R["d_hy"] is not None and ticker not in macro.get("_self_ref_hy", set())
    real_ok = R["d_real10"] is not None and ticker not in macro.get("_self_ref_real", set())
    E = []
    if driver in ("equity_cyc", "liquidity", "industrial"):
        E = regime_evidence(R)
    elif driver == "equity_def":
        E = regime_evidence(R, -1)                       # tight liquidity favours defensives
    elif driver == "stock":
        E = ([reg_line] if reg_line["vote"] else []) + fundamental_evidence(fund or {}) + insider_evidence((fund or {}).get("insider")) + sector_evidence(fund or {})
        rs = relative_strength(ticker, prices)
        if rs is not None:
            bname = "Hang Seng" if ticker.endswith(".HK") else "S&P 500"
            E.append(ev(f"Relative strength vs the {bname}, 3 months", f"{rs:+.1%}", 1 if rs > 0.05 else (-1 if rs < -0.05 else 0), s=strength("rs", rs)))
    elif driver in ("duration", "short_rates"):
        if R["d_ff"] is not None:
            E.append(ev("Fed funds rate, 6-month change", f"{R['d_ff']:+.2f}pp", -sgn(R["d_ff"], 0.05)))
        if R.get("priced") is not None:   # what the market already expects: 2y yield minus Fed funds
            pr = R["priced"]
            v = -1 if pr < -0.75 else (1 if pr > 0.25 else 0)
            what = f"{-pr:.2f}pp of cuts already priced" if pr < 0 else f"{pr:.2f}pp of hikes priced"
            E.append(ev("Already priced in: 2y yield minus Fed funds", what, v))
        if driver == "duration":
            if R["d_infl"] is not None:
                E.append(ev("CPI inflation, 6-month change", f"{R['d_infl']:+.1f}pp", -sgn(R["d_infl"], 0.1)))
            if hy_ok:
                E.append(ev("HY credit spreads, 3-month change (widening helps Treasuries)", f"{R['d_hy']:+.2f}pp", sgn(R["d_hy"], 0.05)))
    elif driver == "inflation":
        if R["d_infl"] is not None:
            E.append(ev("CPI inflation, 6-month change", f"{R['d_infl']:+.1f}pp", sgn(R["d_infl"], 0.1)))
        if real_ok:
            E.append(ev("10y real yield, 3-month change", f"{R['d_real10']:+.2f}pp", -sgn(R["d_real10"], 0.05)))
    elif driver == "credit":
        if hy_ok:
            E.append(ev("HY credit spreads, 3-month change", f"{R['d_hy']:+.2f}pp", -sgn(R["d_hy"], 0.05)))
        if reg_line["vote"]:
            E.append(reg_line)
    elif driver.startswith("fx_"):
        kind, ccy = driver.split(":")
        vote, txt = fx_differential(macro, ccy)
        if vote:
            E.append(ev(f"{ccy} minus USD 3m interest rate, 6-month change", txt.split("gap ")[-1].split(" over")[0], vote))
        if ccy in ("AUD", "NZD") and sgn(s, 0.19):
            E.append(ev(f"{ccy} is risk-sensitive; liquidity regime", f"{R['label']} {s:+.2f}", sgn(s, 0.19)))
        if ccy in ("JPY", "CHF") and sgn(s, 0.19):
            E.append(ev(f"{ccy} is a safe haven; liquidity regime", f"{R['label']} {s:+.2f}", -sgn(s, 0.19)))
        if kind == "fx_usdxxx":                         # pair quoted USD/XXX: flip
            E = [dict(e, vote=-e["vote"]) for e in E]
    elif driver == "usd_index":
        for c in ("EUR", "JPY", "GBP", "CAD", "CHF"):
            vote, txt = fx_differential(macro, c)
            if vote:
                E.append(ev(f"{c} minus USD 3m rate gap, 6-month change", txt.split("gap ")[-1].split(" over")[0], -vote))
    elif driver == "gold":
        if real_ok:
            E.append(ev("10y real yield, 3-month change", f"{R['d_real10']:+.2f}pp", -sgn(R["d_real10"], 0.05)))
        dx = prices.get("DX-Y.NYB")
        if dx is not None and len(dx) > 64:
            r = float(dx["Close"].iloc[-1] / dx["Close"].iloc[-64] - 1)
            E.append(ev("US Dollar Index, 3-month change", f"{r:+.1%}", -sgn(r, 0.01)))
    E = E + cot_evidence(macro.get("_cot", {}).get(ticker))   # positioning applies to every futures market
    return [e for e in E if e["vote"] != 0]

RS_DAYS = 63                       # relative strength window (trading days)

def relative_strength(t: str, prices: dict) -> float | None:
    """Stock's return minus its index's return over RS_DAYS (S&P 500 via SPY; Hang Seng for HK stocks)."""
    b = "^HSI" if t.endswith(".HK") else "SPY"
    if t not in prices or b not in prices:
        return None
    a_, b_ = prices[t]["Close"].dropna(), prices[b]["Close"].dropna()
    a_, b_ = a_.align(b_, join="inner")
    if len(a_) <= RS_DAYS:
        return None
    return float(a_.iloc[-1] / a_.iloc[-RS_DAYS - 1] - b_.iloc[-1] / b_.iloc[-RS_DAYS - 1])

EARN_LABELS = ("Next-year EPS", "Analyst ratings", "Revenue growth", "Operating margin", "Forward EPS")

def cap_earnings_group(E: list[dict]) -> list[dict]:
    """v2: the earnings facts mostly measure one thing (the business improving), so together they weigh at most EARN_GROUP_CAP."""
    g = [e for e in E if e["label"].startswith(EARN_LABELS)]
    tot = sum(e.get("w", 1.0) for e in g)
    if tot <= EARN_GROUP_CAP:
        return E
    k = EARN_GROUP_CAP / tot
    return [({**e, "w": e.get("w", 1.0) * k} if e["label"].startswith(EARN_LABELS) else e) for e in E]

def score_thesis(E: list[dict], driver: str):
    """Direction and conviction from evidence only (weighted: the liquidity inputs share one weight of 3).
    Each fact counts by its strength (0.3-1.0), so 100 needs 4 agreeing facts that are all very strong (5 for single stocks).
    Returns (dir, conviction, n_for, n_against, w_for)."""
    if not E:
        return 0, 0.0, 0, 0, 0.0
    if RULES == "v2":
        E = cap_earnings_group(E)
    W = sum(e.get("w", 1.0) for e in E)
    mv = sum(e["vote"] * e.get("w", 1.0) for e in E) / W
    d = sgn(mv, 0.2)
    if d == 0:
        return 0, 0.0, 0, 0, 0.0
    n_for = sum(e["vote"] == d for e in E)
    n_against = sum(e["vote"] == -d for e in E)
    w_for = sum(e.get("w", 1.0) for e in E if e["vote"] == d)                                   # how many facts agree
    f_for = sum(e.get("w", 1.0) * e.get("s", 1.0) for e in E if e["vote"] == d)                # ... and how strongly
    f_against = sum(e.get("w", 1.0) * e.get("s", 1.0) for e in E if e["vote"] == -d)
    floor = 5 if driver == "stock" else 4                 # stocks have more possible facts: full conviction needs 5
    conv = 100 * max(0.0, f_for - 0.5 * f_against) / max(W, floor)
    if driver == "equity_def":
        conv *= 0.6                                       # 'defensives hold up' is a relative, weaker claim
    return d, round(min(conv, 100), 0), n_for, n_against, round(w_for, 2)

# ============================================================================ price = timing, not conviction
def price_frame(d: pd.DataFrame) -> dict:
    c = d["Close"]
    tr = pd.concat([d["High"] - d["Low"], (d["High"] - c.shift()).abs(), (d["Low"] - c.shift()).abs()], axis=1).max(axis=1)
    return {"c": c, "ma50": c.rolling(50).mean(), "ma200": c.rolling(200).mean(), "atr": float(tr.iloc[-20:].mean()),
            "hi52": float(d["High"].iloc[-252:].max()), "lo52": float(d["Low"].iloc[-252:].min()),
            "r3": float(c.iloc[-1] / c.iloc[-64] - 1) if len(c) > 64 else 0.0,
            "r12": float(c.iloc[-1] / c.iloc[-253] - 1) if len(c) > 253 else None}

def timing(pf: dict, d: int) -> dict:
    """Where is price relative to the thesis direction d (+1 long / -1 short)?"""
    c, ma50, ma200, atr = pf["c"], pf["ma50"], pf["ma200"], pf["atr"]
    p, m50 = float(c.iloc[-1]), float(ma50.iloc[-1])
    m200 = float(ma200.iloc[-1]) if not np.isnan(ma200.iloc[-1]) else m50
    s200 = sgn((p - m200) * d)
    out = {"price": p, "ma50": m50, "ma200": m200, "atr": atr}
    # 50-day confirmation with a buffer: a cross counts only on a close at least CROSS_BUFFER x ATR beyond the average,
    # and it is only undone by a close that far back on the other side (so chop around the line doesn't reset the clock)
    b = CROSS_BUFFER * atr if atr else 0.0
    rel = ((c - ma50) * d).dropna()
    below = rel[rel < -b]
    after = rel[rel.index > below.index[-1]] if len(below) else rel
    beyond = after[after > b]
    confirmed = len(beyond) > 0 and float(rel.iloc[-1]) > -b
    s50 = 1 if confirmed else (-1 if float(rel.iloc[-1]) < 0 else 0)
    cross = beyond.iloc[:1]
    if s50 > 0 and s200 > 0:
        t_date = cross.index[0] if len(cross) else rel.index[0]
        n_days = int((rel.index > t_date).sum())
        move = d * (p / float(c.loc[t_date]) - 1)
        ext = d * (p - m50) / atr if atr else 0
        if ext > 3:
            state = "STRETCHED"
        elif n_days <= 15 and ext <= 2.5:
            state = "FRESH"
        elif n_days > 60:
            state = "MATURE"
        else:
            state = "CONFIRMED"
        out.update(state=state, trigger_date=t_date, days_since=n_days, move_since=move, ext=ext)
        if state == "FRESH":
            when = "today" if n_days == 0 else f"{n_days} trading day{'s' if n_days != 1 else ''} ago"
            out["timing"] = (f"Price confirmed {when} ({t_date:%d %b}, crossed its 50-day average). "
                             f"{move:+.1%} since. Early in the move.")
        elif state == "CONFIRMED":
            out["timing"] = f"Confirmed since {t_date:%d %b} ({n_days} trading days). Already {move:+.1%} in the idea's direction."
        elif state == "MATURE":
            out["timing"] = (f"Mature move: confirmed since {t_date:%d %b} ({n_days} trading days, about {n_days / 21:.0f} months) "
                             f"and already {move:+.1%}. Much of it has happened. Hold if you're in; a new entry has less room.")
        else:
            out["timing"] = (f"Confirmed since {t_date:%d %b}, already {move:+.1%}, now {ext:.1f}× ATR past the 50-day average. "
                             f"Chasing risk: better entry nearer {fmt_price(m50)}.")
        if state == "STRETCHED":
            entry = m50
        else:
            entry = p
        stop = min(m50 - atr, entry - 1.5 * atr) if d > 0 else max(m50 + atr, entry + 1.5 * atr)
    elif float(rel.iloc[-1]) < 0 and s200 < 0:
        out.update(state="CONTRADICTED", timing="Price is moving against the thesis (on the wrong side of both the 50- and 200-day averages). The market disagrees.")
        entry, stop = p, p - d * 2 * atr
    else:
        level = (m50 + d * b) if s50 <= 0 else m200       # 50-day trigger includes the buffer
        dist = level / p - 1
        out.update(state="EARLY", trigger_level=level,
                   timing=(f"Thesis is in place, price is not yet. Trigger: daily close {'above' if d > 0 else 'below'} "
                           f"{fmt_price(level)} ({'50-day average plus a ' + str(CROSS_BUFFER) + ' ATR buffer' if s50 <= 0 else '200-day average'}, {dist:+.1%} from here)."))
        entry, stop = level, level - d * 2 * atr
    risk = abs(entry - stop) / entry if entry else None
    ext_target = pf["hi52"] if d > 0 else pf["lo52"]
    room = d * (ext_target / entry - 1) if entry else None
    at_extreme = room is not None and room < 0.02                # at / beyond the 52-week extreme: no resistance left
    out.update(entry=entry, stop=stop, risk_pct=risk, at_extreme=bool(at_extreme), hi52=pf["hi52"], lo52=pf["lo52"],
               size=(RISK_PER_IDEA / risk) if risk else None,
               room_to_extreme=room, r_multiple=(room / risk) if (risk and room and room > 0) else None)
    return out

# ============================================================================ idea assembly
STATE_ORDER = {"FRESH": 0, "CONFIRMED": 1, "MATURE": 2, "STRETCHED": 3, "EARLY": 4, "CONTRADICTED": 5}

def build_ideas(prices, macro, funds, R, extra: list | None = None):
    rows, sparks = [], {}
    core = {u[0] for u in UNIVERSE}
    set_strength_ref(funds, prices, [u[0] for u in UNIVERSE + (extra or []) if u[3] == "stock"])
    if not SECTOR_STATE:
        build_sectors(prices)
    spy_ = prices.get("SPY")
    for t, name, cls, driver, bmk in UNIVERSE + (extra or []):
        d_ = prices.get(t)
        if d_ is None or len(d_) < 210:
            continue
        pf = price_frame(d_)
        E = macro_evidence(driver, R, macro, prices, funds.get(t), t)
        d, conv, n_for, n_against, w_for = score_thesis(E, driver)
        f_ = funds.get(t, {}) if cls == "Stocks" else {}
        mcap = f_.get("mcap") or ((f_["shares"] * float(pf["c"].iloc[-1])) if f_.get("shares") else None)
        base = {"ticker": t, "name": name, "asset_class": cls, "price": float(pf["c"].iloc[-1]), "atr": pf["atr"], "scan": t not in core,
                "sector": f_.get("sector"), "industry": f_.get("industry"), "mcap": mcap,
                "short_float": f_.get("short_float"), "fwd_pe": f_.get("fwd_pe"), "target_mean": f_.get("target_mean"),
                "target_high": f_.get("target_high"), "target_low": f_.get("target_low"), "fwd_eps": f_.get("fwd_eps"),
                "rv": realized_vol(pf["c"], 60),
                "n_analysts": f_.get("n_analysts"), "beta": f_.get("beta"),
                "dollar_vol": dollar_volume(d_) if "Volume" in d_ else np.nan,
                "r3": pf["r3"], "r12": pf["r12"]}
        if d == 0 and t not in core:
            continue                                     # scanned stocks only show up when they have a thesis
        if d == 0:
            # no thesis: flag strong unexplained moves only
            tm_up, tm_dn = timing(pf, 1), timing(pf, -1)
            strong = (tm_up["state"] in ("FRESH", "CONFIRMED", "MATURE", "STRETCHED") or tm_dn["state"] in ("FRESH", "CONFIRMED", "MATURE", "STRETCHED")) and abs(pf["r3"]) > 0.10
            rows.append({**base, "direction": "—", "conviction": 0, "n_for": 0, "n_against": 0, "w_for": 0.0,
                         "state": "UNEXPLAINED" if strong else "NO THESIS", "timing": "", "evidence": json.dumps(E)})
            continue
        tm = timing(pf, d)
        tags = setup_tags(d_, spy_, d) if cls in ("Stocks", "Equities") else []
        R_ = abs(tm["entry"] - tm["stop"]) if tm.get("entry") and tm.get("stop") else None
        sup = [f"{e['label']} {e['value']}" for e in E if e["vote"] == d]
        con = [f"{e['label']} {e['value']}" for e in E if e["vote"] == -d]
        rows.append({**base, "direction": "LONG" if d > 0 else "SHORT", "conviction": conv,
                     "n_for": n_for, "n_against": n_against, "w_for": w_for, "state": tm["state"], "timing": tm["timing"],
                     "entry": tm["entry"], "stop": tm["stop"], "risk_pct": tm["risk_pct"], "size": tm["size"],
                     "room_to_extreme": tm["room_to_extreme"], "r_multiple": tm["r_multiple"], "at_extreme": tm.get("at_extreme", False),
                     "trigger_date": str(tm.get("trigger_date", ""))[:10], "days_since": tm.get("days_since"),
                     "move_since": tm.get("move_since"), "trigger_level": tm.get("trigger_level"),
                     "tags": "|".join(tags), "ext_atr": tm.get("ext"),
                     "hi52": tm.get("hi52"), "lo52": tm.get("lo52"),
                     "supporting": " | ".join(sup), "against": " | ".join(con), "evidence": json.dumps(E)})
        sparks[t] = {"c": pf["c"].iloc[-252:], "ma50": pf["ma50"].iloc[-252:], "stop": tm["stop"],
                     "trigger": tm.get("trigger_date"), "level": tm.get("trigger_level")}
    df = pd.DataFrame(rows)
    if df.empty:
        return df, sparks
    apply_upside(df)
    qualifies = (df.conviction >= 40) & (df.w_for >= 2) & (df.n_for > df.n_against)   # 2+ independent facts
    df["qualifies"] = qualifies
    tr = df.apply(tradability, axis=1)
    df["tradable"], df["trade_flags"] = [x[0] for x in tr], [x[1] for x in tr]
    df["earn_days"] = df.ticker.map(lambda t: (EARNINGS_DATES[t] - dt.date.today()).days if t in EARNINGS_DATES else np.nan)
    add_fit_and_ev(df, R)
    if RULES == "v2":
        ok_ = qualifies & (df.regime_fit != "against")
        fresh_ok = (df.state == "FRESH") & (pd.to_numeric(df.days_since, errors="coerce").fillna(0) >= 5)
        best = build_book(df[ok_ & ((df.state == "CONFIRMED") | fresh_ok)], prices, TOP_N[R["label"]], new_only=True)
        df["best_idea"] = df.ticker.isin(best)
        nxt = build_book(df[ok_ & (df.state == "EARLY")], prices, 4, cap_class=False, exclude=set(best))
    else:
        best = build_book(df[qualifies & df.state.isin(["FRESH", "CONFIRMED"])], prices, TOP_N[R["label"]], new_only=True)
        df["best_idea"] = df.ticker.isin(best)
        nxt = build_book(df[qualifies & (df.state == "EARLY")], prices, 4, cap_class=False, exclude=set(best))
    df["next_up"] = df.ticker.isin(nxt)
    # strongest ideas that go against the regime (shown separately, never forced into the book)
    side_against = "LONG" if R["label"] == "OFF" else ("SHORT" if R["label"] == "ON" else None)
    ag = df[qualifies & df.tradable & df.state.isin(["FRESH", "CONFIRMED"]) & (df.direction == side_against) & (df.conviction >= 65)
            & ~df.best_idea].sort_values("conviction", ascending=False).head(3).ticker if side_against else []
    df["against_regime"] = df.ticker.isin(list(ag))
    return df, sparks

def changes_vs_previous(df: pd.DataFrame, prev_path: str, prices: dict | None = None):
    """Tag each idea NEW / TRIGGERED / UPGRADED / DOWNGRADED and list exits (incl. ideas that vanished)."""
    df["change"] = ""
    if not os.path.exists(prev_path):
        return df, pd.DataFrame(), False
    prev = pd.read_csv(prev_path)
    if "state" not in prev.columns:                       # file from an older version of this script
        return df, pd.DataFrame(), False
    prev = prev.set_index("ticker")
    exits = []
    for i, r in df.iterrows():
        if r.direction == "—" or not r.get("qualifies", False):
            continue
        if r.ticker not in prev.index or prev.loc[r.ticker, "direction"] != r.direction or not bool(prev.loc[r.ticker, "qualifies"]):
            df.at[i, "change"] = "NEW"
        elif pd.notna(prev.loc[r.ticker, "stop"]) and r.state in ("FRESH", "CONFIRMED", "MATURE", "STRETCHED") and (
                (r.direction == "LONG" and r.price <= prev.loc[r.ticker, "stop"]) or (r.direction == "SHORT" and r.price >= prev.loc[r.ticker, "stop"])):
            df.at[i, "change"] = "NEW"            # old stop was hit, but a fresh signal re-qualified it with a new stop
        elif prev.loc[r.ticker, "state"] in ("EARLY", "CONTRADICTED") and r.state in ("FRESH", "CONFIRMED"):
            df.at[i, "change"] = "TRIGGERED"
        elif r.conviction - prev.loc[r.ticker, "conviction"] >= 10:
            df.at[i, "change"] = "UPGRADED"
        elif prev.loc[r.ticker, "conviction"] - r.conviction >= 10:
            df.at[i, "change"] = "DOWNGRADED"
    cur = df.set_index("ticker")
    for t, p in prev.iterrows():
        if not bool(p.get("qualifies", False)) or p.state not in ("FRESH", "CONFIRMED", "MATURE", "STRETCHED"):
            continue
        if t not in cur.index:                        # vanished: delisted / acquired, or dropped out of the scan shortlist
            if not (str(p.get("best_idea")).lower() == "true" or str(p.get("next_up")).lower() == "true"):
                continue                              # only warn about ideas you might actually be holding
            d_ = (prices or {}).get(t)
            if d_ is not None and len(d_):
                pn = float(d_["Close"].iloc[-1])
                hit = pd.notna(p.get("stop")) and (pn <= p.stop if p.direction == "LONG" else pn >= p.stop)
                why = (f"stop {fmt_price(p.stop)} hit; " if hit else "") + "dropped out of today's scan (no longer passes the trend or evidence checks)"
            else:
                pn, why = np.nan, "no price data today: delisted, acquired or ticker changed - check the news"
            exits.append({"ticker": t, "name": p["name"], "was": p.direction, "price_then": p.price, "price_now": pn, "reason": why})
            continue
        c = cur.loc[t]
        still_active = bool(c.get("qualifies", False)) and c.direction == p.direction and c.state in ("FRESH", "CONFIRMED", "MATURE", "STRETCHED")
        if still_active:
            continue            # still a live idea (if its old stop was hit, it re-qualified with a new signal and stop)
        reasons = []
        if c.direction != p.direction or not bool(c.get("qualifies", False)):
            reasons.append("thesis weakened or flipped")
        if c.state not in ("FRESH", "CONFIRMED", "MATURE", "STRETCHED") and c.direction == p.direction:
            reasons.append("price no longer confirms")
        if pd.notna(p.get("stop")):
            hit = c.price <= p.stop if p.direction == "LONG" else c.price >= p.stop
            if hit:
                reasons.insert(0, f"stop {fmt_price(p.stop)} hit")
        if reasons:
            exits.append({"ticker": t, "name": p["name"], "was": p.direction, "price_then": p.price,
                          "price_now": c.price, "reason": "; ".join(reasons)})
    return df, pd.DataFrame(exits), True

# ============================================================================ events, independent bets, scorecard
# Official dates: FOMC from federalreserve.gov (2027 schedule revised 12 Nov 2026), CPI from bls.gov.
# UPDATE THIS LIST EACH YEAR. Past dates are ignored automatically.
EVENTS = [
    ("2026-12-09", "FOMC decision"), ("2027-01-27", "FOMC decision"), ("2027-03-17", "FOMC decision"),
    ("2027-04-28", "FOMC decision"), ("2027-06-09", "FOMC decision"), ("2027-07-28", "FOMC decision"),
    ("2027-09-15", "FOMC decision"), ("2027-10-27", "FOMC meeting (strategy only, no decision)"),
    ("2027-12-08", "FOMC decision"),
    ("2026-12-10", "US CPI (Nov)"), ("2027-01-13", "US CPI (Dec)"), ("2027-02-11", "US CPI (Jan)"),
    ("2027-03-10", "US CPI (Feb)"), ("2027-04-13", "US CPI (Mar)"), ("2027-05-12", "US CPI (Apr)"),
    ("2027-06-10", "US CPI (May)"), ("2027-07-14", "US CPI (Jun)"), ("2027-08-11", "US CPI (Jul)"),
    ("2027-09-14", "US CPI (Aug)"), ("2027-10-14", "US CPI (Sep)"), ("2027-11-10", "US CPI (Oct)"),
    ("2027-12-10", "US CPI (Nov)"),
]
EVENT_WINDOW = 10   # calendar days: an event this close is flagged as event risk on every idea

def upcoming_events(today: dt.date | None = None, n: int = 4) -> list[tuple[dt.date, str, int]]:
    today = today or dt.date.today()
    ev_ = sorted((dt.date.fromisoformat(d), name) for d, name in EVENTS)
    return [(d, name, (d - today).days) for d, name in ev_ if d >= today][:n]

def independent_bets(df: pd.DataFrame, prices: dict, threshold: float = 0.6) -> list[list[str]]:
    """Group best ideas whose direction-adjusted daily returns (last 6 months) move together."""
    best = df[df.best_idea]
    rets = {}
    for _, r in best.iterrows():
        p = prices.get(r.ticker)
        if p is not None:
            d = 1 if r.direction == "LONG" else -1
            rets[r.ticker] = d * p["Close"].pct_change().iloc[-126:]
    if len(rets) < 2:
        return [[t] for t in rets]
    C = pd.DataFrame(rets).dropna(how="all").corr()
    groups, seen = [], set()
    for t in best.sort_values("conviction", ascending=False).ticker:
        if t in seen or t not in C:
            continue
        g = [t] + [u for u in C.columns if u != t and u not in seen and C.loc[t, u] >= threshold]
        seen.update(g); groups.append(g)
    return groups

def update_log_and_scorecard(df: pd.DataFrame, prices: dict, out: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Log each idea once (when it first qualifies; again only after 30 days), then score every logged
    idea at 5 / 21 / 63 trading days: return in the idea's direction, and whether the stop was hit first."""
    path = dpath(out, "idea_log.csv")
    log = pd.read_csv(path, parse_dates=["logged"]) if os.path.exists(path) else pd.DataFrame(
        columns=["logged", "ticker", "name", "asset_class", "direction", "state", "conviction", "price", "stop"])
    for c_ in ("tags", "score_v", "last_px", "last_date", "grade"):
        if c_ not in log.columns: log[c_] = np.nan
    log["last_px"] = pd.to_numeric(log["last_px"], errors="coerce").astype(float)
    log["last_date"] = log["last_date"].astype(object)
    log["tags"] = log["tags"].astype(object); log["grade"] = log["grade"].astype(object)
    today = pd.Timestamp(dt.date.today())
    new = []
    for _, r in df[df.qualifies].iterrows():
        recent = log[(log.ticker == r.ticker) & (log.direction == r.direction)]
        if len(recent) and (today - pd.to_datetime(recent.logged).max()).days < 30:
            continue
        new.append({"logged": today, "ticker": r.ticker, "name": r["name"], "asset_class": r.asset_class,
                    "direction": r.direction, "state": r.state, "conviction": r.conviction,
                    "price": r.price, "stop": r.stop, "tags": r.get("tags", ""), "score_v": 2, "last_px": float(r.price), "last_date": today.strftime("%Y-%m-%d"),
                    "grade": r.get("grade", "") if isinstance(r.get("grade"), str) else ""})
    if new:
        log = pd.concat([log, pd.DataFrame(new)], ignore_index=True)
    for i_, L in log.iterrows():                       # remember the last price we saw (scores delisted names honestly)
        p = prices.get(L.ticker)
        if p is not None and len(p):
            log.at[i_, "last_px"] = float(p["Close"].iloc[-1]); log.at[i_, "last_date"] = str(pd.Timestamp(p.index[-1]).date())
    log.to_csv(path, index=False)
    # score
    rows = []
    for _, L in log.iterrows():
        p = prices.get(L.ticker)
        d = 1 if L.direction == "LONG" else -1
        rec = {"state": L.state, "conviction": float(L.conviction), "asset_class": L.asset_class,
               "tags": L.get("tags") if isinstance(L.get("tags"), str) else "", "v2": L.get("score_v") == 2,
               "grade": L.get("grade") if isinstance(L.get("grade"), str) else ""}
        if p is None:                                  # no data now: delisted / acquired. Score at the last price we saw.
            if pd.isna(L.get("last_px")):
                continue
            held = np.busday_count(pd.Timestamp(L.logged).date(), dt.date.today())
            for h in (5, 21, 63):
                if held >= h:
                    rec[f"r{h}"] = d * (float(L.last_px) / float(L.price) - 1); rec[f"s{h}"] = False
            rec["delisted"] = True
            rows.append(rec)
            continue
        after = p[p.index.normalize() > pd.Timestamp(L.logged)]
        for h in (5, 21, 63):
            if len(after) >= h:
                path_ = after.iloc[:h]
                hit_stop = bool((path_["Low"] <= L.stop).any()) if d > 0 else bool((path_["High"] >= L.stop).any())
                rec[f"r{h}"] = d * (float(path_["Close"].iloc[-1]) / float(L.price) - 1)
                rec[f"s{h}"] = hit_stop
        rows.append(rec)
    S = pd.DataFrame(rows)
    if S.empty or not any(c.startswith("r") and c[1:].isdigit() for c in S.columns):
        E_ = pd.DataFrame(); E_.attrs["verdict"] = conviction_verdict(S if not S.empty else pd.DataFrame())
        return log, E_
    S["band"] = pd.cut(S.conviction, [0, 59.9, 79.9, 100], labels=["40–59", "60–79", "80–100"])
    out_rows = []
    tag_groups = [(f"Setup: {TAGS[k][0]}", S[S.tags.str.contains(k, na=False)]) for k in TAGS] + [("Setup: no tags", S[S.tags.fillna("") == ""])]
    if "grade" in S:
        tag_groups += [(f"Pitch grade {g}", S[S.grade == g]) for g in ("A", "B", "C")]
    for label, grp in [("All ideas", S)] + [(f"State: {k}", g) for k, g in S.groupby("state")] + \
                      [(f"Conviction {k}", g) for k, g in S.groupby("band", observed=True)] + [(l_, g_) for l_, g_ in tag_groups if len(g_)]:
        row = {"group": label}
        for h in (5, 21, 63):
            if f"r{h}" in grp and grp[f"r{h}"].notna().any():
                g = grp[grp[f"r{h}"].notna()]
                row[f"n{h}"] = len(g); row[f"hit{h}"] = float((g[f"r{h}"] > 0).mean())
                row[f"avg{h}"] = float(g[f"r{h}"].mean()); row[f"stop{h}"] = float(g[f"s{h}"].mean())
        if len(row) > 1:                      # skip groups with nothing scored yet
            out_rows.append(row)
    SC = pd.DataFrame(out_rows)
    SC.attrs["verdict"] = conviction_verdict(S)
    SC.attrs["delisted"] = int(S.get("delisted", pd.Series(dtype=bool)).fillna(False).sum()) if "delisted" in S else 0
    return log, SC

def conviction_verdict(S: pd.DataFrame, need: int = 20) -> str:
    """Does a higher conviction score lead to better results? Graded scores only (logged from v2 onward)."""
    G = S[S.get("v2", False) == True] if "v2" in S else S.iloc[0:0]
    for h in (21, 5):
        if f"r{h}" not in G: continue
        g = G[G[f"r{h}"].notna()]
        hi, lo = g[g.conviction >= 60], g[g.conviction < 60]
        if len(hi) >= need and len(lo) >= need:
            dh, dl = hi[f"r{h}"].mean(), lo[f"r{h}"].mean()
            wh, wl = (hi[f"r{h}"] > 0).mean(), (lo[f"r{h}"] > 0).mean()
            horizon = "1 month" if h == 21 else "1 week"
            if dh > dl + 0.005 and wh >= wl:
                return f"YES so far: after {horizon}, ideas scored 60+ averaged {dh:+.1%} ({wh:.0%} right) vs {dl:+.1%} ({wl:.0%}) for 40-59 ({len(hi)} vs {len(lo)} ideas)."
            return f"NOT YET: after {horizon}, ideas scored 60+ averaged {dh:+.1%} ({wh:.0%} right) vs {dl:+.1%} ({wl:.0%}) for 40-59. Higher scores aren't paying off ({len(hi)} vs {len(lo)} ideas)."
    n = int(G["r5"].notna().sum()) if "r5" in G else 0
    return f"NOT ENOUGH DATA YET: {n} graded ideas scored so far; the verdict needs {need}+ in both the 60+ and 40-59 groups (usually 1-2 months of daily runs)."

# ============================================================================ report

# ============================================================================ options plan
# Options are only listed on US underlyings. Futures, FX and indices use a liquid US ETF instead.
# (proxy, sign): sign -1 means the ETF moves opposite to the idea's instrument (e.g. FXY vs USD/JPY).
OPTION_PROXY = {
    "GC=F": ("GLD", 1), "SI=F": ("SLV", 1), "CL=F": ("USO", 1), "BZ=F": ("BNO", 1), "NG=F": ("UNG", 1),
    "HG=F": ("CPER", 1), "ZC=F": ("CORN", 1), "ZW=F": ("WEAT", 1), "ZS=F": ("SOYB", 1),
    "BTC-USD": ("IBIT", 1), "DX-Y.NYB": ("UUP", 1),
    "EURUSD=X": ("FXE", 1), "GBPUSD=X": ("FXB", 1), "AUDUSD=X": ("FXA", 1),
    "USDJPY=X": ("FXY", -1), "USDCHF=X": ("FXF", -1), "USDCAD=X": ("FXC", -1),
    "^HSI": ("EWH", 1),
}
OPT_DTE = {"debit": 90, "credit": 45}      # target days to expiry by structure type
OPT_MIN_OI, OPT_MAX_SPREAD = 100, 0.12     # liquidity: open interest per leg, bid-ask as share of mid

def option_underlying(t: str):
    if t in OPTION_PROXY:
        return OPTION_PROXY[t]
    if t.endswith(".HK") or "=" in t or t.startswith("^") or "-" in t and t != "BRK-B":
        return None
    return (t, 1)

def _ncdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))

def bs(S, K, T, r, v, call=True):
    """Black-Scholes price and delta."""
    if T <= 0 or v <= 0:
        intr = max(0.0, (S - K) if call else (K - S))
        return intr, (1.0 if call and S > K else -1.0 if not call and K > S else 0.0)
    d1 = (math.log(S / K) + (r + v * v / 2) * T) / (v * math.sqrt(T)); d2 = d1 - v * math.sqrt(T)
    if call:
        return S * _ncdf(d1) - K * math.exp(-r * T) * _ncdf(d2), _ncdf(d1)
    return K * math.exp(-r * T) * _ncdf(-d2) - S * _ncdf(-d1), _ncdf(d1) - 1

def prob_beyond(S, K, T, v, up=True):
    """Market-implied chance the price finishes beyond K (lognormal, zero drift)."""
    if T <= 0 or v <= 0: return None
    z = (math.log(K / S) + v * v * T / 2) / (v * math.sqrt(T))
    return 1 - _ncdf(z) if up else _ncdf(z)

def realized_vol(c: pd.Series, n: int) -> float | None:
    r = np.log(c).diff().dropna().tail(n)
    return float(r.std() * math.sqrt(252)) if len(r) >= n * 0.8 else None

def load_option_chains(unders: list[str], out_dir: str) -> dict:
    """{underlying: {'spot', 'closes', 'expiries': {date: (calls_df, puts_df)}}} from Yahoo (live)."""
    yf = _setup_yfinance(out_dir)
    out = {}
    for u in unders:
        try:
            tk = yf.Ticker(u)
            hist = tk.history(period="1y", auto_adjust=False)["Close"].dropna()
            exps = list(tk.options)
            if hist.empty or not exps:
                continue
            today = dt.date.today()
            want = {k: min(exps, key=lambda e: abs((dt.date.fromisoformat(e) - today).days - dte)) for k, dte in OPT_DTE.items()}
            chains = {}
            for e in set(want.values()):
                oc = tk.option_chain(e)
                chains[e] = (oc.calls, oc.puts); time.sleep(0.3)
            out[u] = {"spot": float(hist.iloc[-1]), "closes": hist, "expiries": chains, "pick": want}
        except Exception as ex:
            print(f"  ! options for {u} unavailable ({ex.__class__.__name__})")
        time.sleep(0.3)
    print(f"  option chains loaded for {len(out)}/{len(unders)} underlyings")
    return out

def demo_option_chains(unders: list[str], prices: dict, seed: int = 11) -> dict:
    """Synthetic Black-Scholes chains built from the (synthetic) price history, for --demo."""
    rng = np.random.default_rng(seed); out = {}
    for u in unders:
        if u not in prices: continue
        c = prices[u]["Close"]; S = float(c.iloc[-1]); rv = realized_vol(c, 60) or 0.3
        step = 10 ** math.floor(math.log10(S * 0.025)) * (2.5 if S * 0.025 / 10 ** math.floor(math.log10(S * 0.025)) >= 2.5 else 1)
        chains, pick = {}, {}
        for k, dte in OPT_DTE.items():
            e = (dt.date.today() + dt.timedelta(days=dte + int(rng.integers(-3, 4)))).isoformat(); pick[k] = e
            T, base = dte / 365, rv * rng.uniform(0.8, 1.5)
            Ks = np.arange(math.floor(S * 0.6 / step) * step, S * 1.4, step)
            mk = lambda call: pd.DataFrame([{"strike": K, "impliedVolatility": (v := base * (1 + 0.15 * abs(math.log(K / S)) - (0.05 * math.log(K / S)))),
                                             "mid": (m := bs(S, K, T, 0.04, v, call)[0]),
                                             "bid": round(max(0.01, m * 0.97), 2), "ask": round(m * 1.03 + 0.01, 2),
                                             "openInterest": int(rng.integers(50, 5000))} for K in Ks])
            chains[e] = (mk(True), mk(False))
        out[u] = {"spot": S, "closes": c, "expiries": chains, "pick": pick}
    return out

def _num(x) -> float:
    try:
        x = float(x)
        return 0.0 if math.isnan(x) else x
    except (TypeError, ValueError):
        return 0.0

def implied_vol(price, S, K, T, r, call):
    """Solve Black-Scholes for vol by bisection (used when Yahoo's IV is missing or junk)."""
    if price <= 0 or T <= 0: return 0.0
    lo, hi = 0.01, 4.0
    if price <= bs(S, K, T, r, lo, call)[0] or price >= bs(S, K, T, r, hi, call)[0]: return 0.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if bs(S, K, T, r, mid, call)[0] < price else (lo, mid)
    return (lo + hi) / 2

def clean_chain(df: pd.DataFrame, S, T, r, call) -> pd.DataFrame:
    """Add mid and a usable iv column; drop strikes with no price."""
    if df is None or df.empty: return pd.DataFrame(columns=["strike", "mid", "iv", "bid", "ask", "oi"])
    out = []
    for _, x in df.iterrows():
        bid, ask, lastp = _num(x.get("bid")), _num(x.get("ask")), _num(x.get("lastPrice"))
        mid = (bid + ask) / 2 if bid > 0 and ask > 0 else _num(x.get("mid")) or lastp
        if mid <= 0: continue
        K = _num(x.get("strike"))
        iv = implied_vol(mid, S, K, T, r, call)          # from the price itself: Yahoo's own IV is often stale off-hours
        if iv <= 0:
            y = _num(x.get("impliedVolatility")); iv = y if 0.03 < y < 3 else 0.0
        out.append({"strike": K, "mid": mid, "iv": iv, "bid": bid, "ask": ask, "oi": int(_num(x.get("openInterest")))})
    return pd.DataFrame(out)

def _leg(df: pd.DataFrame, K: float) -> dict | None:
    if df is None or df.empty or K is None: return None
    row = df.loc[(df.strike - K).abs().idxmin()]
    mid, bid, ask = row.mid, row.bid, row.ask
    return {"K": float(row.strike), "mid": float(mid), "bid": bid, "ask": ask, "iv": float(row.iv),
            "oi": int(row.oi), "spread": (ask - bid) / mid if mid > 0 and ask > 0 and bid > 0 else None}

def _strike_for_delta(df, S, T, r, want, call, iv_atm):
    """Strike nearest the wanted delta, using one at-the-money vol so a single bad quote can't skew the pick."""
    best, bd = None, 9
    for _, x in df.iterrows():
        K = float(x.strike)
        if not 0.6 * S <= K <= 1.6 * S: continue
        dl = abs(bs(S, K, T, r, iv_atm, call)[1])
        if abs(dl - want) < bd: best, bd = float(x.strike), abs(dl - want)
    return best

def _credit_spread(ch, S, d, call, stop_u, r_free, iv):
    """Bull put / bear call spread ~45 days out, short strike at the stop. Returns a tuple, or a reason (str)."""
    e = ch["pick"]["credit"]; calls, puts = ch["expiries"][e]
    T = max((dt.date.fromisoformat(e) - dt.date.today()).days, 1) / 365
    side = clean_chain(puts if call else calls, S, T, r_free, not call)
    if side.empty:
        return "No usable strikes for a credit spread."
    short = _leg(side, stop_u if stop_u else S * (1 - d * 0.05))
    strikes = sorted(side.strike.unique()); i = strikes.index(short["K"])
    # aim for a spread about 5% of the price wide, at least one strike
    far = [k for k in strikes if (k < short["K"] if call else k > short["K"])]
    if not far:
        return "The credit spread can't be built from the listed strikes."
    target_w = 0.05 * S
    long_K = min(far, key=lambda k: abs(abs(short["K"] - k) - target_w))
    long_ = _leg(side, long_K)
    credit = short["mid"] - long_["mid"]; width = abs(short["K"] - long_["K"])
    if credit <= 0.15 * width:
        return "The credit is too small for the risk at these strikes."
    kind = "Bull put spread" if call else "Bear call spread"
    legs = [("Sell", short, "put" if call else "call"), ("Buy", long_, "put" if call else "call")]
    be = short["K"] - credit if call else short["K"] + credit
    why = ("Options are expensive (implied vol well above realised), so sell premium instead of buying it. "
           "The short strike sits at your stop: you keep the credit if the thesis level holds.")
    return kind, legs, (width - credit) * 100, credit * 100, be, prob_beyond(S, be, T, iv, up=call), why, e

def option_plan(r, chains: dict, r_free: float, earn: dt.date | None, events: list) -> dict | None:
    """Pick an options structure for one idea. Returns a dict for the report, or a reason why not."""
    und = option_underlying(r.ticker)
    if und is None:
        return {"none": "No listed US options for this market (Hong Kong stocks and some futures). Use the underlying."}
    u, sign = und
    ch = chains.get(u)
    if not ch:
        return {"none": f"Option chain for {u} unavailable today."}
    d_idea = 1 if r.direction == "LONG" else -1
    d = d_idea * sign                                   # direction on the option underlying
    S = ch["spot"]
    conv = lambda x: None if x is None or pd.isna(x) else (S * x / r.price if sign > 0 else S * r.price / x)   # map a level on the idea's instrument to the ETF
    stop_u, entry_u = conv(r.stop), conv(r.entry)
    room = r.get("room_to_extreme"); risk = r.get("risk_pct")
    move = room if (room and room > 0) else 3 * (risk or 0.05)                   # target: the idea's base upside
    target_u = (entry_u or S) * (1 + d * move)
    rv = np.nanmean([x for x in (realized_vol(ch["closes"], 20), realized_vol(ch["closes"], 60)) if x]) if len(ch["closes"]) > 30 else None
    e_debit = ch["pick"]["debit"]; calls, puts = ch["expiries"][e_debit]
    T = max((dt.date.fromisoformat(e_debit) - dt.date.today()).days, 1) / 365
    calls, puts = clean_chain(calls, S, T, r_free, True), clean_chain(puts, S, T, r_free, False)
    atm = [l for l in (_leg(calls, S), _leg(puts, S)) if l and l["iv"] > 0.01]
    iv = float(np.mean([l["iv"] for l in atm])) if atm else None
    ratio = iv / rv if (iv and rv) else None
    vol = "unknown" if ratio is None else ("cheap" if ratio < 0.9 else "rich" if ratio > 1.25 else "fair")
    call = d > 0
    out = {"und": u, "proxy": u != r.ticker, "inverse": sign < 0, "spot": S, "iv": iv, "rv": rv, "ratio": ratio, "vol": vol,
           "stop_u": stop_u, "target_u": target_u, "wait": r.state == "EARLY"}
    fallback, warn_rr = None, None
    if vol == "rich":
        res = _credit_spread(ch, S, d, call, stop_u, r_free, iv)
        if isinstance(res, str):
            fallback = res
        else:
            kind, legs, max_loss, max_gain, be, p_win, why, exp = res
    if vol != "rich" or fallback:
        long_K = _strike_for_delta(calls if call else puts, S, T, r_free, 0.60, call, iv or rv or 0.3)
        long_ = _leg(calls if call else puts, long_K) if long_K else None
        if long_ is None or long_["mid"] <= 0:
            return {**out, "none": "Couldn't price the long option."}
        if (vol == "cheap" or ratio is None) and not fallback:
            kind = "Long call" if call else "Long put"
            legs = [("Buy", long_, "call" if call else "put")]
            debit = long_["mid"]; max_loss, max_gain = debit * 100, None
            be = long_["K"] + debit if call else long_["K"] - debit
            why = ("Options are cheap versus realised volatility, so own the convexity outright. "
                   "In-the-money strike (about 0.60 delta): moves with the underlying, less time decay.")
        else:
            side = calls if call else puts
            short = _leg(side, target_u)
            if short is None or (call and short["K"] <= long_["K"]) or (not call and short["K"] >= long_["K"]):
                strikes = sorted(side.strike.unique()); i = strikes.index(long_["K"])
                j = min(i + 3, len(strikes) - 1) if call else max(i - 3, 0)
                short = _leg(side, strikes[j])
            debit = long_["mid"] - short["mid"]; width = abs(short["K"] - long_["K"])
            if debit <= 0 or width <= 0:
                return {**out, "none": "Couldn't build a debit spread from the listed strikes."}
            if width - debit < 0.75 * debit:
                warn_rr = f"Payoff is lopsided (risk ${debit * 100:,.0f} to make ${(width - debit) * 100:,.0f}); the target is close, so consider the stock instead."
            else:
                warn_rr = None
            kind = "Bull call spread" if call else "Bear put spread"
            legs = [("Buy", long_, "call" if call else "put"), ("Sell", short, "call" if call else "put")]
            max_loss, max_gain = debit * 100, (width - debit) * 100
            be = long_["K"] + debit if call else long_["K"] - debit
            why = ("Options are fairly priced, so use a spread: the sold option near the target "
                   "(the idea's base target) pays for part of the bought one.")
        p_win = prob_beyond(S, be, T, long_["iv"] or iv, up=call)
        exp = e_debit
    budget = ACCOUNT_SIZE * RISK_PER_IDEA
    n = int(budget // max_loss) if max_loss > 0 else 0
    warn = ([warn_rr] if warn_rr else []) + ([f"Options look expensive, but {fallback[0].lower() + fallback[1:].rstrip('.')}; using a debit spread instead."] if fallback else [])
    thin = [f"{a} {k:g} {t}" for a, l, t in legs for k in [l["K"]] if l["oi"] < OPT_MIN_OI or (l["spread"] or 1) > OPT_MAX_SPREAD]
    if thin: warn.append("Thin market on " + ", ".join(thin) + ": use a limit order at mid, don't pay the ask.")
    exp_d = dt.date.fromisoformat(exp)
    if earn and dt.date.today() <= earn <= exp_d:
        warn.append(f"Earnings {earn:%d %b} fall before expiry: implied vol usually drops right after (vol crush).")
    elif r.asset_class == "Stocks" and not earn:
        warn.append("A quarterly earnings report probably falls before expiry: check the date.")
    ev_in = [n_ for d_, n_, k in events if d_ <= exp_d]
    if ev_in: warn.append("Before expiry: " + ", ".join(ev_in[:3]) + ".")
    if n == 0 and kind.startswith("Long"):
        side = calls if call else puts
        sh = _leg(side, target_u)
        if sh and ((call and sh["K"] > legs[0][1]["K"]) or (not call and sh["K"] < legs[0][1]["K"])):
            alt = (legs[0][1]["mid"] - sh["mid"]) * 100
            if 0 < alt:
                warn.append(f"Over budget: a {'bull call' if call else 'bear put'} spread {legs[0][1]['K']:g}/{sh['K']:g} costs ${alt:,.0f} per contract "
                            f"({int(budget // alt)} contract{'s' if int(budget // alt) != 1 else ''} fit the 1% budget), capping the gain at the target.")
    if sign < 0: warn.append(f"{u} moves opposite to {r['name']}, so the {r.direction.lower()} idea uses {'calls' if call else 'puts'} on {u}.")
    at_t = sum((1 if a == "Buy" else -1) * (max(target_u - l["K"], 0) if t_ == "call" else max(l["K"] - target_u, 0)) for a, l, t_ in legs)
    cost = sum((1 if a == "Buy" else -1) * l["mid"] for a, l, t_ in legs)
    gain_t = (at_t - cost) * 100
    return {**out, "gain_at_target": gain_t, "payoff_opt": (gain_t / max_loss) if max_loss > 0 else None, "kind": kind, "expiry": exp, "dte": (exp_d - dt.date.today()).days, "legs": legs,
            "net": legs[0][1]["mid"] - (legs[1][1]["mid"] if len(legs) > 1 else 0), "credit": vol == "rich" and not fallback,
            "max_loss": max_loss, "max_gain": max_gain, "be": be, "be_move": be / S - 1, "p_win": p_win,
            "contracts": n, "budget": budget, "why": why, "warn": warn}

def options_csv(plans: dict, path: str):
    rows = []
    for t, p in plans.items():
        if not p or p.get("none"):
            rows.append({"ticker": t, "structure": "", "note": (p or {}).get("none", "")}); continue
        rows.append({"ticker": t, "underlying": p["und"], "structure": p["kind"], "expiry": p["expiry"],
                     "legs": " / ".join(f"{a} {l['K']:g} {k}" for a, l, k in p["legs"]), "net_premium": round(abs(p["net"]), 2),
                     "max_loss_per_contract": round(p["max_loss"], 0), "max_gain_per_contract": round(p["max_gain"], 0) if p["max_gain"] else "unlimited",
                     "breakeven": round(p["be"], 2), "contracts_for_1pct": p["contracts"], "iv": p["iv"], "rv": p["rv"], "vol": p["vol"],
                     "wait_for_trigger": p["wait"]})
    pd.DataFrame(rows).to_csv(path, index=False)


# ============================================================================ extended hours (pre-market / after hours)
from zoneinfo import ZoneInfo
NY_TZ = ZoneInfo("America/New_York")
EXT_MIN_VOL = 0.05     # extended-hours volume below 5% of a normal day = thin, treat the move as likely noise

def ext_eligible(t: str) -> bool:
    """US-listed stocks and ETFs only: Yahoo has no extended-hours data for futures, FX, indices or HK."""
    return not (t.endswith(".HK") or "=" in t or t.startswith("^") or t.endswith("-USD"))

def session_of(ts) -> str:
    m = ts.hour * 60 + ts.minute
    return "pre-market" if 240 <= m < 570 else "regular" if 570 <= m < 960 else "after hours" if 960 <= m < 1200 else "closed"

def load_extended(tickers: list[str], prices: dict, out_dir: str) -> dict:
    """{ticker: {px, chg, ts, session}}: latest pre-market / after-hours trade vs the last regular close.
    Yahoo covers 4:00am-8:00pm New York time; the overnight session (8pm-4am) isn't in free data."""
    yf = _setup_yfinance(out_dir)
    tickers = [t for t in dict.fromkeys(tickers) if ext_eligible(t)]
    out = {}
    for i in range(0, len(tickers), 20):
        batch = tickers[i:i + 20]
        try:
            raw = yf.download(batch, period="5d", interval="5m", prepost=True, group_by="ticker",
                              auto_adjust=False, progress=False, threads=4, timeout=20)
        except Exception:
            continue
        for t in batch:
            try:
                f_ = (raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw).dropna(subset=["Close"])
                if f_.empty: continue
                idx = f_.index.tz_convert(NY_TZ) if f_.index.tz is not None else f_.index.tz_localize("UTC").tz_convert(NY_TZ)
                f_.index = idx
                d = f_["Close"]; vol = f_["Volume"].fillna(0) if "Volume" in f_ else pd.Series(0.0, index=idx)
                sess_ = pd.Series([session_of(x) for x in idx], index=idx)
                last_ts = idx[-1]; sess = sess_.iloc[-1]
                reg = d[sess_ == "regular"]
                if reg.empty or sess == "regular":
                    continue                                  # nothing extra to show during the session
                close = float(reg.iloc[-1])
                ext_bars = idx > reg.index[-1]                # everything traded since the last regular-session bar
                ext_vol = float(vol[ext_bars].sum())
                reg_days = max(len(set(reg.index.date)), 1)
                day_vol = float(vol[sess_ == "regular"].sum()) / reg_days
                vr = ext_vol / day_vol if (day_vol > 0 and ext_vol > 0) else None   # None = volume not reported
                out[t] = {"px": float(d.iloc[-1]), "close": close, "chg": float(d.iloc[-1]) / close - 1,
                          "ts": last_ts, "session": sess, "vol_ratio": vr,
                          "thin": vr is not None and vr < EXT_MIN_VOL}
            except Exception:
                pass
        time.sleep(0.3)
    return out

def ext_flag(r, x: dict, earnings_day: bool = False) -> tuple[str, str]:
    """(level, text) for an idea given its extended-hours price. level: 'ok' | 'go' | 'warn' | 'bad' | 'thin'."""
    if x.get("thin") and not earnings_day:
        return "thin", f"Thin trading ({x['vol_ratio']:.1%} of a normal day's volume): likely noise, ignore until the open."
    d = 1 if r["direction"] == "LONG" else -1
    px = x["px"]; atr = r.get("atr")
    if atr is None or pd.isna(atr):
        atr = abs(r["entry"] - r["stop"]) / 1.5 if pd.notna(r.get("stop")) else None
    if pd.notna(r.get("stop")) and (px - r["stop"]) * d < 0:
        return "bad", f"Beyond the stop ({fmt_price(r['stop'])}) {x['session']}: the thesis level is at risk if it closes there."
    if r["state"] == "EARLY" and pd.notna(r.get("entry")) and (px - r["entry"]) * d > 0:
        return "go", f"Through the trigger ({fmt_price(r['entry'])}) {x['session']}: the rule still needs a daily close to confirm."
    if atr and pd.notna(r.get("entry")) and r["state"] in ("FRESH", "CONFIRMED") and (px - r["price"]) * d > atr:
        return "warn", f"Gapping more than 1 ATR in your direction: don't chase, wait for a pullback toward {fmt_price(r['entry'])}."
    if atr and (px - r["price"]) * d < -atr:
        return "warn", "Gapping more than 1 ATR against the idea: watch the stop at the open."
    return "ok", "No change to the plan."

def ext_vol_text(x: dict) -> str:
    vr = x.get("vol_ratio")
    return "volume not reported" if vr is None else f"{vr:.0%} of a normal day's volume" if vr >= 0.01 else "under 1% of a normal day's volume"

def ext_html(x: dict | None, r=None, earnings_day: bool = False) -> str:
    if not x: return ""
    cls = "up" if x["chg"] > 0 else "dn" if x["chg"] < 0 else "mut"
    if x.get("thin") and not earnings_day: cls = "mut"
    txt = (f"<span class='mut'>{x['session'].capitalize()}:</span> {fmt_price(x['px'])} "
           f"<span class='{cls}'>{x['chg']:+.1%}</span> <span class='mut'>at {x['ts']:%H:%M} New York · {ext_vol_text(x)}</span>")
    if r is not None:
        lvl, msg = ext_flag(r, x, earnings_day)
        if lvl == "thin":
            txt += f"<div class='mut' style='font-size:13px'>{esc(msg)}</div>"
        elif lvl != "ok":
            col = {"go": "#3ecf8e", "warn": "#f5c451", "bad": "#ff6b6b"}[lvl]
            txt += f"<div style='color:{col};font-size:13px'>{esc(msg)}</div>"
    return f"<div style='margin:4px 0'>{txt}</div>"

def premarket_run(out: str, demo: bool = False, force: bool = False):
    """Light run before the US open: last ideas vs pre-market prices, plus a fresh Markets board."""
    now_et = dt.datetime.now(NY_TZ)
    if not demo and not force and not (dt.time(7, 30) <= now_et.time() <= dt.time(9, 29)) :
        print(f"Pre-market check skipped: it is {now_et:%H:%M} in New York (runs 7:30-9:29am).")
        return
    path = dpath(out, "latest_ideas.csv")
    if not os.path.exists(path):
        sys.exit("No ideas yet: run the full report first.")
    df = pd.read_csv(path)
    for c in ("best_idea", "next_up", "qualifies"):
        df[c] = df[c].astype(str).str.lower().eq("true")
    watch = df[df.best_idea | df.next_up | (df.qualifies & df.state.isin(["FRESH", "CONFIRMED", "EARLY"]))]
    raise_open_file_limit()
    if demo:
        prices, macro, _ = make_demo(list(watch.ticker) + monitor_tickers())
        rng = np.random.default_rng(5)
        ext = {t: {"px": float(r.price) * (1 + (c := rng.normal(0, 0.02))), "close": float(r.price), "chg": c,
                   "ts": now_et.replace(hour=8, minute=41), "session": "pre-market",
                   "vol_ratio": (vr := float(rng.choice([0.004, 0.02, 0.08, 0.15]))), "thin": vr < EXT_MIN_VOL} for t, r in watch.set_index("ticker").iterrows() if ext_eligible(t)}
    else:
        print("Downloading markets ...")
        start = (dt.date.today() - dt.timedelta(days=900)).isoformat()
        macro = load_macro_live(start)
        prices = load_prices_live(monitor_tickers(), out)
        print(f"Pre-market prices for {len(watch)} ideas ...")
        ext = load_extended(list(watch.ticker), prices, out)
    mon = build_monitor(macro, prices)
    rows, movers = [], []
    for _, r in watch.iterrows():
        x = ext.get(r.ticker)
        if x is None: continue
        lvl, msg = ext_flag(r, x)
        rows.append((r, x, lvl, msg))
    order = {"bad": 0, "go": 1, "warn": 2, "ok": 3, "thin": 4}
    key = [x for x in rows if x[0].best_idea or x[0].next_up]
    other = sorted([x for x in rows if not (x[0].best_idea or x[0].next_up) and x[2] not in ("ok", "thin")], key=lambda z: (order[z[2]], -abs(z[1]["chg"])))
    def tbl(items):
        if not items: return "<p class='mut'>Nothing to flag.</p>"
        col = {"go": "#3ecf8e", "warn": "#f5c451", "bad": "#ff6b6b", "ok": "#9aa0aa", "thin": "#6b717c"}
        return ("<table class='stack'><tr class='hd'><th>Idea</th><th>Close → now</th><th>What it means</th></tr>"
                + "".join(f"<tr><td><span class='{'long' if r.direction == 'LONG' else 'short'}'>{r.direction}</span> <b>{esc(r['name'])}</b> "
                          f"<span class='mut'>{esc(r.ticker)} · {r.state}</span></td>"
                          f"<td class='n'>{fmt_price(x['close'])} → {fmt_price(x['px'])} <span class='{'mut' if l == 'thin' else 'up' if x['chg'] > 0 else 'dn'}'>{x['chg']:+.1%}</span>"
                          f"<div class='mut' style='font-size:11px'>{ext_vol_text(x)}</div></td>"
                          f"<td style='color:{col[l]}'>{esc(m)}</td></tr>" for r, x, l, m in items) + "</table>")
    stamp = now_et.strftime("%a %d %b, %H:%M New York")
    h = [f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
         f"<title>Before the open</title><style>{CSS}</style></head><body>"
         f"<h1>Before the US open</h1><p class='mut'>{stamp} · prices from 4:00am New York; moves on under 5% of a normal day's volume are greyed out as likely noise; the overnight session isn't in free data · "
         f"<a href='{'index.html' if os.path.exists(os.path.join(out, 'index.html')) else 'latest_report.html'}'>full report</a></p>",
         f"<div class='card'>{monitor_strip(mon, ['Nasdaq 100 futures', 'S&P 500 futures', 'Dow futures', 'US 10-year', 'Dollar index', 'Gold', 'WTI crude', 'Bitcoin'])}</div>",
         "<h2>Best ideas and next up</h2>", tbl(sorted(key, key=lambda z: order[z[2]])),
         "<h2>Other qualifying ideas with something to flag</h2>", tbl(other[:20]),
         monitor_section(mon, 0).replace("0 · Markets", "Markets"), "</body></html>"]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "premarket.html"), "w") as f:
        f.write("".join(h))
    print(f"Pre-market check: {os.path.join(out, 'premarket.html')} ({len(rows)} ideas with pre-market trades)")




# ============================================================================ asymmetric upside
# Upside comes from independent sources, not from a multiple of the stop:
#   technical  - the 52-week high (low for shorts), ignored if price is already there (no resistance left)
#   volatility - the market's own 3-month 1-standard-deviation move (2 standard deviations counts only as a stretch case)
#   analysts   - the average price target (the high/low target counts as the stretch case)
#   valuation  - forward EPS x the industry peers' median forward P/E
# Base case = median of the sources pointing the right way; stretch = the best of them.
# Asymmetry = base upside / downside to the stop. Best ideas need at least TRADE["min_payoff"] (3:1).
def upside_targets(r, peer_pe: float | None) -> dict:
    d = 1 if r.get("direction") == "LONG" else -1 if r.get("direction") == "SHORT" else 0
    e = r.get("entry")
    if not d or e is None or pd.isna(e) or e <= 0: return {}
    ok = lambda x: x is not None and not (isinstance(x, float) and np.isnan(x)) and x > 0
    beyond = lambda x: ok(x) and d * (x / e - 1) > 0.02
    src = []
    ext = r.get("hi52") if d > 0 else r.get("lo52")
    if beyond(ext):
        src.append(("52-week " + ("high" if d > 0 else "low"), float(ext)))
    rv = r.get("rv")
    if ok(rv):
        src.append(("3-month 1σ move", float(e * math.exp(d * rv * math.sqrt(63 / 252)))))
    if r.get("asset_class") == "Stocks":
        if beyond(r.get("target_mean")):
            src.append(("analysts' average target", float(r["target_mean"])))
        fe = r.get("fwd_eps")
        if ok(fe) and ok(peer_pe):
            v = fe * peer_pe
            if beyond(v): src.append((f"peer valuation ({peer_pe:.0f}× forward EPS)", float(v)))
    if not src: return {}
    vals = sorted(x for _, x in src)
    base = float(np.median(vals))
    if ok(rv):                                   # 3-month horizon: the base case can't need more than a 2σ move
        cap = float(e * math.exp(d * 2 * rv * math.sqrt(63 / 252)))
        base = min(base, cap) if d > 0 else max(base, cap)
    stretch_c = list(vals) + ([float(e * math.exp(d * 2 * rv * math.sqrt(63 / 252)))] if ok(rv) else []) + ([float(r["target_high"])] if d > 0 and beyond(r.get("target_high")) else []) \
                + ([float(r["target_low"])] if d < 0 and beyond(r.get("target_low")) else [])
    stretch = max(stretch_c) if d > 0 else min(stretch_c)
    up = d * (base / e - 1); risk = r.get("risk_pct")
    return {"target_base": base, "target_stretch": stretch, "upside": up, "upside_stretch": d * (stretch / e - 1),
            "payoff": (up / risk) if ok(risk) else None, "target_basis": "; ".join(f"{n} {fmt_price(x)}" for n, x in src)}

def apply_upside(df: pd.DataFrame):
    """Fill target_base / target_stretch / upside / payoff for every idea (and keep the old column names in step)."""
    peer = {}
    if "fwd_pe" in df and "industry" in df:
        st = df[(df.asset_class == "Stocks") & (pd.to_numeric(df.fwd_pe, errors="coerce") > 0)]
        for key in ("industry", "sector"):
            if key in st:
                for g, x in st.groupby(key):
                    if len(x) >= 3: peer.setdefault(key, {})[g] = float(pd.to_numeric(x.fwd_pe).median())
    out = []
    for _, r in df.iterrows():
        pp = peer.get("industry", {}).get(r.get("industry")) or peer.get("sector", {}).get(r.get("sector"))
        out.append(upside_targets(r, pp))
    for col in ("target_base", "target_stretch", "upside", "upside_stretch", "payoff", "target_basis"):
        df[col] = [o.get(col) for o in out]
    df["room_to_extreme"], df["r_multiple"] = df["upside"], df["payoff"]       # options plan + ranking use these


# ============================================================================ v2: regime fit + expected value
def regime_fit(direction: str, label: str) -> str:
    if label == "NEUTRAL": return "neutral"
    return "with" if (direction == "LONG") == (label == "ON") else "against"

def vol_bucket(rv) -> str:
    if rv is None or pd.isna(rv): return "mid"
    return "low" if rv < 0.25 else ("mid" if rv < 0.50 else "high")      # fixed cut-offs, not fitted

def tgt_bucket(up, rv) -> str:
    """Base-target distance in 3-month standard deviations."""
    if up is None or rv is None or pd.isna(up) or pd.isna(rv) or rv <= 0: return "na"
    z = up / (rv * math.sqrt(63 / 252))
    return "near" if z < 0.75 else ("mid" if z < 1.5 else "far")

def state_group(st: str) -> str:
    return st if st in ("CONFIRMED", "FRESH", "EARLY") else "other"

def ev_keys(direction, fit, state, up, rv) -> list[str]:
    k1 = f"{direction}|{fit}"; k2 = f"{k1}|{state_group(state)}"; k3 = f"{k2}|{tgt_bucket(up, rv)}|{vol_bucket(rv)}"
    return ["all", k1, k2, k3]

EV_SHRINK = 50          # each level is pulled toward its parent as if the parent had 50 extra trades

def ev_estimate(table: dict, keys: list[str]) -> dict | None:
    """Hierarchical shrinkage: probabilities of target first / stop first / neither, and the average time-exit return."""
    cells = table.get("cells", {})
    est = None; n_used = 0; sd = None
    for k in keys:
        c = cells.get(k)
        if est is None:
            if not c: return None
            est = {m: c[m] for m in ("pT", "pS", "pN", "rN")}; n_used = c["n"]; sd = c["sd"]; continue
        if not c: continue
        w = c["n"] / (c["n"] + EV_SHRINK)
        est = {m: w * c[m] + (1 - w) * est[m] for m in est}
        n_used = c["n"]; sd = c["sd"]
    est["n"], est["sd"] = n_used, sd
    return est

def trade_cost(asset_class: str, dollar_vol, direction: str, days: int = 63) -> float:
    """Round trip cost estimate as a fraction: spread/impact by liquidity, plus borrow for stock shorts."""
    if asset_class == "Stocks":
        dv = dollar_vol if dollar_vol is not None and not pd.isna(dollar_vol) else 0
        side = 0.0005 if dv >= 1e8 else (0.0015 if dv >= 2e7 else 0.0030)
        borrow = 0.01 * days / 252 if direction == "SHORT" else 0.0
        return 2 * side + borrow
    return 2 * 0.0003

def add_fit_and_ev(df: pd.DataFrame, R: dict):
    df["regime_fit"] = [regime_fit(d, R["label"]) if d in ("LONG", "SHORT") else "" for d in df.direction]
    for col in ("ev", "ev_cons", "p_target", "p_stop", "ev_n"):
        df[col] = np.nan
    if not EV_TABLE: return
    for i, r in df.iterrows():
        if r.direction not in ("LONG", "SHORT") or pd.isna(r.get("upside")) or pd.isna(r.get("risk_pct")): continue
        e = ev_estimate(EV_TABLE, ev_keys(r.direction, r.regime_fit, r.state, r.upside, r.rv))
        if not e: continue
        cost = trade_cost(r.asset_class, r.get("dollar_vol"), r.direction)
        val = e["pT"] * r.upside - e["pS"] * r.risk_pct + e["pN"] * e["rN"] - cost
        df.at[i, "ev"], df.at[i, "p_target"], df.at[i, "p_stop"], df.at[i, "ev_n"] = val, e["pT"], e["pS"], e["n"]
        df.at[i, "ev_cons"] = val - (e["sd"] or 0) / math.sqrt(e["n"] + EV_SHRINK)      # safety margin: one standard error

def load_ev_table(out_dir: str):
    p = dpath(out_dir, "ev_table.json")
    EV_TABLE.clear()
    try:
        EV_TABLE.update(json.load(open(p)))
    except Exception:
        pass

def position_notional_cap(rv) -> float:
    """v2: notional cap = the smaller of 25% of the account and the volatility budget."""
    cap = TRADE["max_notional"]
    if RULES == "v2" and rv is not None and not pd.isna(rv) and rv > 0:
        cap = min(cap, VOL_BUDGET / rv)
    return cap

# ============================================================================ tradability + book construction
EARNINGS_DATES: dict = {}            # ticker -> next earnings date (filled from Finnhub before building ideas)
TRADE = {"long_min_price": 5.0, "long_min_cap": 3e8, "short_min_price": 10.0, "short_min_cap": 2e9,
         "short_max_si": 0.15, "min_dollar_vol": 2e7, "earn_buffer_days": 3, "max_corr": 0.7, "min_payoff": 3.0, "max_notional": 0.25}

def tradability(r) -> tuple[bool, str]:
    """Can this idea realistically be traded? Stocks only; other asset classes trade through liquid futures/ETFs."""
    if r.get("asset_class") != "Stocks" or r.get("direction") not in ("LONG", "SHORT"):
        return True, ""
    flags = []
    px, cap, si, dv = r.get("price"), r.get("mcap"), r.get("short_float"), r.get("dollar_vol")
    ok = lambda x: x is not None and not (isinstance(x, float) and np.isnan(x))
    if str(r.get("ticker", "")).endswith(".HK"):
        dv = dv / 7.8 if ok(dv) else dv; cap = cap / 7.8 if ok(cap) else cap; px = px / 7.8 if ok(px) else px
    if ok(dv) and dv < TRADE["min_dollar_vol"]:
        flags.append(f"thin trading (${dv / 1e6:.0f}m a day)")
    if r["direction"] == "LONG":
        if ok(px) and px < TRADE["long_min_price"]: flags.append(f"price under ${TRADE['long_min_price']:.0f}")
        if ok(cap) and cap < TRADE["long_min_cap"]: flags.append("micro cap")
    else:
        if str(r.get("ticker", "")).endswith(".HK"): flags.append("Hong Kong shorting is limited to designated stocks")
        if ok(px) and px < TRADE["short_min_price"]: flags.append(f"price under ${TRADE['short_min_price']:.0f}: hard to short")
        if ok(cap) and cap < TRADE["short_min_cap"]: flags.append("under $2bn: borrow scarce, squeeze-prone")
        if ok(si) and si >= TRADE["short_max_si"]: flags.append(f"short interest {si:.0%} of float: crowded, squeeze risk")
    return (len(flags) == 0), "; ".join(flags)

def build_book(cands: pd.DataFrame, prices: dict, n: int, cap_class: bool = True, exclude: set | None = None,
               new_only: bool = False) -> list[str]:
    """Pick ideas like a portfolio: tradable, best first, max per asset class, one per industry,
    not highly correlated with ideas already picked, and no fresh entry just before earnings.
    v1: needs 3:1 asymmetry, ranked by conviction. v2 with an outcome table: needs a positive expected value after a
    safety margin, ranked by that value per unit of volatility. v2 without a table falls back to the v1 gate."""
    c = cands[cands.tradable].copy()
    use_ev = RULES == "v2" and EV_TABLE and "ev_cons" in c
    if use_ev:
        c = c[c.ev_cons.notna() & (c.ev_cons > 0)]
    else:
        c = c[c.payoff.notna() & (c.payoff >= TRADE["min_payoff"])]          # asymmetric: at least 3:1 upside vs downside
    if exclude: c = c[~c.ticker.isin(exclude)]
    if new_only:
        c = c[~(c.earn_days.notna() & (c.earn_days >= 0) & (c.earn_days <= TRADE["earn_buffer_days"]))]
    if RULES == "v2":
        c["o"] = c.state.map({"CONFIRMED": 0, "FRESH": 1, "EARLY": 2}).fillna(3)
        c["key"] = (c.ev_cons / c.rv.clip(lower=0.05)) if use_ev else c.conviction
        c = c.sort_values(["key", "o"], ascending=[False, True])
    else:
        c["o"] = c.state.map(STATE_ORDER); c["rr"] = c.r_multiple.fillna(0)
        c = c.sort_values(["conviction", "o", "rr"], ascending=[False, True, False])
    picked, per, inds, rets = [], {}, set(), {}
    for _, r in c.iterrows():
        if cap_class and per.get(r.asset_class, 0) >= CLASS_CAP.get(r.asset_class, 2): continue
        ind = r.get("industry") if isinstance(r.get("industry"), str) else None
        if ind and ind in inds: continue
        d = 1 if r.direction == "LONG" else -1
        p = prices.get(r.ticker)
        x = d * p["Close"].pct_change().iloc[-126:] if p is not None else None
        if x is not None and any(len(pd.concat([x, y], axis=1).dropna()) > 60 and x.corr(y) >= TRADE["max_corr"] for y in rets.values()):
            continue
        picked.append(r.ticker); per[r.asset_class] = per.get(r.asset_class, 0) + 1
        if ind: inds.add(ind)
        if x is not None: rets[r.ticker] = x
        if len(picked) >= n: break
    return picked

# ============================================================================ sector rotation + setup tags
SECTORS = [("XLK", "Technology"), ("SMH", "Semiconductors"), ("IGV", "Software"), ("XLC", "Communication"),
           ("XLY", "Consumer discretionary"), ("XLF", "Financials"), ("XLI", "Industrials"), ("XLE", "Energy"),
           ("XLV", "Health care"), ("XLB", "Materials"), ("XLP", "Consumer staples"), ("XLU", "Utilities"),
           ("XLRE", "Real estate"), ("IWM", "Small caps")]
YF_SECTOR_ETF = {"Technology": "XLK", "Financial Services": "XLF", "Energy": "XLE", "Healthcare": "XLV",
                 "Industrials": "XLI", "Consumer Cyclical": "XLY", "Consumer Defensive": "XLP", "Utilities": "XLU",
                 "Basic Materials": "XLB", "Real Estate": "XLRE", "Communication Services": "XLC"}
SECTOR_STATE: dict = {}          # etf -> quadrant, filled each run
QUADRANT_TEXT = {"Leading": "beating SPY over 3 months and still gaining", "Improving": "behind over 3 months but gaining in the last month",
                 "Weakening": "ahead over 3 months but slipping in the last month", "Lagging": "behind and still losing ground"}

def sector_tickers() -> list[str]:
    return [e for e, _ in SECTORS] + ["SPY", "QQQ"]

def _close(prices, t):
    d = prices.get(t)
    if d is None: return None
    c = d["Close"].astype(float); c = c[~c.index.duplicated()]
    c.index = pd.to_datetime(c.index).tz_localize(None).normalize()
    return c

def build_sectors(prices: dict) -> pd.DataFrame:
    spy, qqq = _close(prices, "SPY"), _close(prices, "QQQ")
    if spy is None: return pd.DataFrame()
    ret = lambda x, n: float(x.iloc[-1] / x.iloc[-1 - n] - 1) if x is not None and len(x) > n else np.nan
    rows = []
    for etf, name in SECTORS:
        c = _close(prices, etf)
        if c is None or len(c) < 210: continue
        sp = spy.reindex(c.index).ffill()
        r1, r3 = ret(c, 21), ret(c, 63)
        rs1, rs3 = r1 - ret(spy, 21), r3 - ret(spy, 63)
        rs3q = r3 - ret(qqq, 63) if qqq is not None else np.nan
        quad = ("Leading" if rs1 > 0 else "Weakening") if rs3 > 0 else ("Improving" if rs1 > 0 else "Lagging")
        rsl = (c / sp).dropna().iloc[-126:]
        rows.append({"etf": etf, "sector": name, "r1": r1, "r3": r3, "rs1": rs1, "rs3": rs3, "rs3_qqq": rs3q,
                     "a50": bool(c.iloc[-1] > c.rolling(50).mean().iloc[-1]), "a200": bool(c.iloc[-1] > c.rolling(200).mean().iloc[-1]),
                     "quadrant": quad, "spark": [float(x) for x in rsl.values]})
    S = pd.DataFrame(rows)
    if S.empty: return S
    S["o"] = S.quadrant.map({"Leading": 0, "Improving": 1, "Weakening": 2, "Lagging": 3})
    S = S.sort_values(["o", "rs3"], ascending=[True, False]).drop(columns="o").reset_index(drop=True)
    SECTOR_STATE.clear(); SECTOR_STATE.update(dict(zip(S.etf, S.quadrant)))
    return S

def sector_evidence(f: dict, d_hint: int = 0) -> list[dict]:
    """Half-weight fact: the stock's sector ETF leading (+) or lagging (-) the S&P 500."""
    etf = YF_SECTOR_ETF.get(f.get("sector") or "")
    q = SECTOR_STATE.get(etf)
    if q not in ("Leading", "Lagging"): return []
    return [ev(f"Sector: {etf} {'leading' if q == 'Leading' else 'lagging'} the S&P 500", q, 1 if q == "Leading" else -1, w=0.5)]

def sectors_html(S: pd.DataFrame) -> str:
    if S is None or S.empty: return ""
    col = {"Leading": "#3ecf8e", "Improving": "#7fb0ff", "Weakening": "#f5c451", "Lagging": "#ff6b6b"}
    rows = "".join(
        f"<tr><td><b>{esc(r.sector)}</b> <span class='mut'>{r.etf}</span><br><span style='color:{col[r.quadrant]};font-size:12px'>{r.quadrant}</span></td>"
        f"<td class='hide-m'>{theme_spark(r.spark)}</td>"
        f"<td class='n'>{pct(r.rs1, 1)}</td><td class='n'>{pct(r.rs3, 1)}</td><td class='n hide-m'>{pct(r.rs3_qqq, 1)}</td>"
        f"<td class='mut hide-m'>{'above' if r.a50 else 'below'} 50d · {'above' if r.a200 else 'below'} 200d</td></tr>" for _, r in S.iterrows())
    return ("<h3>Sector rotation</h3><p class='mut'>Sector ETFs against the S&amp;P 500 (SPY). Leading = ahead over 3 months and still gaining; "
            "Improving = behind but gaining this month (often where new leadership starts). Stocks in a Leading sector get a half-weight "
            "fact for; Lagging, a half-weight fact against.</p><div class='card' style='padding:6px 10px'><table class='mon' style='width:100%'>"
            "<tr><th></th><th class='hide-m'>Relative strength, 6m</th><th class='n'>vs SPY 1m</th><th class='n'>vs SPY 3m</th>"
            "<th class='n hide-m'>vs QQQ 3m</th><th class='hide-m'>Trend</th></tr>" + rows + "</table></div>")

# --- setup tags: entry quality, shown on ideas and logged for the scorecard (they don't change the score)
TAGS = {
    "held_up": ("Held up", "Made a higher low while the S&P 500 made a lower low"),
    "ema_cross": ("8/21 cross", "8-day EMA crossed the 21-day EMA in the idea's direction in the last 10 days"),
    "tight": ("Tightening", "Daily ranges over the last 10 days are well below their 50-day norm"),
    "dry_up": ("Sellers drying up", "Volume on days against the idea is below average over the last 10 days"),
    "ma200": ("200-day setup", "Pulling back into the 200-day average from the right side, or just reclaimed it"),
}

def setup_tags(d: pd.DataFrame, spy: pd.DataFrame | None, direction: int) -> list[str]:
    tags = []
    try:
        c, h, l = d["Close"].astype(float), d["High"].astype(float), d["Low"].astype(float)
        if len(c) < 210: return tags
        sd = direction
        if spy is not None and len(spy) > 50:
            s_l = spy["Low"].astype(float) if sd > 0 else spy["High"].astype(float)
            x = l if sd > 0 else h
            sp_recent, sp_prior = (s_l.iloc[-15:].min(), s_l.iloc[-45:-15].min()) if sd > 0 else (s_l.iloc[-15:].max(), s_l.iloc[-45:-15].max())
            x_recent, x_prior = (x.iloc[-15:].min(), x.iloc[-45:-15].min()) if sd > 0 else (x.iloc[-15:].max(), x.iloc[-45:-15].max())
            if (sd > 0 and sp_recent < sp_prior and x_recent > x_prior) or (sd < 0 and sp_recent > sp_prior and x_recent < x_prior):
                tags.append("held_up")
        e8, e21 = c.ewm(span=8, adjust=False).mean(), c.ewm(span=21, adjust=False).mean()
        rel = (e8 - e21) * sd
        if rel.iloc[-1] > 0 and (rel.iloc[-11:-1] <= 0).any():
            tags.append("ema_cross")
        tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
        if tr.iloc[-10:].mean() < 0.7 * tr.iloc[-60:-10].mean():
            tags.append("tight")
        if "Volume" in d and d["Volume"].iloc[-60:].notna().all() and d["Volume"].iloc[-60:].sum() > 0:
            v = d["Volume"].astype(float); chg = c.diff()
            against = (chg * sd) < 0
            v10 = v.iloc[-10:][against.iloc[-10:]]
            if len(v10) >= 2 and v10.mean() < 0.8 * v.iloc[-60:-10].mean():
                tags.append("dry_up")
        m200 = c.rolling(200).mean()
        gap = (c / m200 - 1) * sd
        reclaimed = gap.iloc[-1] > 0 and (gap.iloc[-11:-1] <= 0).any()
        pulled_back = 0 <= gap.iloc[-1] <= 0.03 and gap.iloc[-30:-5].max() > 0.06
        if reclaimed or pulled_back:
            tags.append("ma200")
    except Exception:
        pass
    return tags

def tag_chips(tags) -> str:
    if not isinstance(tags, str) or not tags: return ""
    return "".join(f"<span class='tag' title='{esc(TAGS[k][1])}'>{TAGS[k][0]}</span>" for k in tags.split("|") if k in TAGS)


# ============================================================================ theme radar (bottom-up industry breadth)
# Groups every liquid stock by its SEC industry code and looks for industries where SEVERAL stocks newly show strength:
#   tiers   Lead = 9-day EMA > 21 > 50 · Lag = 9 < 21 < 50 · Mediocre = anything else
#   scans   Potent = up 4%+ in a day on $20m+ traded · Leader = top 5% by 1-month return
#   signal  3+ stocks (and 25%+ of the industry) upgraded to Lead in the last 5 days or newly hit the potent scan
#           (last 3 days, none in the 20 before), while the industry was NOT already leading 10 days ago.
RADAR = {"min_members": 4, "min_new": 3, "min_share": 0.25, "potent_move": 0.04, "potent_dv": 20e6,
         "was_leading": 0.5, "leader_pct": 0.95, "max_sic_fetch": 800}

def load_sic(tickers: list[str], data_dir: str) -> dict:
    """{ticker: industry} from SEC company submissions (cached forever; industry codes rarely change)."""
    path = os.path.join(data_dir, "sic_cache.json")
    try:
        cache = json.load(open(path))
    except Exception:
        cache = {}
    todo = [t for t in tickers if t not in cache and not t.endswith(".HK")][: RADAR["max_sic_fetch"]]
    if todo:
        try:
            cik = sec_cik_map()
        except Exception:
            cik = {}
        print(f"  industry codes: fetching {len(todo)} new from the SEC (cached after this) ...")
        for n, t in enumerate(todo, 1):
            c = cik.get(t.upper()) or cik.get(t.upper().replace("-", "."))
            if not c:
                cache[t] = ""; continue
            try:
                js = _get_json(f"https://data.sec.gov/submissions/CIK{c:010d}.json", {"User-Agent": SEC_UA})
                cache[t] = (js.get("sicDescription") or "").strip().title()
            except Exception:
                pass
            time.sleep(0.12)
            if n % 200 == 0:
                print(f"    {n}/{len(todo)}")
        os.makedirs(data_dir, exist_ok=True)
        json.dump(cache, open(path, "w"))
    return {t: cache.get(t, "") for t in tickers}

def ema_tier(c: pd.Series) -> pd.Series:
    e9, e21, e50 = (c.ewm(span=n, adjust=False).mean() for n in (9, 21, 50))
    return pd.Series(np.where((e9 > e21) & (e21 > e50), 2, np.where((e9 < e21) & (e21 < e50), 0, 1)), index=c.index)

def build_radar(prices: dict, tickers: list[str], industry: dict, names: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (industries, stocks)."""
    rows = []
    for t in tickers:
        d = prices.get(t)
        if d is None or len(d) < 60: continue
        c = d["Close"].astype(float)
        tier = ema_tier(c)
        r1d = c.pct_change()
        dv = c * d["Volume"].astype(float) if "Volume" in d else pd.Series(np.inf, index=c.index)
        potent = (r1d >= RADAR["potent_move"]) & (dv >= RADAR["potent_dv"])
        rows.append({"ticker": t, "name": names.get(t, t), "industry": industry.get(t) or "",
                     "tier": int(tier.iloc[-1]), "tier_5d": int(tier.iloc[-6]), "tier_10d": int(tier.iloc[-11]),
                     "potent_new": bool(potent.iloc[-3:].any() and not potent.iloc[-23:-3].any()),
                     "r1d": float(r1d.iloc[-1]), "r21": float(c.iloc[-1] / c.iloc[-22] - 1) if len(c) > 22 else np.nan})
    S = pd.DataFrame(rows)
    if S.empty: return pd.DataFrame(), S
    S["upgrade"] = (S.tier == 2) & (S.tier_5d < 2)
    S["leader"] = S.r21 >= S.r21.quantile(RADAR["leader_pct"])
    out = []
    for ind, g in S[S.industry != ""].groupby("industry"):
        if len(g) < RADAR["min_members"]: continue
        new = g[g.upgrade | g.potent_new]
        lead_now, lead_10 = float((g.tier == 2).mean()), float((g.tier_10d == 2).mean())
        heating = len(new) >= RADAR["min_new"] and len(new) / len(g) >= RADAR["min_share"] and lead_10 < RADAR["was_leading"]
        out.append({"industry": ind, "members": len(g), "new": len(new), "lead_now": lead_now, "lead_10d": lead_10,
                    "heating": heating, "names": " ".join(new.sort_values("r21", ascending=False).ticker.head(8)),
                    "leaders": " ".join(g[g.leader].sort_values("r21", ascending=False).ticker.head(5)),
                    "r21_med": float(g.r21.median())})
    I = pd.DataFrame(out)
    if not I.empty:
        I["shift"] = I.lead_now - I.lead_10d
        I = I.sort_values(["heating", "new", "shift"], ascending=[False, False, False]).reset_index(drop=True)
    return I, S

def radar_html(I: pd.DataFrame, S: pd.DataFrame, links: set) -> str:
    if I is None or I.empty: return ""
    lk = lambda t: f"<a href='#{anchor(t)}'>{esc(t)}</a>" if t in links else esc(t)
    hot = I[I.heating]
    top = hot if not hot.empty else I.head(5)
    rows = "".join(
        f"<tr><td><b>{esc(r.industry)}</b><br><span class='mut'>{r.members} liquid stocks</span>"
        + (" <span class='badge EMERGING'>HEATING UP</span>" if r.heating else "") + "</td>"
        f"<td class='n'>{r.lead_10d:.0%} → <b>{r.lead_now:.0%}</b><br><span class='mut'>in Lead tier</span></td>"
        f"<td>{' '.join(lk(t) for t in r.names.split()) or '–'}<br><span class='mut'>{r.new} new: upgraded to Lead or hit the potent scan</span></td>"
        f"<td class='mut hide-m'>{' '.join(lk(t) for t in r.leaders.split()) or '–'}</td></tr>" for _, r in top.iterrows())
    head = ("<h3>Radar: industries heating up</h3><p class='mut'>Bottom-up: every liquid stock grouped by SEC industry. "
            "An industry heats up when 3+ of its stocks (and a quarter of the group) newly turn strong at once: "
            "upgraded to the Lead tier (9-day EMA &gt; 21 &gt; 50) in the last 5 days, or up 4%+ on $20m+ traded for the first time in 3 weeks, "
            "while the group wasn't already leading. Watch these for pullback entries.</p>")
    note = "" if not hot.empty else "<p class='mut'>No industry is newly heating up today. Biggest movers in breadth:</p>"
    lead = S[S.leader].sort_values("r21", ascending=False).head(15)
    leaders = ("<details class='fold'><summary>Leader scan: biggest 1-month movers</summary><table class='stack'>"
               + "".join(f"<tr><td>{lk(r.ticker)} <span class='mut'>{esc(str(r['name'])[:28])}</span></td><td class='mut'>{esc(r.industry) or '–'}</td>"
                         f"<td class='n'>{pct(r.r21, 0)}</td><td class='mut'>{['Lag', 'Mediocre', 'Lead'][r.tier]}</td></tr>" for _, r in lead.iterrows())
               + "</table></details>") if len(lead) else ""
    return (head + note + "<div class='tw'><table class='stack'><tr class='hd'><th>Industry</th><th>Breadth (10 days ago → now)</th>"
            "<th>Stocks newly strong</th><th class='hide-m'>Leaders (1 month)</th></tr>" + rows + "</table></div>" + leaders)


# ============================================================================ recent IPOs
# Too young for the 200-day average, so they can't be ideas yet. Timing uses the IPO range instead:
#   BREAKOUT = above the first-week high (and above the 50-day once it exists) · BASING = between the first-day open and
#   the first-week high · BROKEN = more than 2% below the first-day open (the deal is under water).
def build_ipos(prices: dict, tickers: list[str], names: dict, industry: dict | None = None) -> pd.DataFrame:
    rows = []
    for t in tickers:
        d = prices.get(t)
        if d is None or len(d) < 5: continue
        c = float(d["Close"].iloc[-1]); o0 = float(d["Open"].iloc[0]) or float(d["Close"].iloc[0])
        wk_hi = float(d["High"].iloc[:5].max())
        ma50 = float(d["Close"].rolling(50).mean().iloc[-1]) if len(d) >= 50 else None
        if c > wk_hi and (ma50 is None or c > ma50): st = "BREAKOUT"
        elif c < 0.98 * o0: st = "BROKEN"
        else: st = "BASING"
        rows.append({"ticker": t, "name": names.get(t, t), "industry": (industry or {}).get(t, ""),
                     "listed": pd.Timestamp(d.index[0]).date(), "days": len(d), "price": c, "first_open": o0, "week1_high": wk_hi,
                     "since_first_close": c / float(d["Close"].iloc[0]) - 1, "to_week1_high": wk_hi / c - 1,
                     "above_50d": None if ma50 is None else c > ma50, "state": st, "dv": dollar_volume(d, min(20, len(d)))})
    T = pd.DataFrame(rows)
    if T.empty: return T
    T["o"] = T.state.map({"BREAKOUT": 0, "BASING": 1, "BROKEN": 2})
    return T.sort_values(["o", "dv"], ascending=[True, False]).drop(columns="o").reset_index(drop=True)

def ipos_html(T: pd.DataFrame) -> str:
    if T is None or T.empty: return ""
    col = {"BREAKOUT": "#3ecf8e", "BASING": "#9aa0aa", "BROKEN": "#ff6b6b"}
    rows = "".join(
        f"<tr><td><b>{esc(str(r['name'])[:30])}</b> <span class='mut'>{r.ticker}</span><br><span class='mut'>{esc(r.industry) or ''} listed {r.listed:%d %b %Y} · {r.days} days</span></td>"
        f"<td style='color:{col[r.state]}'>{r.state}</td><td class='n'>{fmt_price(r.price)}<br><span class='mut'>{pct(r.since_first_close, 0)} since first close</span></td>"
        f"<td class='mut'>first-day open {fmt_price(r.first_open)} · week-1 high {fmt_price(r.week1_high)}"
        + (f" · {'above' if r.above_50d else 'below'} 50-day" if r.above_50d is not None else "") + "</td></tr>" for _, r in T.head(25).iterrows())
    return (f"<details class='fold'><summary>Recent IPOs · {len(T)} liquid listings under 10 months old</summary>"
            "<p class='mut'>Too young for the 200-day average, so they can't become ideas yet (they join the main scan after about 210 trading days). "
            "Timing here uses the IPO range: BREAKOUT = above the first-week high (and the 50-day once it exists), BASING = in the range, "
            "BROKEN = below the first-day open.</p><table class='stack'><tr class='hd'><th>Listing</th><th>State</th><th>Price</th><th>Range</th></tr>"
            + rows + "</table></details>")


# ============================================================================ output layout
# out/                index.html (with --site) or latest_report.html · premarket.html · check_latest.html
# out/history/        dated reports and idea CSVs, per-trade checks
# out/data/           memory between runs, caches, spreadsheets, TradingView files, run log
def dpath(out: str, name: str) -> str:
    os.makedirs(os.path.join(out, "data"), exist_ok=True)
    return os.path.join(out, "data", name)

def hpath(out: str, name: str) -> str:
    os.makedirs(os.path.join(out, "history"), exist_ok=True)
    return os.path.join(out, "history", name)

def migrate_layout(out: str):
    """One-off: move files from the old flat layout into data/ and history/."""
    import glob, shutil
    if not os.path.isdir(out): return
    moved = 0
    for f in os.listdir(out):
        src = os.path.join(out, f)
        if not os.path.isfile(src): continue
        if (f.startswith("trade_ideas_") and f.endswith(".html")) or (f.startswith("ideas_") and f.endswith(".csv")) \
                or (f.startswith("check_") and f.endswith(".html") and f != "check_latest.html"):
            dst = hpath(out, f)
        elif f in ("latest_ideas.csv", "idea_log.csv", "themes.csv", "crypto_coins.csv", "crypto_oi.csv", "crypto_sectors.csv",
                   "markets.csv", "options_plan.csv", "regime.json", "tradingview_alerts.csv", "tradingview_watchlist.txt",
                   "form4_cache.json", "us_listings.json", "last_run.log"):
            dst = dpath(out, f)
        elif f == "latest_themes.csv":                      # duplicate of themes.csv
            if not os.path.exists(dpath(out, "themes.csv")): shutil.move(src, dpath(out, "themes.csv"))
            else: os.remove(src)
            moved += 1; continue
        elif f == "latest_report.html" and os.path.exists(os.path.join(out, "index.html")):
            os.remove(src); moved += 1; continue           # index.html is the same page
        else:
            continue
        if os.path.exists(dst):
            if f == "last_run.log":                       # the current run is writing the new one: keep it
                os.remove(src); moved += 1; continue
            os.remove(dst)
        shutil.move(src, dst); moved += 1
    if moved:
        print(f"  tidied the output folder: {moved} files moved into data/ and history/")


# ============================================================================ liquidity regime v2 (graded) + backtest
# Every input is a CHANGE (direction of liquidity), scored -1..+1 by how big the move is versus its own past
# (tanh of the move divided by its 3-year standard deviation), using only data published by each date.
# The engine uses v2 only if the weekly backtest since 2006 shows it separates good and bad markets better than v1.
REGIME_MODEL = os.environ.get("REGIME_MODEL", "auto")      # auto | v1 | v2
REGIME_V2_ON = 0.25                                         # v2 label: ON >= +0.25, OFF <= -0.25
# publication lag in weeks after the observation date (so the backtest never peeks)
PUB_LAG = {"cpi": 7, "m2": 9, "boj_assets": 6, "ecb_assets": 1, "nfci": 1}
V2_INPUTS = [
    ("fed", "Fed direction (6-month change in Fed funds)", "Cuts or a pause = easier money"),
    ("priced", "Fed pricing (2-year yield minus Fed funds)", "Market expecting cuts = easing ahead; hikes priced = tightening ahead"),
    ("real10", "Real 10-year yield, 3-month change", "Falling real yields loosen conditions for every asset"),
    ("netliq", "US net liquidity, 13-week change (Fed assets − TGA − RRP)", "Dollars actually reaching markets"),
    ("global", "Global central banks (ECB + Bank of Japan balance sheets, 3 months)", "Liquidity is global, not just the Fed"),
    ("credit", "High-yield credit spread, 3-month change", "Credit markets confirm or deny the Fed"),
    ("nfci", "Financial conditions (Chicago Fed NFCI, 105 indicators), 3-month change", "Broad funding, credit and leverage conditions"),
    ("funding", "Funding stress (SOFR minus interest on reserves vs its norm)", "Money-market strain shows up here first"),
    ("dollar", "Dollar index, 3-month change", "A rising dollar tightens liquidity worldwide"),
    ("m2", "M2 money supply growth, 6-month change in y/y growth", "Broad money: slow, but on the big-picture dashboard"),
]

def _wk(s: pd.Series | None, key: str = "") -> pd.Series | None:
    """Weekly (Friday) series, forward-filled, shifted by its publication lag."""
    if s is None or len(s.dropna()) == 0: return None
    s = s.dropna().copy(); s.index = pd.to_datetime(s.index).tz_localize(None) if getattr(s.index, "tz", None) else pd.to_datetime(s.index)
    w = s.resample("W-FRI").last().ffill()
    lag = PUB_LAG.get(key, 0)
    return w.shift(lag) if lag else w

def regime_panel(m: dict) -> pd.DataFrame:
    """Weekly point-in-time panel: raw inputs, v1 votes and score, v2 graded values and score."""
    W = {k: _wk(m.get(k), k) for k in ("fed_funds", "ust2y", "ust10y", "real10y", "cpi", "fed_assets", "tga", "rrp",
                                       "ecb_assets", "boj_assets", "hy_spread", "nfci", "sofr", "iorb", "ioer", "m2", "dxy")}
    ff = W["fed_funds"]
    if ff is None: return pd.DataFrame()
    idx = ff.index
    al = lambda k: W[k].reindex(idx).ffill() if W.get(k) is not None else pd.Series(np.nan, index=idx)
    F, y2, y10, r10, cpi = al("fed_funds"), al("ust2y"), al("ust10y"), al("real10y"), al("cpi")
    P = pd.DataFrame(index=idx)
    infl = cpi.pct_change(52) * 100 if cpi.notna().any() else pd.Series(np.nan, index=idx)
    bn = lambda x: x / 1000 if x.dropna().median() > 50_000 else x
    fa, tg, rr = al("fed_assets"), al("tga"), al("rrp")
    rr = rr.fillna(0.0)                                     # RRP data starts 2013; before that it was ~0
    netliq = bn(fa) - bn(tg) - bn(rr) if fa.notna().any() and tg.notna().any() else pd.Series(np.nan, index=idx)
    glob = pd.concat([al(k).pct_change(13) for k in ("ecb_assets", "boj_assets")], axis=1).mean(axis=1)
    hy = al("hy_spread")
    on_rate = al("iorb").combine_first(al("ioer"))
    fund = (al("sofr") - on_rate).rolling(4, min_periods=2).mean()
    m2 = al("m2"); m2g = m2.pct_change(52) * 100 if m2.notna().any() else pd.Series(np.nan, index=idx)
    dxy = al("dxy")
    raw = {
        "fed": -(F - F.shift(26)),
        "priced": -(y2 - F),
        "real10": -(r10 - r10.shift(13)),
        "netliq": (netliq - netliq.shift(13)) / netliq.abs().shift(13),
        "global": glob,
        "credit": -(hy - hy.shift(13)),
        "nfci": -(al("nfci") - al("nfci").shift(13)),
        "funding": -(fund - fund.rolling(52, min_periods=20).median()),
        "dollar": -(dxy / dxy.shift(13) - 1),
        "m2": m2g - m2g.shift(26),
    }
    for k, x in raw.items():
        P[f"raw_{k}"] = x
        sd = x.rolling(156, min_periods=52).std()
        P[f"g_{k}"] = np.tanh(x / sd.replace(0, np.nan))
    gcols = [f"g_{k}" for k, _, _ in V2_INPUTS]
    P["v2"] = P[gcols].mean(axis=1, skipna=True)
    P["v2_n"] = P[gcols].notna().sum(axis=1)
    # v1, same rules as macro_regime (binary votes), for history and the backtest
    v1 = pd.DataFrame({
        "fed": np.where((F - F.shift(26)) <= 0, 1, -1),
        "curve": np.where((y10 - F) > 0, 1, -1),
        "real": np.where((F - infl) < 2, 1, -1),
        "netliq": np.sign(netliq - netliq.shift(13)),
        "global": np.where(glob > 0.005, 1, np.where(glob < -0.005, -1, 0)),
        "credit": np.where((hy - hy.shift(13)) > 0.05, -1, np.where((hy - hy.shift(13)) < -0.05, 1, 0)),
    }, index=idx).astype(float)
    v1[infl.isna().values] = v1[infl.isna().values].assign(real=np.nan)
    P["v1"] = v1.replace(0, np.nan).mean(axis=1, skipna=True).fillna(0.0)
    # a label needs two weeks in a row beyond its threshold (one noisy week can't swing the whole report)
    lab2 = lambda x, th: np.where((x >= th) & (x.shift(1) >= th), "ON", np.where((x <= -th) & (x.shift(1) <= -th), "OFF", "NEUTRAL"))
    P["v1_label"], P["v2_label"] = lab2(P.v1, 0.4), lab2(P.v2, REGIME_V2_ON)
    return P

def v2_regime(m: dict, base: dict) -> dict:
    """Today's v2 regime in the same shape as macro_regime (conditions carry graded votes -1..+1)."""
    P = regime_panel(m)
    if P.empty or P["v2_n"].iloc[-1] < 5:
        return {}
    last_ = P.iloc[-1]
    fmt = {"fed": lambda x: f"{-x:+.2f}pp", "priced": lambda x: f"{-x:+.2f}pp", "real10": lambda x: f"{-x:+.2f}pp",
           "netliq": lambda x: f"{x:+.1%}", "global": lambda x: f"{x:+.1%}", "credit": lambda x: f"{-x:+.2f}pp",
           "nfci": lambda x: f"{-x:+.2f}", "funding": lambda x: f"{-x * 100:+.0f}bp vs norm", "dollar": lambda x: f"{-x:+.1%}",
           "m2": lambda x: f"{x:+.1f}pp"}
    conds = []
    for k, lab, expl in V2_INPUTS:
        g, x = last_.get(f"g_{k}"), last_.get(f"raw_{k}")
        if pd.isna(g) or pd.isna(x):
            conds.append((k, lab, "n/a", 0.0, expl)); continue
        conds.append((k, lab, fmt[k](x), float(g), expl))
    score = float(last_.v2)
    hist = P["v2"].dropna().iloc[-26:]
    out = dict(base)
    out.update(score=score, label=str(last_.v2_label), conditions=conds, model="v2",
               history=[float(x) for x in hist.values], history_v1=[float(x) for x in P["v1"].iloc[-26:].values],
               trend=float(score - P["v2"].dropna().iloc[-5]) if len(P["v2"].dropna()) > 5 else None,
               d13=float(score - P["v2"].dropna().iloc[-14]) if len(P["v2"].dropna()) > 14 else None)
    return out

def liquidity_momentum_html(R: dict) -> str:
    """Direction of travel: the 13-week change of the v2 score, and a turning-point watch. Shown, not yet used in the rules
    (the backtest tests whether the change predicts better than the level)."""
    d = R.get("d13")
    if d is None or pd.isna(d): return ""
    lab = R.get("v2_label", R["label"]) if R.get("model") != "v2" else R["label"]
    turn = ("<b style='color:#3ecf8e'>Turning-point watch: still TIGHTENING but improving fast</b>" if lab == "OFF" and d >= 0.25 else
            "<b style='color:#ff6b6b'>Turning-point watch: still EASING but deteriorating fast</b>" if lab == "ON" and d <= -0.25 else "")
    return (f"<p class='mut' style='margin:4px 0'>Direction of travel: {d:+.2f} over 13 weeks "
            f"({'improving' if d > 0.05 else 'deteriorating' if d < -0.05 else 'flat'}). {turn}</p>")

def regime_backtest(m: dict, px: dict) -> dict:
    """Weekly since 2006: forward 1-month and 3-month returns of SPY / QQQ / BTC by regime, for v1 and v2."""
    P = regime_panel(m)
    if P.empty: return {}
    P = P[P.index >= "2006-01-01"]
    res = {"start": str(P.index[0].date()) if len(P) else None,
           "end": str(min(P.index[-1].date(), dt.date.today())) if len(P) else None, "models": {}}
    rets = {}
    for t in ("SPY", "QQQ", "BTC-USD"):
        d = px.get(t)
        if d is None: continue
        c = d["Close"].copy(); c.index = pd.to_datetime(c.index).tz_localize(None) if getattr(c.index, "tz", None) else pd.to_datetime(c.index)
        w = c.resample("W-FRI").last().ffill().reindex(P.index).ffill()
        rets[t] = {4: w.shift(-4) / w - 1, 13: w.shift(-13) / w - 1}
    for mdl in ("v1", "v2"):
        sc, lab = P[mdl], P[f"{mdl}_label"]
        out = {"by_label": {}, "ic": {}}
        for t, R_ in rets.items():
            f13 = R_[13]; ok = sc.notna() & f13.notna()
            if ok.sum() > 50:
                out["ic"][t] = float(sc[ok].rank().corr(f13[ok].rank()))
            for L in ("ON", "NEUTRAL", "OFF"):
                msk = (lab == L) & f13.notna()
                if msk.sum() == 0: continue
                out["by_label"].setdefault(L, {})[t] = {"weeks": int(msk.sum()), "fwd1m": float(R_[4][msk].mean()),
                                                         "fwd3m": float(f13[msk].mean()), "up3m": float((f13[msk] > 0).mean())}
        out["share"] = {L: float((lab == L).mean()) for L in ("ON", "NEUTRAL", "OFF")}
        res["models"][mdl] = out
    def quality(mdl):
        o = res["models"].get(mdl, {}); ic = [o.get("ic", {}).get(t) for t in ("SPY", "QQQ") if o.get("ic", {}).get(t) is not None]
        bl = o.get("by_label", {}); sp = None
        if "ON" in bl and "OFF" in bl and "SPY" in bl["ON"] and "SPY" in bl["OFF"]:
            sp = bl["ON"]["SPY"]["fwd3m"] - bl["OFF"]["SPY"]["fwd3m"]
        return (float(np.mean(ic)) if ic else None), sp
    (ic1, sp1), (ic2, sp2) = quality("v1"), quality("v2")
    f_ = lambda x: "n/a" if x is None else f"{x:+.2f}"
    better = (ic2 is not None and ic2 > 0.02 and (ic1 is None or ic2 > ic1 + 0.02) and (sp2 is None or sp2 > 0))
    res["winner"] = "v2" if better else "v1"
    if better:
        res["why"] = f"v2 ranks the next 3 months' returns better: rank correlation {f_(ic2)} vs {f_(ic1)} for v1"
    elif ic2 is not None and ic2 <= 0.02 and (ic1 is None or ic1 <= 0.02):
        res["why"] = (f"neither model has predicted the next 3 months well (rank correlation v1 {f_(ic1)}, v2 {f_(ic2)}); "
                      "keeping v1 and treating the regime as context, not a timing signal")
    else:
        res["why"] = f"v2 doesn't beat v1 by enough (rank correlation {f_(ic2)} vs {f_(ic1)}); keeping v1"
    res["ic"] = {"v1": ic1, "v2": ic2}
    res["computed"] = str(dt.date.today())
    return res

def regime_backtest_html(B: dict, active: str) -> str:
    if not B or not B.get("models"): return "<p class='mut'>Backtest not run yet: it runs on GitHub once a week.</p>"
    def tbl(mdl):
        o = B["models"].get(mdl, {}); bl = o.get("by_label", {})
        rows = ""
        for L in ("ON", "NEUTRAL", "OFF"):
            if L not in bl: continue
            cells = ""
            for t in ("SPY", "QQQ", "BTC-USD"):
                x = bl[L].get(t)
                cells += (f"<td class='n'>{x['fwd3m']:+.1%}<br><span class='mut'>{x['up3m']:.0%} up</span></td>" if x else "<td class='n mut'>–</td>")
            rows += f"<tr><td><span class='big {L}' style='font-size:13px'>{rname(L)}</span><br><span class='mut'>{o.get('share', {}).get(L, 0):.0%} of weeks</span></td>{cells}</tr>"
        ic = o.get("ic", {})
        return (f"<h4 style='margin:10px 0 4px'>{mdl}{' (in use)' if mdl == active else ''} · rank correlation with next 3 months: "
                + " · ".join(f"{k} {v:+.2f}" for k, v in ic.items()) + "</h4><table class='mon'><tr><th></th><th class='n'>S&amp;P 500</th>"
                "<th class='n'>Nasdaq 100</th><th class='n'>Bitcoin</th></tr>" + rows + "</table>")
    return (f"<details class='fold'><summary>Has the regime worked? Backtest {B.get('start')} to {B.get('end')}</summary>"
            "<p class='mut'>Every week since 2006, the regime is rebuilt using only data published by then (e.g. CPI ~6 weeks late), and "
            "the next 3 months' average return is measured by regime. A useful regime shows EASING clearly above TIGHTENING. Bitcoin's sample starts in late 2014, when its price history begins. "
            f"<b>{esc(B.get('why', ''))}.</b> Caveats: NFCI is revised after publication, and averages hide drawdowns.</p>"
            + tbl("v1") + tbl("v2") + "</details>")

def regime_history_svg(hist: list, w: int = 260, h: int = 46) -> str:
    if not hist or len(hist) < 3: return ""
    lo, hi = -1.0, 1.0
    y = lambda v: 3 + (h - 6) * (1 - (max(min(v, hi), lo) - lo) / (hi - lo))
    pts = " ".join(f"{3 + (w - 6) * i / (len(hist) - 1):.1f},{y(v):.1f}" for i, v in enumerate(hist))
    return (f"<svg viewBox='0 0 {w} {h}' width='{w}' height='{h}' aria-label='regime score, last 6 months'>"
            f"<line x1='0' x2='{w}' y1='{y(0):.1f}' y2='{y(0):.1f}' stroke='#3a3f4b' stroke-dasharray='3 3'/>"
            f"<polyline points='{pts}' fill='none' stroke='#7fb0ff' stroke-width='1.6'/></svg>")



# ============================================================================ my positions (private)
# Source: GitHub secret POSITIONS (CSV text) or a local positions.csv (never committed).
# Columns: ticker,side,entry_date,entry_price,size,stop,note   (entry_price, size, stop, note optional;
#          size = number of shares/units, or an amount like $10000)
# On GitHub the section is encrypted in the page with POSITIONS_PASSWORD (PBKDF2 + AES-GCM) and unlocked in your browser.
def load_positions(path: str | None = None) -> pd.DataFrame:
    txt = os.environ.get("POSITIONS", "").strip()
    src = "secret"
    if not txt:
        fp = path or "positions.csv"
        if not os.path.exists(fp):
            return pd.DataFrame()
        txt, src = open(fp).read(), "file"
    try:
        P = pd.read_csv(io.StringIO(txt), comment="#", skipinitialspace=True, dtype=str).fillna("")
    except Exception:
        print("  ! positions: couldn't read the list (check the CSV format)"); return pd.DataFrame()
    P.columns = [c.strip().lower() for c in P.columns]
    if "ticker" not in P or "entry_date" not in P:
        print("  ! positions: need at least ticker and entry_date columns"); return pd.DataFrame()
    P["ticker"] = P.ticker.str.strip().str.upper()
    P.attrs["source"] = src
    return P

def _num_or_none(x):
    try:
        x = str(x).replace("$", "").replace(",", "").strip()
        return float(x) if x else None
    except ValueError:
        return None

def position_rows(P: pd.DataFrame, prices: dict, df: pd.DataFrame) -> list[dict]:
    out = []
    ideas = df.set_index("ticker") if not df.empty else pd.DataFrame()
    for _, p in P.iterrows():
        t = p.ticker; d_ = prices.get(t)
        side = -1 if str(p.get("side", "long")).strip().lower().startswith("s") else 1
        row = {"ticker": t, "side": "LONG" if side > 0 else "SHORT", "note": p.get("note", "")}
        try:
            ed = pd.Timestamp(p.entry_date).normalize()
        except Exception:
            row["status"] = "bad entry_date"; out.append(row); continue
        if d_ is None or d_.empty:
            row["status"] = "no price data"; out.append(row); continue
        c = d_["Close"].astype(float); c.index = pd.to_datetime(c.index).tz_localize(None) if getattr(c.index, "tz", None) else pd.to_datetime(c.index)
        since = c[c.index >= ed]
        if since.empty:
            row["status"] = "entry date after the last price"; out.append(row); continue
        entry = _num_or_none(p.get("entry_price")) or float(since.iloc[0])
        last_ = float(c.iloc[-1]); ret = side * (last_ / entry - 1)
        pf = price_frame(d_); tm = timing(pf, side)
        stop = _num_or_none(p.get("stop"))
        if stop is None:
            stop = float(tm["stop"]) if tm.get("stop") else entry * (1 - side * 2 * pf["atr"] / entry)
        hit = since[(since - stop) * side < 0]
        size = str(p.get("size", "")).strip()
        units = (_num_or_none(size) / entry) if size.startswith("$") and _num_or_none(size) else _num_or_none(size)
        idea = ideas.loc[t] if (not ideas.empty and t in ideas.index) else None
        tb = ts = None
        if idea is not None and idea.direction == row["side"] and pd.notna(idea.get("target_base")):
            tb, ts = float(idea.target_base), float(idea.target_stretch)
        else:
            rv_ = realized_vol(c, 60)
            if rv_:
                tb = entry * math.exp(side * rv_ * math.sqrt(63 / 252)); ts = entry * math.exp(side * 2 * rv_ * math.sqrt(63 / 252))
        prog = (side * (last_ - entry)) / (side * (tb - entry)) if tb and side * (tb - entry) > 0 else None
        if idea is not None:
            same = (idea.direction == row["side"])
            thesis = (f"{idea.direction} · conviction {idea.conviction:.0f} · {idea.state}" + ("" if same else " · OPPOSITE to your position"))
            thesis_ok = same and bool(idea.qualifies)
        else:
            thesis, thesis_ok = f"not in today's ideas · price state {tm['state']}", tm["state"] not in ("CONTRADICTED",)
        if len(hit):
            act, lvl = f"Exit: closed beyond your stop {fmt_price(stop)} on {hit.index[0]:%d %b}", "bad"
        elif idea is not None and idea.direction != row["side"] and bool(idea.qualifies):
            act, lvl = "Thesis now points the other way: review / exit", "bad"
        elif not thesis_ok:
            act, lvl = "Thesis no longer qualifies: tighten the stop or exit", "warn"
        elif idea is not None and RULES == "v2" and idea.get("regime_fit") == "against":
            act, lvl = "The liquidity regime has turned against this position: cut size or exit", "warn"
        elif (np.busday_count(ed.date(), c.index[-1].date()) >= 30 and (prog is None or prog < 0.25)
              and not (tb and side * (last_ - tb) >= 0)):
            act, lvl = "Time stop: 30 trading days and under a quarter of the way to target. The thesis isn't working yet: consider exiting", "warn"
        elif ts and side * (last_ - ts) >= 0:
            act, lvl = f"Stretch target {fmt_price(ts)} reached: the asymmetry is used up, take most of the profit and trail the rest", "go"
        elif tb and side * (last_ - tb) >= 0:
            act, lvl = (f"Base target {fmt_price(tb)} reached: take partial profits, move the stop to break-even ({fmt_price(entry)})"
                        + (f"; stretch {fmt_price(ts)} still open" if ts else ""), "go")
        else:
            act, lvl = "Hold: thesis intact, stop not hit", "ok"
        row.update(entry=entry, entry_date=ed.date(), last=last_, ret=ret, pnl=(units * side * (last_ - entry)) if units else None,
                   stop=stop, to_stop=side * (last_ / stop - 1), target_base=tb, target_stretch=ts, prog=prog, days=int(np.busday_count(ed.date(), c.index[-1].date())),
                   best=float(side * (since.max() / entry - 1)) if side > 0 else float(side * (since.min() / entry - 1)),
                   thesis=thesis, action=act, lvl=lvl, status="ok")
        out.append(row)
    return out

def positions_html(rows: list[dict]) -> str:
    if not rows: return ""
    col = {"ok": "#9aa0aa", "go": "#3ecf8e", "warn": "#f5c451", "bad": "#ff6b6b"}
    tot = [r["pnl"] for r in rows if r.get("pnl") is not None]
    h = ["<table class='stack'><tr class='hd'><th>Position</th><th>Since entry</th><th>Stop</th><th>Thesis today</th></tr>"]
    for r in rows:
        if r.get("status") != "ok":
            h.append(f"<tr><td><b>{esc(r['ticker'])}</b></td><td class='mut' colspan='3'>{esc(r.get('status', ''))}</td></tr>"); continue
        h.append(f"<tr><td><span class='{'L' if r['side'] == 'LONG' else 'S'}'>{r['side']}</span> <b>{esc(r['ticker'])}</b>"
                 f"<br><span class='mut'>{fmt_price(r['entry'])} on {r['entry_date']:%d %b %Y} · {r['days']} days</span>"
                 + (f"<br><span class='mut'>{esc(r['note'])}</span>" if r.get("note") else "") + "</td>"
                 f"<td class='n'><b class='{'up' if r['ret'] > 0 else 'dn'}'>{r['ret']:+.1%}</b> → {fmt_price(r['last'])}"
                 + (f"<br>{r['pnl']:+,.0f}" if r.get("pnl") is not None else "")
                 + (f"<br><span class='mut'>base {fmt_price(r['target_base'])}" + (f" · {r['prog']:.0%} of the way" if r.get("prog") is not None else "") + "</span>"
                    if r.get("target_base") else "") + "</td>"
                 f"<td class='n'>{fmt_price(r['stop'])}<br><span class='mut'>{r['to_stop']:+.1%} away</span></td>"
                 f"<td>{esc(r['thesis'])}<div style='color:{col[r['lvl']]}'>{esc(r['action'])}</div></td></tr>")
    h.append("</table>")
    if tot:
        h.append(f"<p class='mut'>Total P&amp;L on positions with a size: <b>{sum(tot):+,.0f}</b> (price only, before costs and FX).</p>")
    return "".join(h)

POS_JS = """<script>
async function unlockPos(){var b=document.getElementById('pos-box'),pw=document.getElementById('pos-pw').value,m=document.getElementById('pos-msg');
 try{var u=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0)),e=new TextEncoder();
 var k=await crypto.subtle.importKey('raw',e.encode(pw),'PBKDF2',false,['deriveKey']);
 var key=await crypto.subtle.deriveKey({name:'PBKDF2',salt:u(b.dataset.salt),iterations:200000,hash:'SHA-256'},k,{name:'AES-GCM',length:256},false,['decrypt']);
 var pt=await crypto.subtle.decrypt({name:'AES-GCM',iv:u(b.dataset.iv)},key,u(b.dataset.ct));
 b.innerHTML=new TextDecoder().decode(pt);try{sessionStorage.setItem('pos-pw',pw)}catch(x){}}
 catch(err){m.textContent='Wrong password.'}}
document.addEventListener('DOMContentLoaded',function(){try{var p=sessionStorage.getItem('pos-pw');if(p&&document.getElementById('pos-pw')){document.getElementById('pos-pw').value=p;unlockPos()}}catch(x){}});
</script>"""

def encrypt_html(html_: str, password: str) -> dict:
    import base64, secrets
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    salt, iv = secrets.token_bytes(16), secrets.token_bytes(12)
    key = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=200_000).derive(password.encode())
    ct = AESGCM(key).encrypt(iv, html_.encode(), None)
    b = lambda x: base64.b64encode(x).decode()
    return {"salt": b(salt), "iv": b(iv), "ct": b(ct)}

def positions_section(rows: list[dict], source: str) -> str:
    """Plain for a local file; encrypted (or omitted) when the list came from the GitHub secret."""
    if not rows: return ""
    head = ("<h2 id='positions'>My positions</h2><p class='mut'>Your own trades checked against today's data: P&amp;L, distance to "
            "your stop, and whether the thesis still holds. Not advice.</p>")
    body = positions_html(rows)
    if source == "file":
        return head + body
    pw = os.environ.get("POSITIONS_PASSWORD", "")
    if not pw:
        print("  ! positions: set the POSITIONS_PASSWORD secret - the section is left out so your holdings never appear in public")
        return ""
    try:
        enc = encrypt_html(body, pw)
    except Exception as e_:
        print(f"  ! positions: encryption unavailable ({e_.__class__.__name__}); section left out"); return ""
    return (head + f"<div id='pos-box' class='card' data-salt='{enc['salt']}' data-iv='{enc['iv']}' data-ct='{enc['ct']}'>"
            "<p>🔒 Encrypted. Enter your positions password (it never leaves your browser).</p>"
            "<input id='pos-pw' type='password' style='padding:6px;border-radius:6px;border:1px solid #343a48;background:#0f1115;color:#e6e6e6'"
            " onkeydown=\"if(event.key==='Enter')unlockPos()\"> <button onclick='unlockPos()' style='padding:6px 12px'>Unlock</button>"
            "<span id='pos-msg' class='no' style='margin-left:8px'></span></div>" + POS_JS)


# ============================================================================ trade pitch
# For each best / next-up / against-the-regime idea: the written case, why now, what's priced in, 3-month scenarios
# with market-implied odds, catalysts, risks, what would change the view, how to put it on, and a checklist grade.
PITCH_HORIZON = 63                  # trading days (~3 months)

def scenario_odds(entry: float, stop: float, target: float, vol: float, d: int, days: int = PITCH_HORIZON,
                  n: int = 4000, seed: int = 7) -> dict:
    """Zero-drift (market-implied) simulation on daily closes: chance of hitting the target before the stop,
    the stop first, or neither within the horizon."""
    if not (entry and stop and target and vol) or vol <= 0: return {}
    rng = np.random.default_rng(seed)
    sd = vol / math.sqrt(252)
    z = rng.standard_normal((n, days)) * sd - 0.5 * sd * sd
    paths = entry * np.exp(np.cumsum(z, axis=1))
    up_hit = (paths >= target) if d > 0 else (paths <= target)
    dn_hit = (paths <= stop) if d > 0 else (paths >= stop)
    first_up = np.where(up_hit.any(1), up_hit.argmax(1), days + 1)
    first_dn = np.where(dn_hit.any(1), dn_hit.argmax(1), days + 1)
    win, loss = first_up < first_dn, first_dn < first_up
    neither = ~(win | loss)
    end_ret = d * (paths[neither, -1] / entry - 1) if neither.any() else np.array([0.0])
    return {"p_target": float(win.mean()), "p_stop": float(loss.mean()), "p_time": float(neither.mean()),
            "time_ret": float(np.mean(end_ret)), "move_1m": vol * math.sqrt(21 / 252)}

_PHRASES = [
    ("Next-year EPS estimate", lambda v, x: f"next-year earnings estimates {'raised' if x > 0 else 'cut'} {v.lstrip('+-')} in 90 days"),
    ("Analyst ratings trend", lambda v, x: f"analysts {'upgrading' if x > 0 else 'downgrading'}"),
    ("Revenue growth", lambda v, x: f"revenue {'growing' if x > 0 else 'shrinking'} {v.lstrip('+-')} a year"),
    ("Operating margin", lambda v, x: f"operating margin {'up' if x > 0 else 'down'} {v.lstrip('+-')}"),
    ("Forward EPS vs trailing", lambda v, x: f"forward earnings {v} versus the last 12 months"),
    ("Relative strength", lambda v, x: f"{'beating' if x > 0 else 'lagging'} its index by {v.lstrip('+-')} over 3 months"),
    ("Insider open-market buying", lambda v, x: f"insiders buying with their own money ({v})"),
    ("Sector:", lambda v, x: f"its sector {'leading' if 'Leading' in v else 'lagging'} the market"),
]

def _num_in(v: str):
    import re
    m = re.search(r"[-+]?\d+(\.\d+)?", str(v).replace(",", ""))
    return float(m.group(0)) if m else 0.0

def fact_phrase(e: dict) -> str:
    for pre, fn in _PHRASES:
        if e["label"].startswith(pre):
            try: return fn(str(e["value"]), _num_in(e["value"]))
            except Exception: break
    return f"{e['label'].split(' (')[0].lower()}: {e['value']}"

REGIME_KEYS = ("Fed ", "Yield curve", "Real ", "US net liquidity", "Net liquidity", "Global ", "High-yield", "Credit spreads",
               "Financial conditions", "Funding stress", "Dollar index", "M2 ", "Liquidity regime")

def build_pitch(r, R: dict, prices: dict, df: pd.DataFrame, opt: dict | None, earn, events: list, sc: pd.DataFrame | None) -> dict:
    d = 1 if r.direction == "LONG" else -1
    E = json.loads(r.evidence) if isinstance(r.evidence, str) else []
    regime_lines = [e for e in E if e["label"].startswith(REGIME_KEYS)]
    own = [e for e in E if e not in regime_lines]
    pro = sorted([e for e in own if e["vote"] == d], key=lambda e: -e.get("w", 1) * e.get("s", 1))
    con = sorted([e for e in own if e["vote"] == -d], key=lambda e: -e.get("w", 1) * e.get("s", 1))
    entry, stop = float(r.entry), float(r.stop)
    risk = abs(entry - stop) / entry
    tb_ = r.get("target_base")
    if tb_ is not None and not pd.isna(tb_) and d * (tb_ / entry - 1) > 0:
        target = float(tb_); room = d * (target / entry - 1)
        ts_ = r.get("target_stretch"); stretch = float(ts_) if ts_ is not None and not pd.isna(ts_) else target
        basis = r.get("target_basis") if isinstance(r.get("target_basis"), str) else ""
    else:
        rv0 = r.get("rv") if r.get("rv") and not pd.isna(r.get("rv")) else 0.3
        target = entry * math.exp(d * rv0 * math.sqrt(63 / 252)); room = d * (target / entry - 1); stretch = entry * math.exp(d * 2 * rv0 * math.sqrt(63 / 252))
        basis = "3-month 1σ move"
    up_s = d * (stretch / entry - 1)
    G = room / risk if risk else None                       # asymmetry: upside per 1 of downside
    # volatility: options market first, realised otherwise
    vol, vol_src = None, ""
    if opt and opt.get("iv"):
        vol, vol_src = float(opt["iv"]), f"implied vol {opt['iv']:.0%} from the options market"
    else:
        p_ = prices.get(r.ticker)
        rv = realized_vol(p_["Close"], 60) if p_ is not None else None
        if rv: vol, vol_src = rv, f"realised vol {rv:.0%} (60 days)"
    odds = scenario_odds(entry, stop, target, vol or 0.3, d)
    be = 1 / (1 + G) if G else None
    hist = None
    if sc is not None and not sc.empty and "group" in sc:
        band = "80-100" if r.conviction >= 80 else "60-79" if r.conviction >= 60 else "40-59"
        row = sc[sc.group == f"Conviction {band}"]
        for h in (63, 21):
            if len(row) and f"n{h}" in row and pd.notna(row.iloc[0].get(f"n{h}")) and row.iloc[0][f"n{h}"] >= 20:
                hist = (float(row.iloc[0][f"hit{h}"]), int(row.iloc[0][f"n{h}"]), "3 months" if h == 63 else "1 month"); break
    # what's priced in
    priced = []
    if r.asset_class == "Stocks":
        tm_, n_a = r.get("target_mean"), r.get("n_analysts")
        if tm_ and not pd.isna(tm_) and r.price:
            up = tm_ / r.price - 1
            priced.append(f"Analysts' average target {fmt_price(tm_)} ({up:+.0%} from here, {int(n_a) if n_a and not pd.isna(n_a) else '?'} analysts)"
                          + (": the Street is already below the price, upside needs estimates to keep rising" if d > 0 and up < 0 else
                             ": the Street still sees upside, a short needs estimates to fall" if d < 0 and up > 0.15 else ""))
        pe = r.get("fwd_pe")
        if pe and not pd.isna(pe) and pe > 0:
            key = "industry" if isinstance(r.get("industry"), str) else "sector"
            peers = df[(df[key] == r.get(key)) & (df.ticker != r.ticker) & (df.fwd_pe > 0)].fwd_pe if key in df and "fwd_pe" in df else pd.Series(dtype=float)
            if len(peers) >= 3:
                med = float(peers.median()); rel = pe / med
                priced.append(f"Forward P/E {pe:.1f} vs {med:.1f} for {len(peers)} {key} peers ({rel:.1f}×)"
                              + (": priced for strong growth, little room for a miss" if d > 0 and rel > 1.5 else
                                 ": already cheap versus peers, the easy part of a short may be done" if d < 0 and rel < 0.7 else ""))
            else:
                priced.append(f"Forward P/E {pe:.1f}")
        si = r.get("short_float")
        if si and not pd.isna(si):
            priced.append(f"Short interest {si:.0%} of float" + (": crowded, a squeeze can hit a short hard" if d < 0 and si >= 0.10 else
                                                                  ": shorts covering could add fuel" if d > 0 and si >= 0.10 else ""))
    for e in E:
        if "positioning" in e["label"].lower():
            priced.append(f"{e['label']}: {e['value']}" + (" (crowded the same way)" if e["vote"] == -d else ""))
    if r.asset_class == "Bonds" and R.get("priced") is not None:
        priced.append(f"The 2-year is {R['priced']:+.2f}pp versus Fed funds: the market already prices {'hikes' if R['priced'] > 0 else 'cuts'}")
    # catalysts inside the horizon
    horizon_end = dt.date.today() + dt.timedelta(days=91)
    cats = []
    if earn and dt.date.today() <= earn <= horizon_end:
        cats.append(f"Earnings {earn:%a %d %b} ({(earn - dt.date.today()).days} days)")
    elif r.asset_class == "Stocks":
        cats.append("A quarterly earnings report very likely falls inside 3 months (date not confirmed)")
    cats += [f"{n_} {d_:%a %d %b}" for d_, n_, k in events if d_ <= horizon_end][:4]
    # risks
    risks = [f"Against: {fact_phrase(e)}" for e in con[:3]]
    lab = R.get("label")
    if (lab == "OFF" and d > 0) or (lab == "ON" and d < 0):
        risks.append(f"Goes against the liquidity regime ({lab}): {'tight money tends to punish longs' if d > 0 else 'easy money tends to squeeze shorts'}")
    if earn and dt.date.today() <= earn <= horizon_end:
        risks.append(f"Earnings can gap the price straight through the stop: the loss can be bigger than the planned {risk:.1%}")
    if r.get("ext_atr") is not None and not pd.isna(r.get("ext_atr")) and r.ext_atr > 2:
        risks.append(f"Extended: {r.ext_atr:.1f} ATR from the 50-day average, a pullback first is likely")
    b_ = r.get("beta")
    if b_ and not pd.isna(b_) and b_ > 1.5:
        risks.append(f"High beta ({b_:.1f}): swings with the market more than most")
    if isinstance(r.get("trade_flags"), str) and r.trade_flags:
        risks.append("Tradability: " + r.trade_flags)
    corr_note = None
    others = df[df.best_idea & (df.ticker != r.ticker)]
    p_ = prices.get(r.ticker)
    if p_ is not None and len(others):
        x = d * p_["Close"].pct_change().iloc[-126:]; best_c = (None, 0)
        for _, o in others.iterrows():
            q = prices.get(o.ticker)
            if q is None: continue
            y = (1 if o.direction == "LONG" else -1) * q["Close"].pct_change().iloc[-126:]
            c_ = x.corr(y)
            if pd.notna(c_) and abs(c_) > abs(best_c[1]): best_c = (o["name"], c_)
        if best_c[0] is not None:
            corr_note = (best_c[0], best_c[1])
            if best_c[1] >= 0.6: risks.append(f"Moves with another pick ({best_c[0]}, correlation {best_c[1]:.2f}): partly the same bet")
    if not risks:
        risks.append("No specific red flags in the data: the main risk is a market-wide move" + (f" (beta {b_:.1f})" if b_ and not pd.isna(b_) else ""))
    # change my mind
    mind = [f"A daily close {'below' if d > 0 else 'above'} {fmt_price(stop)} (the stop)"]
    mind += [f"If {fact_phrase(e)} reverses" for e in pro[:2]]
    if regime_lines and any(e["vote"] == d for e in regime_lines):
        mind.append(f"Liquidity turning {'tight (regime OFF)' if d > 0 else 'easy (regime ON)'}")
    if r.state == "EARLY":
        mind.append(f"No close {'above' if d > 0 else 'below'} {fmt_price(entry)} within about 4 weeks: the setup has gone stale")
    # implementation
    rmult = REGIME_RISK.get(r.get("regime_fit"), 1.0) if RULES == "v2" else 1.0
    risk_b = RISK_PER_IDEA * (rmult or 1.0)
    units = (ACCOUNT_SIZE * risk_b) / abs(entry - stop) if entry != stop else 0
    ncap = position_notional_cap(r.get("rv"))
    capped = units * entry > ncap * ACCOUNT_SIZE
    if capped:
        units = ncap * ACCOUNT_SIZE / entry
    impl = [f"Size: {units:,.0f} {'shares' if r.asset_class == 'Stocks' else 'units'} ≈ {fmt_cap_plain(units * entry)} notional "
            f"({units * entry / ACCOUNT_SIZE:.0%} of {fmt_cap_plain(ACCOUNT_SIZE)})"
            + (f": capped at {ncap:.0%} of the account{' (volatility budget)' if ncap < TRADE['max_notional'] else ''}, so the stop costs {units * abs(entry - stop) / ACCOUNT_SIZE:.1%} instead of {risk_b:.1%}"
               if capped else f", so the stop costs {risk_b:.1%} of the account" + (" (half risk: the regime is NEUTRAL)" if rmult == 0.5 else ""))]
    if opt and opt.get("kind"):
        impl.append(f"Options alternative: {opt['kind']} on {opt['und']}, {opt['dte']} days, max loss ${opt['max_loss']:,.0f} per contract"
                    + (f", {opt['contracts']} contract{'s' if opt['contracts'] != 1 else ''} within the 1% budget" if opt.get("contracts") else "")
                    + (f"; at the base target it makes ${opt['gain_at_target']:,.0f} per contract ({opt['payoff_opt']:.1f} : 1)"
                       if opt.get("payoff_opt") is not None and opt["gain_at_target"] > 0 else "")
                    + (". This is a high-probability trade, not an asymmetric one: the stock (or a debit spread) keeps the asymmetry"
                       if opt.get("credit") and (opt.get("payoff_opt") or 0) < 2 else ""))
    if r.state == "EARLY":
        impl.insert(0, f"Wait for a daily close {'above' if d > 0 else 'below'} {fmt_price(entry)}; set an alert, don't anticipate")
    # checklist
    aligned = (lab == "ON" and d > 0) or (lab == "OFF" and d < 0)
    against = (lab == "OFF" and d > 0) or (lab == "ON" and d < 0)
    crowded = (r.asset_class == "Stocks" and d < 0 and r.get("short_float") and not pd.isna(r.get("short_float")) and r.short_float >= 0.10) \
              or any("positioning" in e["label"].lower() and e["vote"] == -d for e in E)
    earn_soon = earn is not None and 0 <= (earn - dt.date.today()).days <= 5
    checks = [
        ("Thesis", "pass" if r.conviction >= 60 else "soft", f"conviction {r.conviction:.0f}, {int(r.n_for)} for / {int(r.n_against)} against"),
        ("Timing", "pass" if r.state in ("FRESH", "CONFIRMED") else "soft", r.state.lower()),
        ("Regime fit", "pass" if aligned else "soft" if not against else "fail", f"{'with' if aligned else 'against' if against else 'neutral to'} the {lab} regime"),
        ("Asymmetry", "pass" if G and G >= TRADE["min_payoff"] else "soft" if G and G >= 2 else "fail",
         f"risk {risk:.1%} to make {room:.0%} ({G:.1f} : 1)" if G else "n/a"),
        ("Tradable", "pass" if r.get("tradable", True) else "fail", r.get("trade_flags") or "liquid, borrowable"),
        ("No earnings in 5 days", "fail" if earn_soon else "pass", f"earnings {earn:%d %b}" if earn else "none known"),
        ("Not crowded", "soft" if crowded else "pass", "crowded" if crowded else "positioning not stretched"),
        ("Independent", "soft" if corr_note and corr_note[1] >= 0.6 else "pass", f"max correlation {corr_note[1]:.2f} with {corr_note[0]}" if corr_note else "no overlap"),
    ]
    fails = sum(1 for c in checks if c[1] == "fail"); softs = sum(1 for c in checks if c[1] == "soft")
    grade = "C" if fails >= 2 or not r.get("tradable", True) else "B" if fails == 1 or softs >= 3 else "A" if softs <= 1 else "B"
    # the written pitch
    verb = "Buy" if d > 0 else "Short"
    how = (f"at about {fmt_price(entry)}" if r.state != "EARLY" else f"on a daily close {'above' if d > 0 else 'below'} {fmt_price(entry)}")
    case = [fact_phrase(e) for e in pro[:3]]
    case_txt = (", ".join(case[:-1]) + (" and " if len(case) > 1 else "") + case[-1]) if case else "the evidence lines up"
    reg_txt = (f", and liquidity is {'easy' if lab == 'ON' else 'tight'} (regime {lab})" if aligned else
               f"; note it runs against the {lab} liquidity regime" if against else "")
    ds_ = int(r.days_since) if pd.notna(r.get("days_since")) else None
    why_now = {"FRESH": (f"Price confirmed the view {'today' if ds_ == 0 else f'{ds_} days ago' if ds_ else 'recently'}, so the move is young."),
               "CONFIRMED": f"Price has confirmed for {int(r.days_since) if pd.notna(r.get('days_since')) else 'several'} days and still has room.",
               "EARLY": "The case is ready but price hasn't confirmed yet: this is a plan, not a position."}.get(r.state, "")
    odds_txt = (f" Market-implied odds of reaching the target before the stop: {odds['p_target']:.0%} (stop first {odds['p_stop']:.0%}, "
                f"neither in 3 months {odds['p_time']:.0%}); it breaks even at a {be:.0%} hit rate." if odds and be else "")
    text = (f"{verb} {r['name']} ({r.ticker}) {how}. The case: {case_txt}{reg_txt}. {why_now} "
            f"Risk {risk:.1%} (stop {fmt_price(stop)}) to make {room:.0%} (base target {fmt_price(target)}, from {basis or 'volatility'}), "
            f"{up_s:.0%} in the stretch case: {G:.1f} : 1.{odds_txt}"
            + (f" Similar past trades (backtest, {int(r.ev_n)} comparable): {r.p_target:.0%} reached the target first, {r.p_stop:.0%} the stop; "
               f"expected value after costs {r.ev:+.1%}, {r.ev_cons:+.1%} after a safety margin." if pd.notna(r.get("ev")) else ""))
    return {"text": text, "case": pro, "con": con, "regime_lines": regime_lines, "why_now": why_now, "priced": priced, "cats": cats,
            "risks": risks, "mind": mind, "impl": impl, "checks": checks, "grade": grade, "odds": odds, "be": be, "G": G,
            "target": target, "stretch": stretch, "up_s": up_s, "basis": basis, "risk": risk, "room": room, "vol_src": vol_src, "hist": hist, "tags": r.get("tags")}

def fmt_cap_plain(v: float) -> str:
    return f"${v / 1e6:,.1f}m" if v >= 1e6 else f"${v:,.0f}"

def pitch_html(p: dict, r, open_: bool = False, title: str | None = None) -> str:
    if not p: return ""
    d = 1 if r.direction == "LONG" else -1
    gcol = {"A": "#3ecf8e", "B": "#f5c451", "C": "#ff6b6b"}[p["grade"]]
    li = lambda xs: "<ul class='pl'>" + "".join(f"<li>{esc(x)}</li>" for x in xs) + "</ul>" if xs else "<p class='mut'>–</p>"
    case = "".join(f"<li><span class='ok'>✓</span> {esc(fact_phrase(e))} {strength_cell(e).replace('<td', '<span').replace('</td>', '</span>')}</li>" for e in p["case"])
    if p["regime_lines"]:
        agree = sum(1 for e in p["regime_lines"] if e["vote"] == d); n_ = len(p["regime_lines"])
        txt_ = (("the liquidity regime supports this direction" if agree else "the liquidity regime works against it") if n_ == 1
                else f"liquidity: {agree} of {n_} inputs support this direction")
        case += f"<li><span class='{'ok' if agree * 2 >= n_ else 'no'}'>{'✓' if agree * 2 >= n_ else '✗'}</span> {txt_}</li>"
    o = p["odds"]
    one_r = ACCOUNT_SIZE * RISK_PER_IDEA
    scen = ""
    if o:
        k_ = one_r / p["risk"]                                  # $ per 100% move at 1% risk
        scen = ("<table class='mon'><tr><th>3-month scenario</th><th class='n'>Market odds</th><th class='n'>Result</th><th class='n'>P&amp;L at 1% risk</th></tr>"
                f"<tr><td><span class='ok'>Bull</span>: base target {fmt_price(p['target'])} first</td><td class='n'>{o['p_target']:.0%}</td><td class='n'>{p['room']:+.0%}</td><td class='n'>{p['room'] * k_:+,.0f}</td></tr>"
                + (f"<tr><td><span class='mut'>Base</span>: neither in 3 months</td><td class='n'>{o['p_time']:.0%}</td><td class='n'>{o['time_ret']:+.0%} avg</td><td class='n'>{o['time_ret'] * k_:+,.0f}</td></tr>"
                   if o["p_time"] >= 0.02 else f"<tr><td><span class='mut'>Base</span>: neither in 3 months</td><td class='n'>{o['p_time']:.0%}</td><td class='n'>–</td><td class='n'>–</td></tr>") +
                f"<tr><td><span class='no'>Bear</span>: stop first</td><td class='n'>{o['p_stop']:.0%}</td><td class='n'>{-p['risk']:+.1%}</td><td class='n'>{-one_r:+,.0f}</td></tr></table>"
                + (f"<p class='mut'>Stretch case: {fmt_price(p['stretch'])} ({p['up_s']:+.0%}, {p['up_s'] * k_:+,.0f}). Upside from: {esc(p['basis'])}.</p>" if p.get("basis") else "") +
                f"<p class='mut'>Odds use {esc(p['vol_src'])} with no drift: what the market prices if nobody has an edge. "
                f"At {p['G']:.1f} : 1 the trade breaks even if it's right only <b>{p['be']:.0%}</b> of the time; that's the point of asymmetry."
                + (f" Historically, {p['hist'][0]:.0%} of ideas with this conviction were right after {p['hist'][2]} ({p['hist'][1]} ideas)." if p.get("hist")
                   else " The scorecard will show the real hit rate once it has 20+ ideas per conviction band.")
                + f" Typical 1-month move: ±{o['move_1m']:.0%}.</p>")
    checks = "".join(f"<tr><td>{esc(k)}</td><td style='color:{ {'pass': '#3ecf8e', 'soft': '#f5c451', 'fail': '#ff6b6b'}[v] }'>{ {'pass': '✓', 'soft': '~', 'fail': '✗'}[v] }</td>"
                     f"<td class='mut'>{esc(why)}</td></tr>" for k, v, why in p["checks"])
    head = title or f"Full pitch · grade {p['grade']}"
    return (f"<details class='pitch'{' open' if open_ else ''}><summary>{esc(head)}</summary>"
            f"<p class='ptext'>{esc(p['text'])}</p>"
            f"<div class='pgrid'><div><h4>The case</h4><ul class='pl'>{case}</ul></div>"
            f"<div><h4>Why now</h4><p>{esc(p['why_now'])}</p>{('<p>' + tag_chips(p['tags']) + '</p>') if tag_chips(p['tags']) else ''}"
            f"<h4>What's priced in</h4>{li(p['priced'])}</div></div>"
            f"<h4>Scenarios</h4>{scen}"
            f"<div class='pgrid'><div><h4>Catalysts (next 3 months)</h4>{li(p['cats'])}<h4>Risks</h4>{li(p['risks'])}</div>"
            f"<div><h4>What would change my mind</h4>{li(p['mind'])}<h4>How to put it on</h4>{li(p['impl'])}</div></div>"
            f"<h4>Checklist <span style='color:{gcol}'>grade {p['grade']}</span></h4><table class='mon'>{checks}</table>"
            "<p class='mut' style='font-size:11px'>Generated from data, not investment advice. Check the news and the chart before acting.</p></details>")

# ============================================================================ tabbed layout
TABS = [("today", "Today"), ("markets", "Markets"), ("themes", "Themes"), ("crypto", "Crypto"), ("ideas", "All ideas"), ("score", "Score & rules")]
TAB_OF = {"positions": "today", "changes": "today", "best": "today", "next": "today", "markets": "markets", "regime": "markets",
          "themes": "themes", "crypto": "crypto", "all": "ideas", "moves": "ideas", "score": "score", "alerts": "score"}
TODAY_ORDER = ["positions", "changes", "best", "next"]
TAB_JS = """<script>
(function(){document.documentElement.classList.add('js');
function show(id,scroll){var t=document.getElementById('tab-'+id);if(!t)return;
 document.querySelectorAll('section.tab').forEach(function(s){s.classList.toggle('on',s===t)});
 document.querySelectorAll('.tabs a[data-tab]').forEach(function(a){a.classList.toggle('on',a.dataset.tab===id)});
 if(scroll!==false)window.scrollTo(0,0);try{history.replaceState(null,'','#'+id)}catch(e){}}
function go(hash){var el=document.getElementById(hash);if(!el)return false;var t=el.closest('section.tab');
 if(t&&!t.classList.contains('on'))show(t.id.slice(4),false);var d=el.closest('details');while(d){d.open=true;d=d.parentElement.closest('details')}
 setTimeout(function(){el.scrollIntoView({block:'start'});window.scrollBy(0,-56)},10);return true}
document.addEventListener('click',function(e){var a=e.target.closest('a');if(!a)return;
 if(a.dataset.tab){e.preventDefault();show(a.dataset.tab);return}
 var h=a.getAttribute('href')||'';if(h.charAt(0)==='#'&&h.length>1){if(go(h.slice(1)))e.preventDefault()}});
var h0=location.hash.slice(1);if(h0&&document.getElementById('tab-'+h0))show(h0,false);else if(!(h0&&go(h0)))show('today',false);
var b=document.getElementById('totop');window.addEventListener('scroll',function(){b.style.display=window.scrollY>900?'block':'none'});
b.addEventListener('click',function(){window.scrollTo({top:0,behavior:'smooth'})});})();
</script>"""

def tabify(page: str, stamp: str = "") -> str:
    """Rearrange the single-page report into tabs (Today first). Works without JavaScript too (shows everything)."""
    import re
    page = re.sub(r"(<h2 id='\w+'>)\d+ · ", r"\1", page)                       # tabs replace section numbers
    m0 = re.search(r"<h2 id='", page)
    if not m0: return page
    tail_at = page.rfind("<div class='rules'>")
    end_at = page.rfind("</div></body></html>")
    head, body = page[:m0.start()], page[m0.start():(tail_at if tail_at > 0 else end_at)]
    method = page[tail_at:end_at] if tail_at > 0 else ""
    chunks, ids = {}, []
    marks = list(re.finditer(r"<h2 id='(\w+)'>", body))
    for i, mk in enumerate(marks):
        cid = mk.group(1); ids.append(cid)
        chunks[cid] = body[mk.start(): marks[i + 1].start() if i + 1 < len(marks) else len(body)]
    # fold the long reference blocks
    def fold_h3(html_, skip=()):
        parts = re.split(r"(<h3>[^<]+</h3>)", html_)
        out = parts[0]
        for j in range(1, len(parts), 2):
            title = re.sub("<[^>]+>", "", parts[j]); content = parts[j + 1] if j + 1 < len(parts) else ""
            out += (parts[j] + content) if title in skip else f"<details class='fold'><summary>{title}</summary>{content}</details>"
        return out
    if "crypto" in chunks: chunks["crypto"] = fold_h3(chunks["crypto"], skip=("Warnings",))
    if "themes" in chunks: chunks["themes"] = fold_h3(chunks["themes"], skip=("Sector rotation", "Radar: industries heating up"))
    # header: drop the old anchor menu, keep title + glance + how-to-read
    head = re.sub(r"<nav class='nav'>.*?</nav>", "", head, flags=re.S)
    glance_at = head.find("<div class='card glance'")
    top, today_lead = (head[:glance_at], head[glance_at:]) if glance_at >= 0 else (head, "")
    how = ""
    mh = re.search(r"<details class='fold'><summary>How to read this report</summary>.*?</details>", today_lead, flags=re.S)
    if mh:
        how, today_lead = mh.group(0), today_lead.replace(mh.group(0), "")
    tabs_, tab_of_, today_ = (REGIME_TABS, REGIME_TAB_OF, REGIME_TODAY) if MODE == "regime" else (TABS, TAB_OF, TODAY_ORDER)
    bar = ("<nav class='tabs'>" + "".join(f"<a href='#{k}' data-tab='{k}'>{v}</a>" for k, v in tabs_)
           + ("" if MODE == "regime" else "<a href='premarket.html' class='ext'>Pre-market ↗</a>") + "</nav>")
    secs = []
    for k, _ in tabs_:
        if k == "today":
            inner = today_lead + "".join(chunks.get(c, "") for c in today_) + how
        else:
            inner = "".join(chunks[c] for c in ids if tab_of_.get(c) == k)
            if k == "score": inner += method
        secs.append(f"<section class='tab' id='tab-{k}'>{inner}</section>")
    extra_ids = [c for c in ids if c not in tab_of_]                              # anything new lands in All ideas / Today
    if extra_ids:
        j_ = 4 if MODE != "regime" else 0
        secs[j_] = secs[j_].replace("</section>", "".join(chunks[c] for c in extra_ids) + "</section>")
    stamp_html = f"<div class='mut' style='font-size:12px'>{esc(stamp)}</div>" if stamp else ""
    return (top + stamp_html + bar + "".join(secs) + "<button id='totop' aria-label='Back to top'>↑</button>"
            + TAB_JS + "</div></body></html>")

# ============================================================================ markets monitor: compute
def monitor_tickers() -> list[str]:
    """Yahoo tickers the monitor needs (incl. fallbacks and calc legs that aren't FRED keys)."""
    out = []
    for row in MONITOR:
        src, ident = row[2], row[3]
        if src == "y":
            out.append(ident)
        elif src == "calc":
            out += [x for x in ident[1:3] if x not in FRED]
        if len(row) > 5:
            out.append(row[5])
    return sorted(set(out))

def _mon_series(ident, macro, prices):
    if ident in macro and isinstance(macro[ident], pd.Series):
        return macro[ident].dropna()
    if ident in prices:
        return prices[ident]["Close"].dropna()
    return None

def build_monitor(macro: dict, prices: dict) -> list[dict]:
    rows = []
    for row in MONITOR:
        grp, label, src, ident, unit = row[:5]
        s = None
        if src == "calc":
            op, a, b = ident[:3]; k = ident[3] if len(ident) > 3 else 1
            sa, sb = _mon_series(a, macro, prices), _mon_series(b, macro, prices)
            if sa is not None and sb is not None:
                sa, sb = sa.align(sb, join="inner")
                s = (sa - sb if op == "-" else sa / sb) * k
        else:
            s = _mon_series(ident, macro, prices)
        if len(row) > 5:                                  # Yahoo fallback: use it if FRED is missing or older
            alt = _mon_series(row[5], macro, prices)
            if alt is not None and not alt.empty and (s is None or s.empty or alt.index[-1].normalize() > s.index[-1].normalize()):
                s = alt
        if s is None or len(s.dropna()) < 5:
            rows.append({"group": grp, "label": label, "unit": unit, "last": None}); continue
        s = s.dropna(); s = s[~s.index.duplicated(keep="last")]
        lastv, lastd = float(s.iloc[-1]), s.index[-1]
        def ago(days):
            p = s[s.index <= lastd - pd.Timedelta(days=days)]
            return None if p.empty else float(p.iloc[-1])
        prev_year = s[s.index.year < lastd.year]
        refs = {"d1": float(s.iloc[-2]), "w1": ago(7), "m1": ago(30),
                "ytd": float(prev_year.iloc[-1]) if not prev_year.empty else None}
        def chg(ref):
            if ref is None:
                return None
            if unit == "px":
                return lastv / ref - 1 if ref else None
            return (lastv - ref) * (100 if unit == "yld" else 1)
        yr = s[s.index > lastd - pd.Timedelta(days=365)]
        lo, hi = float(yr.min()), float(yr.max())
        rows.append({"group": grp, "label": label, "unit": unit, "last": lastv, "date": lastd, "d1abs": lastv - float(s.iloc[-2]),
                     **{k: chg(v) for k, v in refs.items()},
                     "lo": lo, "hi": hi, "pos": (lastv - lo) / (hi - lo) if hi > lo else None,
                     "spark": s[s.index > lastd - pd.Timedelta(days=92)]})
    return rows

def monitor_csv(rows: list[dict], path: str):
    keep = ["group", "label", "unit", "last", "date", "d1", "w1", "m1", "ytd", "lo", "hi"]
    pd.DataFrame([{k: r.get(k) for k in keep} for r in rows]).to_csv(path, index=False)

# ============================================================================ themes: spot a sector trend early
# A theme is a basket of stocks that share one driver (memory chips, AI power, gold miners ...).
# Each run builds an equal-weight index per basket and checks four gates:
#   1 Driver     analysts raising next-year EPS across the basket (Yahoo EPS trend)
#   2 Price      basket above a rising 50-day, beating the S&P 500 over 3 months, RS line above its 50-day,
#                and most members above their own 50-day (breadth)
#   3 Behaviour  on the S&P 500's down days the basket falls less (bad news doesn't break it)
#   4 Exit flags stretched, breadth fading near the high, the leader cracking, relative strength rolling over
# Edit THEMES freely: (key, name, ETF or None, members, driver note). Korean tickers (.KS) work on Yahoo.
THEMES = [
    ("memory", "Memory chips", None, ["MU", "SNDK", "WDC", "STX", "000660.KS", "005930.KS"], "AI demand vs memory supply, contract prices"),
    ("ai_chips", "AI compute chips", "SMH", ["NVDA", "AVGO", "AMD", "TSM", "MRVL", "ARM"], "AI capex, accelerator demand"),
    ("chip_equip", "Chip equipment", None, ["ASML", "AMAT", "LRCX", "KLAC", "TER"], "Fab spending cycle"),
    ("optical", "Optical & networking", None, ["COHR", "LITE", "ANET", "CIEN", "FN", "CRDO", "CLS"], "Data-centre bandwidth"),
    ("power", "AI power & grid", None, ["VRT", "ETN", "GEV", "PWR", "VST", "CEG"], "Data-centre power demand"),
    ("nuclear", "Nuclear & uranium", "URA", ["CCJ", "OKLO", "SMR", "LEU", "BWXT"], "Baseload power, uranium supply"),
    ("software", "Software & cloud", "IGV", ["MSFT", "ORCL", "CRM", "NOW", "SNOW", "DDOG", "PLTR"], "AI monetisation in software"),
    ("cyber", "Cybersecurity", "CIBR", ["CRWD", "PANW", "ZS", "FTNT", "NET", "OKTA"], "Security spending"),
    ("megacaps", "AI megacaps", None, ["AAPL", "MSFT", "AMZN", "GOOGL", "META"], "Cash flow + AI platforms"),
    ("quantum", "Quantum computing", None, ["IONQ", "RGTI", "QBTS", "QUBT"], "Speculative tech theme"),
    ("space", "Space", None, ["RKLB", "ASTS", "LUNR", "PL", "RDW"], "Launch, satellites, defence space"),
    ("defense", "Defence", "ITA", ["LMT", "RTX", "NOC", "GD", "LHX", "KTOS"], "Defence budgets, conflict"),
    ("crypto_eq", "Crypto stocks", None, ["COIN", "MSTR", "HOOD", "MARA", "RIOT", "CLSK", "IREN"], "Bitcoin and crypto volumes"),
    ("gold_miners", "Gold miners", "GDX", ["NEM", "AEM", "KGC", "WPM", "FNV", "AU"], "Gold price, real yields"),
    ("copper", "Copper miners", "COPX", ["FCX", "SCCO", "TECK"], "Copper supply, electrification"),
    ("oil", "Oil & gas", "XLE", ["XOM", "CVX", "COP", "OXY", "EOG", "SLB"], "Crude price, supply"),
    ("banks", "Big banks", "KBE", ["JPM", "BAC", "C", "WFC", "GS", "MS"], "Curve, credit, capital markets"),
    ("homebuilders", "Homebuilders", "XHB", ["DHI", "LEN", "PHM", "TOL", "NVR"], "Mortgage rates"),
    ("biotech", "Biotech", "XBI", ["VRTX", "REGN", "AMGN", "GILD", "ALNY"], "Rates, M&A, pipelines"),
    ("obesity", "Obesity drugs", None, ["LLY", "NVO", "VKTX"], "GLP-1 demand"),
    ("china_net", "China internet", "KWEB", ["BABA", "PDD", "JD", "BIDU", "0700.HK"], "China policy, stimulus"),
    ("travel", "Travel", None, ["BKNG", "ABNB", "RCL", "CCL", "EXPE", "DAL"], "Consumer spending on travel"),
    ("brokers", "Brokers & fintech", None, ["HOOD", "SCHW", "IBKR", "SOFI", "NU"], "Retail trading activity, rates"),
]
THEME_STAGE_ORDER = {"EMERGING": 0, "STRONG": 1, "STRETCHED": 2, "LATE": 3, "WATCH": 4, "NEUTRAL": 5, "WEAK": 6}
THEME_STAGE_TEXT = {
    "EMERGING": "Just entered gate 2: price and breadth confirmed within the last 30 trading days",
    "STRONG": "Established trend: gate 2 held for over 30 trading days, few warning flags",
    "STRETCHED": "Trend intact but far above its 50-day: wait for a pullback before adding",
    "LATE": "Trend intact but two or more exit flags: tighten stops, don't start new positions",
    "WATCH": "Building: above its 50-day and gaining on the S&P 500, not yet confirmed",
    "NEUTRAL": "No clear trend",
    "WEAK": "Below its 200-day or lagging the S&P 500 badly",
}

def theme_tickers() -> list[str]:
    out = []
    for _, _, etf, mem, _ in THEMES:
        out += mem + ([etf] if etf else [])
    return sorted(set(out))

def load_eps_revisions(tickers: list[str]) -> dict[str, float]:
    """Next-year EPS estimate now vs 90 days ago (Yahoo). Light: one call per stock, failures skipped."""
    yf = _setup_yfinance("trade_ideas_output")
    out = {}
    for n, t in enumerate(tickers, 1):
        try:
            tk = yf.Ticker(t)
            et = tk.get_eps_trend() if hasattr(tk, "get_eps_trend") else tk.eps_trend
            if et is not None and len(et):
                row = et.loc["+1y"] if "+1y" in et.index else et.iloc[-1]
                now_, then_ = float(row["current"]), float(row["90daysAgo"])
                if then_ and not np.isnan(now_) and not np.isnan(then_) and abs(then_) > 1e-9:
                    out[t] = now_ / abs(then_) - np.sign(then_)
        except Exception:
            pass
        if n % 20 == 0:
            print(f"  theme EPS revisions {n}/{len(tickers)}")
            time.sleep(0.5)
    return out

def _basket(prices: dict, members: list[str]) -> tuple[pd.Series | None, list[str]]:
    rets, have = [], []
    for t in members:
        d = prices.get(t)
        if d is None or len(d) < 210:
            continue
        c = d["Close"].astype(float)
        c = c[~c.index.duplicated()]
        c.index = pd.to_datetime(c.index).tz_localize(None).normalize()
        rets.append(c.pct_change().clip(-0.5, 0.5).rename(t)); have.append(t)
    if len(have) < 2:
        return None, have
    r = pd.concat(rets, axis=1).sort_index()
    idx = r.mean(axis=1, skipna=True).fillna(0)
    return 100 * (1 + idx).cumprod(), have

def build_themes(prices: dict, eps: dict | None = None) -> pd.DataFrame:
    eps = eps or {}
    spy = prices.get("SPY")
    if spy is None:
        return pd.DataFrame()
    s = spy["Close"].astype(float).copy(); s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
    s = s[~s.index.duplicated()]
    rows = []
    for key, name, etf, members, driver in THEMES:
        b, have = _basket(prices, members)
        if b is None:
            continue
        b = b[b.index >= s.index[0]]
        sp = s.reindex(b.index).ffill()
        ok = sp.notna(); b, sp = b[ok], sp[ok]
        if len(b) < 210:
            continue
        ma50, ma200 = b.rolling(50).mean(), b.rolling(200).mean()
        p, m50, m200 = b.iloc[-1], ma50.iloc[-1], ma200.iloc[-1]
        ret = lambda x, n: float(x.iloc[-1] / x.iloc[-1 - n] - 1) if len(x) > n else None
        r1, r3, r6 = ret(b, 21), ret(b, 63), ret(b, 126)
        rs = b / sp
        rs50 = rs.rolling(50).mean()
        rs3, rs6 = (r3 - ret(sp, 63)) if r3 is not None else None, (r6 - ret(sp, 126)) if r6 is not None else None
        rs_hi = bool(rs.iloc[-10:].max() >= 0.995 * rs.iloc[-252:].max())
        rs_drop20 = float(rs.iloc[-1] / rs.iloc[-21] - 1)
        rising = bool(m50 > ma50.iloc[-21])
        trend = bool(p > m50 and m50 > m200 and rising)
        above = ((b - ma50) > 0).astype(int)
        cross = above[(above == 1) & (above.shift() == 0)]
        age = int((b.index > cross.index[-1]).sum()) if (p > m50 and len(cross)) else None
        hi52 = float(b.iloc[-252:].max())
        # breadth and leader
        st = []
        for t in have:
            d = prices[t]; c = d["Close"].astype(float)
            m = c.rolling(50).mean().iloc[-1]; m2 = c.rolling(200).mean().iloc[-1]
            r3m = float(c.iloc[-1] / c.iloc[-64] - 1) if len(c) > 64 else np.nan
            usd = not t.endswith((".KS", ".HK"))
            atrp = price_frame(d)["atr"] / float(c.iloc[-1]) if float(c.iloc[-1]) else np.nan
            st.append({"atrp": atrp, "t": t, "a50": c.iloc[-1] > m, "a200": c.iloc[-1] > m2, "near": c.iloc[-1] >= 0.95 * float(d["High"].iloc[-252:].max()),
                       "r3": r3m, "dv": dollar_volume(d) if usd else np.nan})
        S = pd.DataFrame(st)
        breadth50, breadth200, near_hi = S.a50.mean(), S.a200.mean(), S.near.mean()
        atr_med = float(S.atrp.median()) if S.atrp.notna().any() else np.nan
        ext = float((p / m50 - 1) / atr_med) if atr_med and np.isfinite(atr_med) else 0.0   # gap to the 50-day in members' typical ATRs
        liq = S[S.dv.notna()]
        pool = liq[liq.dv >= liq.dv.median()] if len(liq) >= 2 else S
        lead = pool.sort_values("r3", ascending=False).iloc[0] if len(pool) else None
        most = liq.sort_values("dv", ascending=False).iloc[0].t if len(liq) else None
        # behaviour on S&P 500 down days (last 63 sessions)
        br, sr = b.pct_change().iloc[-63:], sp.pct_change().iloc[-63:]
        dd = sr < -0.01
        if dd.sum() < 3:
            dd = sr < -0.005
        resil = float((br[dd] - sr[dd]).mean()) if dd.sum() >= 2 else None
        # driver: EPS revisions
        revs = [eps[t] for t in have if t in eps and np.isfinite(eps[t])]
        rev_avg = float(np.median(revs)) if revs else None
        rev_up = float(np.mean([v > 0.01 for v in revs])) if revs else None
        g1 = None if rev_avg is None or len(revs) < 2 else bool(rev_avg > 0.03 and rev_up >= 0.6)
        g2 = bool(trend and (rs3 or 0) > 0 and rs.iloc[-1] > rs50.iloc[-1] and breadth50 >= 0.6)
        g3 = None if resil is None else bool(resil > 0)
        flags = []
        if ext > 3 or (m200 and p / m200 - 1 > 0.40):      # same 3-ATR rule as single ideas, using members' median ATR
            flags.append("Stretched: far above the 50-day")
        if p >= 0.97 * hi52 and breadth50 < 0.5:
            flags.append(f"Breadth fading: index near its high but only {breadth50:.0%} of members above their 50-day")
        if lead is not None and g2 and not lead.a50:
            flags.append(f"Leader cracking: {lead.t} closed below its 50-day")
        if trend and rs_drop20 < -0.03:
            flags.append(f"Relative strength rolling over: {rs_drop20:+.1%} vs S&P 500 in 20 days")
        if g1 is False and rev_avg is not None and rev_avg < 0:
            flags.append("Analysts cutting EPS while price holds up")
        stretched = any(f.startswith("Stretched") for f in flags)
        if g2:
            others = len([f for f in flags if not f.startswith("Stretched")])
            stage = "LATE" if others >= 2 else ("STRETCHED" if stretched else ("EMERGING" if age is not None and age <= 30 else "STRONG"))
        elif p < m200 or ((rs3 or 0) < -0.10 and p < m50):
            stage = "WEAK"
        elif p > m50 and (rs.iloc[-1] > rs50.iloc[-1] or (rs3 or 0) > 0):
            stage = "WATCH"
        else:
            stage = "NEUTRAL"
        gates = sum(1 for g in (g1, g2, g3) if g)
        rows.append({"key": key, "theme": name, "etf": etf or "", "driver": driver, "members": " ".join(have), "n": len(have),
                     "stage": stage, "gates": gates, "g1": g1, "g2": g2, "g3": g3,
                     "r1": r1, "r3": r3, "r6": r6, "rs3": rs3, "rs6": rs6, "rs_high": rs_hi, "trend_age": age, "ext": ext,
                     "breadth50": breadth50, "breadth200": breadth200, "near_high": near_hi, "resilience": resil,
                     "eps_rev": rev_avg, "eps_up": rev_up, "eps_n": len(revs),
                     "leader": lead.t if lead is not None else "", "leader_r3": float(lead.r3) if lead is not None else None,
                     "most_traded": most or "", "warnings": " | ".join(flags), "spark": [float(x) for x in b.iloc[-126:].values]})
    if not rows:
        return pd.DataFrame()
    T = pd.DataFrame(rows)
    T["score"] = T.rs3.rank(pct=True).fillna(0) + T.rs6.rank(pct=True).fillna(0) + T.breadth50.fillna(0) + T.gates * 0.5
    T["o"] = T.stage.map(THEME_STAGE_ORDER)
    return T.sort_values(["o", "score"], ascending=[True, False]).drop(columns="o").reset_index(drop=True)

def theme_changes(T: pd.DataFrame, prev_path: str) -> pd.DataFrame:
    T = T.copy(); T["change"] = ""; T["prev_stage"] = ""
    if not os.path.exists(prev_path) or T.empty:
        return T
    try:
        P = pd.read_csv(prev_path).set_index("key")["stage"]
    except Exception:
        return T
    in2 = {"EMERGING", "STRONG", "STRETCHED", "LATE"}
    for i, r in T.iterrows():
        was = P.get(r.key)
        if not isinstance(was, str):
            continue
        T.at[i, "prev_stage"] = was
        if r.stage in in2 and was not in in2:
            T.at[i, "change"] = "ENTERED"
        elif was in in2 and r.stage not in in2:
            T.at[i, "change"] = "BROKE"
        elif r.stage == "LATE" and was != "LATE":
            T.at[i, "change"] = "LATE"
    return T

def theme_spark(v: list, w=90, h=24) -> str:
    if not v or len(v) < 2:
        return ""
    lo, hi = min(v), max(v); hi = hi if hi > lo else lo + 1
    pts = " ".join(f"{1 + (w - 2) * i / (len(v) - 1):.1f},{1 + (h - 2) * (1 - (x - lo) / (hi - lo)):.1f}" for i, x in enumerate(v))
    col = "#3ecf8e" if v[-1] >= v[0] else "#ff6b6b"
    return f"<svg width='{w}' height='{h}'><polyline fill='none' stroke='{col}' stroke-width='1.5' points='{pts}'/></svg>"

def themes_section(T: pd.DataFrame, num: int, had_prev: bool, sectors: pd.DataFrame | None = None, radar: str = "") -> str:
    h = [f"<h2 id='themes'>{num} · Themes: which sector trends are starting</h2>", sectors_html(sectors), radar,
         "<h3>Theme baskets</h3>"
         "<p class='mut'>Equal-weight baskets of stocks that share one driver. Gate 1 driver: analysts raising next-year EPS "
         "(median +3% over 90 days, 60%+ of members). Gate 2 price: basket above a rising 50-day, beating the S&amp;P 500 over 3 months, "
         "relative strength above its 50-day, 60%+ of members above their 50-day. Gate 3 behaviour: falls less than the S&amp;P 500 on its down days. "
         "Flags are exit warnings. Trade the leader, on the daily chart, and don't flip direction while the trend holds.</p>"]
    if T is None or T.empty:
        return "".join(h) + "<p class='mut'>No theme data.</p>"
    em = T[T.stage == "EMERGING"]
    ch = T[T.change.astype(bool)] if had_prev and "change" in T else T.iloc[0:0]
    box = []
    if not em.empty:
        box.append("<b>Just entered gate 2:</b> " + ", ".join(f"<a href='#th-{r.key}'>{esc(r.theme)}</a> (leader {esc(r.leader)})" for _, r in em.iterrows()))
    if not ch.empty:
        lab = {"ENTERED": "entered gate 2", "BROKE": "dropped out of gate 2", "LATE": "turned late-stage"}
        box.append("<b>Since last run:</b> " + "; ".join(f"{esc(r.theme)} {lab[r.change]} ({esc(r.prev_stage)} → {esc(r.stage)})" for _, r in ch.iterrows()))
    if box:
        h.append("<div class='card' style='margin-bottom:12px'>" + "<br>".join(box) + "</div>")
    gate = lambda g: "<span class='ok'>✓</span>" if g is True else ("<span class='no'>✗</span>" if g is False else "<span class='mut'>–</span>")
    rows_ = []
    for _, r in T.iterrows():
        eps_txt = f"{r.eps_rev:+.1%} ({r.eps_up:.0%} up, {int(r.eps_n)})" if pd.notna(r.eps_rev) else "–"
        age = f" · {int(r.trend_age)}d above 50-day" if pd.notna(r.trend_age) else ""
        rows_.append(
            f"<tr id='th-{r.key}'><td><b>{esc(r.theme)}</b>{f' <span class=mut>{esc(r.etf)}</span>' if r.etf else ''}"
            f"<br><span class='badge {r.stage}'>{r.stage}</span>" + (f"<span class='badge NEW'>{r.change}</span>" if r.get("change") else "")
            + f"<br><span class='mut'>{esc(r.driver)}</span></td>"
            f"<td>{theme_spark(r.spark)}<br><span class='mut'>3m {pct(r.r3, 0)} · vs S&amp;P {pct(r.rs3, 0)}{' · RS at 52w high' if r.rs_high else ''}</span></td>"
            f"<td class='mut'>1 {gate(r.g1)} 2 {gate(r.g2)} 3 {gate(r.g3)}<br>EPS rev {eps_txt}<br>"
            f"Breadth {r.breadth50:.0%} &gt;50d · {r.near_high:.0%} near high<br>Down days {pct(r.resilience, 2) if pd.notna(r.resilience) else '–'} vs S&amp;P{age}</td>"
            f"<td>Leader <b>{esc(r.leader)}</b> {pct(r.leader_r3, 0)}<br><span class='mut'>Most traded {esc(r.most_traded)}<br>{esc(r.members)}</span></td>"
            f"<td class='{'no' if r['warnings'] else 'mut'}'>{esc(r['warnings']).replace(' | ', '<br>') or 'none'}</td></tr>")
    h.append("<div class='tw'><table class='stack'><tr class='hd'><th>Theme</th><th>6 months · relative strength</th><th>Gates</th><th>Leader</th><th>Exit flags</th></tr>"
             + "".join(rows_) + "</table></div>")
    h.append("<details class='fold'><summary>Stages</summary><p class='mut'>" + "<br>".join(
        f"<span class='badge {k}'>{k}</span>{esc(v)}" for k, v in THEME_STAGE_TEXT.items()) + "</p>"
        "<p class='mut'>Edit the THEMES list in trade_ideas.py to add or change baskets. Saved each run as data/themes.csv.</p></details>")
    return "".join(h)

# ============================================================================ crypto: regime, sectors, leaders, positioning
# Data: Hyperliquid public API (prices, funding, open interest; reachable from GitHub's US runners, unlike Binance/Bybit).
# Falls back to Yahoo prices (no funding/OI) if Hyperliquid fails. Optional BTC dominance from CoinGecko.
# Rules it applies (from a discretionary crypto trader's playbook):
#   regime first: BTC above/below its daily MA120, trend vs range (averages converging = wait), weekly MA30
#   trade the strongest leader of the strongest sector, not the laggards
#   read positioning: funding and open-interest change tell you who is crowded and who is fuel
#   keep leverage low: liquidation must sit beyond ~3 ATR; BTC/ETH max 5x, alts max 3x
HL_URL = "https://api.hyperliquid.xyz/info"
CRYPTO_MIN_OI = 20e6     # $ open interest to count as liquid enough for the leader board
CRYPTO_THIN_OI = 10e6    # below this: thin, easy to push around
CRYPTO_LEV_CAP = {"BTC": 5, "ETH": 5}   # everything else: 3
CRYPTO_SECTORS = [   # Hyperliquid perp names (k = 1,000 units). Unknown names are skipped, so edit freely.
    ("majors", "Majors", ["BTC", "ETH"]),
    ("l1", "Layer 1s", ["SOL", "AVAX", "SUI", "APT", "NEAR", "ADA", "TON", "SEI", "TRX"]),
    ("payments", "Payments & old coins", ["XRP", "LTC", "BCH", "XLM"]),
    ("exchange", "Exchange & perp DEX", ["BNB", "HYPE", "ASTER"]),
    ("meme", "Memes", ["DOGE", "kPEPE", "kBONK", "kSHIB", "WIF", "POPCAT", "FARTCOIN", "PENGU", "TRUMP"]),
    ("ai", "AI", ["FET", "RENDER", "TAO", "WLD", "VIRTUAL", "AIXBT"]),
    ("defi", "DeFi", ["UNI", "AAVE", "CRV", "LDO", "ENA", "PENDLE", "MKR", "ONDO"]),
    ("privacy", "Privacy", ["ZEC", "XMR", "DASH"]),
    ("storage", "Storage & infra", ["FIL", "AR", "LINK"]),
    ("l2", "Layer 2s", ["ARB", "OP", "STRK", "POL"]),
]
CRYPTO_YAHOO = {"BTC": "BTC-USD", "ETH": "ETH-USD", "SOL": "SOL-USD", "XRP": "XRP-USD", "DOGE": "DOGE-USD", "BNB": "BNB-USD",
                "ADA": "ADA-USD", "LINK": "LINK-USD", "AVAX": "AVAX-USD", "LTC": "LTC-USD", "BCH": "BCH-USD", "TRX": "TRX-USD",
                "XLM": "XLM-USD", "DOT": "DOT-USD", "UNI": "UNI7083-USD", "AAVE": "AAVE-USD", "FIL": "FIL-USD", "ZEC": "ZEC-USD",
                "XMR": "XMR-USD", "DASH": "DASH-USD", "NEAR": "NEAR-USD", "LDO": "LDO-USD", "CRV": "CRV-USD"}
CRYPTO_REGIME_TEXT = {
    "UPTREND": "BTC above a rising MA120. Trade breakouts and the strongest leaders; don't short tops in a bull trend.",
    "RANGE": "Averages converging, narrow range. This grinds accounts down: stay flat or trade small range edges, and wait for the breakout.",
    "MIXED": "No clean trend. Small size, quick exits, only the clearest leaders.",
    "DOWNTREND": "BTC below a falling MA120. Don't bottom-fish. Shorts are fast in, fast out on weakness; cut when it turns strong.",
}

def _post_json(url: str, payload: dict, timeout: int = 20):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

def _sector_coins() -> list[str]:
    return sorted({c for _, _, cs in CRYPTO_SECTORS for c in cs})

def _drop_partial(d: pd.DataFrame) -> pd.DataFrame:
    """Keep completed daily candles only (today's UTC candle is still forming)."""
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    return d[d.index < today] if len(d) and d.index[-1] >= today else d

def load_hyperliquid(days: int = 420) -> dict:
    meta, ctxs = _post_json(HL_URL, {"type": "metaAndAssetCtxs"})
    rows = []
    for u, c in zip(meta["universe"], ctxs):
        if u.get("isDelisted"):
            continue
        px = float(c.get("markPx") or 0)
        if not px:
            continue
        rows.append({"coin": u["name"], "price": px, "prev": float(c.get("prevDayPx") or px),
                     "funding_apr": float(c.get("funding") or 0) * 24 * 365,
                     "oi_usd": float(c.get("openInterest") or 0) * px, "vol24": float(c.get("dayNtlVlm") or 0),
                     "max_lev_venue": u.get("maxLeverage")})
    ctx = pd.DataFrame(rows).set_index("coin")
    want = set(_sector_coins()) | set(ctx[ctx.oi_usd >= CRYPTO_MIN_OI].index) | {"BTC", "ETH"}
    want = [c for c in ctx.index if c in want]
    end = int(time.time() * 1000); start = end - days * 86_400_000
    candles = {}
    for i, coin in enumerate(want, 1):
        try:
            k = _post_json(HL_URL, {"type": "candleSnapshot", "req": {"coin": coin, "interval": "1d", "startTime": start, "endTime": end}})
            if k:
                d = pd.DataFrame(k)
                d.index = pd.to_datetime(d["t"], unit="ms").dt.normalize()
                d = d.rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"})[["Open", "High", "Low", "Close", "Volume"]].astype(float)
                d["Volume"] = d["Volume"] * d["Close"]          # base units -> $ notional
                candles[coin] = _drop_partial(d[~d.index.duplicated()])
        except Exception:
            pass
        time.sleep(0.15)
        if i % 25 == 0:
            print(f"  crypto candles {i}/{len(want)}")
    return {"source": "Hyperliquid perps", "ctx": ctx, "candles": candles}

def load_crypto_yahoo(out_dir: str) -> dict:
    px = load_prices_live(list(CRYPTO_YAHOO.values()), out_dir, quiet=True)
    candles = {c: _drop_partial(px[t].assign(Volume=px[t]["Volume"].astype(float))) for c, t in CRYPTO_YAHOO.items() if t in px}
    ctx = pd.DataFrame([{"coin": c, "price": float(d["Close"].iloc[-1]), "prev": float(d["Close"].iloc[-2]),
                         "funding_apr": np.nan, "oi_usd": np.nan, "vol24": float(d["Volume"].iloc[-1])} for c, d in candles.items()]).set_index("coin")
    return {"source": "Yahoo Finance (no funding or open interest)", "ctx": ctx, "candles": candles}

def load_btc_dominance() -> float | None:
    try:
        return float(_get_json("https://api.coingecko.com/api/v3/global", timeout=12)["data"]["market_cap_percentage"]["btc"]) / 100
    except Exception:
        return None

def load_crypto(out_dir: str) -> dict:
    try:
        data = load_hyperliquid()
        if len(data["candles"]) < 5:
            raise RuntimeError("too few Hyperliquid candles")
    except Exception as e:
        print(f"  Hyperliquid unavailable ({type(e).__name__}); using Yahoo crypto prices")
        try:
            data = load_crypto_yahoo(out_dir)
        except Exception:
            return {}
    data["dominance"] = load_btc_dominance()
    return data

def demo_crypto(seed: int = 7) -> dict:
    rng = np.random.default_rng(seed + 101)
    idx = pd.date_range(end=pd.Timestamp.today().normalize() - pd.Timedelta(days=1), periods=420, freq="D")
    coins = _sector_coins() + ["DOT", "INJ", "TIA", "JUP"]
    candles, rows = {}, []
    for c in coins:
        vol = 0.03 if c in ("BTC", "ETH") else rng.uniform(0.045, 0.09)
        r = rng.normal(rng.normal(0.0008, 0.002), vol, len(idx))
        close = (60000 if c == "BTC" else rng.uniform(0.5, 300)) * np.exp(np.cumsum(r))
        hi, lo = close * (1 + np.abs(rng.normal(0, vol / 2, len(idx)))), close * (1 - np.abs(rng.normal(0, vol / 2, len(idx))))
        v = rng.lognormal(17 if c in ("BTC", "ETH") else 15, 0.4, len(idx))
        candles[c] = pd.DataFrame({"Open": close, "High": hi, "Low": lo, "Close": close, "Volume": v}, index=idx)
        oi = 5e9 if c == "BTC" else (2e9 if c == "ETH" else float(rng.lognormal(17.3, 1.1)))
        rows.append({"coin": c, "price": float(close[-1]) * (1 + rng.normal(0, 0.01)), "prev": float(close[-1]),
                     "funding_apr": float(rng.normal(0.10, 0.18)), "oi_usd": oi, "vol24": float(v[-1])})
    return {"source": "DEMO (synthetic)", "ctx": pd.DataFrame(rows).set_index("coin"), "candles": candles, "dominance": 0.58}

def _oi_history(ctx: pd.DataFrame, path: str, today: dt.date) -> pd.DataFrame:
    """Append today's open interest snapshot; return the history (last 120 days). One row per coin per day."""
    snap = ctx[["oi_usd", "funding_apr", "price"]].dropna(subset=["oi_usd"]).reset_index().assign(date=today.isoformat())
    try:
        H = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=snap.columns)
    except Exception:
        H = pd.DataFrame(columns=snap.columns)
    H = pd.concat([H[H.date != today.isoformat()], snap], ignore_index=True)
    H = H[pd.to_datetime(H.date) >= pd.Timestamp(today) - pd.Timedelta(days=120)]
    if not snap.empty:
        H.to_csv(path, index=False)
    return H

def _oi_change(H: pd.DataFrame, coin: str, today: dt.date, days: int):
    h = H[H.coin == coin]
    if h.empty:
        return None
    d = pd.to_datetime(h.date)
    now_ = h[d == pd.Timestamp(today)]
    past = h[d <= pd.Timestamp(today) - pd.Timedelta(days=days)]
    if now_.empty or past.empty:
        return None
    a, b = float(now_.oi_usd.iloc[-1]), float(past.sort_values("date").oi_usd.iloc[-1])
    return a / b - 1 if b else None

def build_crypto(data: dict, hist_path: str | None, today: dt.date | None = None) -> dict:
    if not data or "BTC" not in data.get("candles", {}):
        return {}
    today = today or dt.datetime.now(dt.timezone.utc).date()
    ctx, C = data["ctx"], data["candles"]
    H = _oi_history(ctx, hist_path, today) if hist_path and ctx["oi_usd"].notna().any() else pd.DataFrame(columns=["coin", "date", "oi_usd"])
    sector_of = {c: name for _, name, cs in CRYPTO_SECTORS for c in cs}
    btc = C["BTC"]["Close"]
    ret = lambda s, n: float(s.iloc[-1] / s.iloc[-1 - n] - 1) if len(s) > n else None
    b7, b30, b90 = ret(btc, 7), ret(btc, 30), ret(btc, 90)
    rows = []
    for coin, d in C.items():
        if len(d) < 35 or coin not in ctx.index:
            continue
        c, hgh, low, v = d["Close"], d["High"], d["Low"], d["Volume"]
        p = float(c.iloc[-1])
        ma = lambda n: float(c.rolling(n).mean().iloc[-1]) if len(c) >= n else None
        m50, m120, m200 = ma(50), ma(120), ma(200)
        tr = pd.concat([hgh - low, (hgh - c.shift()).abs(), (low - c.shift()).abs()], axis=1).max(axis=1)
        atrp = float(tr.iloc[-20:].mean() / p)
        r7, r30, r90 = ret(c, 7), ret(c, 30), ret(c, 90)
        breakout = bool(p > float(hgh.iloc[-31:-1].max()))
        vsurge = float(v.iloc[-1] / v.iloc[-31:-1].mean()) if v.iloc[-31:-1].mean() > 0 else None
        x = ctx.loc[coin]
        chg1 = x.price / x.prev - 1 if x.prev else None
        oi1, oi7 = _oi_change(H, coin, today, 1), _oi_change(H, coin, today, 7)
        fund = float(x.funding_apr) if pd.notna(x.funding_apr) else None
        oi = float(x.oi_usd) if pd.notna(x.oi_usd) else None
        read = ""
        if chg1 is not None and oi1 is not None and abs(oi1) >= 0.02:
            read = {(1, 1): "New longs", (1, -1): "Short covering", (-1, 1): "New shorts", (-1, -1): "Long liquidation"}[(1 if chg1 >= 0 else -1, 1 if oi1 > 0 else -1)]
        tags = []
        if breakout and (vsurge or 0) >= 1.5:
            tags.append("BREAKOUT")
        elif breakout:
            tags.append("NEW 30D HIGH")
        if fund is not None and fund > 0.40:
            tags.append("CROWDED LONGS")
        if fund is not None and fund < 0 and (r7 or 0) > 0.10:
            tags.append("SQUEEZE FUEL")
        if oi is not None and oi < CRYPTO_THIN_OI:
            tags.append("THIN")
        cap = CRYPTO_LEV_CAP.get(coin, 3)
        lev = max(1.0, min(cap, math.floor(10 / (3 * atrp)) / 10)) if atrp else 1.0
        rows.append({"coin": coin, "sector": sector_of.get(coin, ""), "price": float(x.price), "chg1": chg1,
                     "r7": r7, "r30": r30, "r90": r90,
                     "rs7": (r7 - b7) if r7 is not None and b7 is not None else None,
                     "rs30": (r30 - b30) if r30 is not None and b30 is not None else None,
                     "rs90": (r90 - b90) if r90 is not None and b90 is not None else None,
                     "above50": m50 is not None and p > m50, "above120": None if m120 is None else p > m120,
                     "vs120": (p / m120 - 1) if m120 else None, "breakout": breakout, "vsurge": vsurge, "atrp": atrp,
                     "funding_apr": fund, "oi_usd": oi, "oi1": oi1, "oi7": oi7, "read": read, "tags": " ".join(tags), "max_lev": lev})
    D = pd.DataFrame(rows).set_index("coin")
    liquid = D[(D.oi_usd >= CRYPTO_MIN_OI) | D.oi_usd.isna()]
    # ---- regime (BTC)
    bc, bh, bl = btc, C["BTC"]["High"], C["BTC"]["Low"]
    ma120s = bc.rolling(120).mean()
    p = float(bc.iloc[-1]); m120 = float(ma120s.iloc[-1]) if len(bc) >= 120 else None
    m200 = float(bc.rolling(200).mean().iloc[-1]) if len(bc) >= 200 else None
    rising = m120 is not None and len(ma120s.dropna()) > 21 and m120 > float(ma120s.iloc[-21])
    wk = bc.resample("W").last(); wma30 = float(wk.rolling(30).mean().iloc[-1]) if len(wk) >= 30 else None
    rng20 = float(bh.iloc[-20:].max() / bl.iloc[-20:].min() - 1)
    conv = abs(float(bc.rolling(20).mean().iloc[-1]) / float(bc.rolling(50).mean().iloc[-1]) - 1)
    if rng20 < 0.12 and conv < 0.02:
        label = "RANGE"
    elif m120 and p > m120 and rising:
        label = "UPTREND"
    elif m120 and p < m120 and not rising:
        label = "DOWNTREND"
    else:
        label = "MIXED"
    eb = (C["ETH"]["Close"] / bc).dropna() if "ETH" in C else None
    eth_btc30 = ret(eb, 30) if eb is not None else None
    w = liquid.oi_usd.fillna(0)
    fund_w = float((liquid.funding_apr.fillna(0) * w).sum() / w.sum()) if w.sum() > 0 else None
    regime = {"label": label, "text": CRYPTO_REGIME_TEXT[label], "btc": p, "vs120": (p / m120 - 1) if m120 else None, "ma120": m120,
              "ma120_rising": rising, "vs200": (p / m200 - 1) if m200 else None, "vs_wma30": (p / wma30 - 1) if wma30 else None,
              "range20": rng20, "converge": conv, "eth_btc30": eth_btc30, "dominance": data.get("dominance"),
              "breadth50": float(liquid.above50.mean()) if len(liquid) else None,
              "breadth120": float(liquid.above120.dropna().mean()) if liquid.above120.notna().any() else None,
              "funding_w": fund_w, "n_liquid": len(liquid), "source": data.get("source", "")}
    # ---- sectors
    srows = []
    for key, name, cs in CRYPTO_SECTORS:
        have = [c for c in cs if c in C and len(C[c]) >= 35]
        if not have:
            continue
        r = pd.concat([C[c]["Close"].pct_change().clip(-0.6, 0.6).rename(c) for c in have], axis=1).mean(axis=1).fillna(0)
        bsk = 100 * (1 + r).cumprod()
        s7, s30 = ret(bsk, 7), ret(bsk, 30)
        m50b = float(bsk.rolling(50).mean().iloc[-1]) if len(bsk) >= 50 else None
        m120b = float(bsk.rolling(120).mean().iloc[-1]) if len(bsk) >= 120 else None
        sub = D.loc[[c for c in have if c in D.index]]
        br = float(sub.above50.mean()) if len(sub) else None
        rs30 = (s30 - b30) if s30 is not None and b30 is not None and key != "majors" else None
        rs7 = (s7 - b7) if s7 is not None and b7 is not None and key != "majors" else None
        pool = sub[(sub.oi_usd >= CRYPTO_THIN_OI) | sub.oi_usd.isna()]
        lead = pool.sort_values("r30", ascending=False).index[0] if len(pool) else ""
        oi7s = sub.oi7.dropna()
        above = m50b is not None and bsk.iloc[-1] > m50b
        if key == "majors":
            stage = "BENCHMARK"
        elif (rs30 or 0) > 0 and (br or 0) >= 0.6 and above:
            stage = "LEADING"
        elif (rs7 or 0) > 0 and above:
            stage = "IMPROVING"
        elif m120b and bsk.iloc[-1] < m120b and (rs30 or 0) < 0:
            stage = "WEAK"
        else:
            stage = "LAGGING"
        srows.append({"key": key, "sector": name, "stage": stage, "members": " ".join(have), "r7": s7, "r30": s30, "rs7": rs7, "rs30": rs30,
                      "breadth50": br, "leader": lead, "leader_r30": float(D.loc[lead, "r30"]) if lead in D.index and pd.notna(D.loc[lead, "r30"]) else None,
                      "funding_apr": float(sub.funding_apr.mean()) if sub.funding_apr.notna().any() else None,
                      "oi7": float(oi7s.median()) if len(oi7s) else None, "spark": [float(x) for x in bsk.iloc[-90:].values]})
    S = pd.DataFrame(srows)
    if not S.empty:
        S["o"] = S.stage.map({"LEADING": 0, "IMPROVING": 1, "LAGGING": 2, "WEAK": 3, "BENCHMARK": 4})
        S = S.sort_values(["o", "rs30"], ascending=[True, False]).drop(columns="o").reset_index(drop=True)
    # ---- leader board: liquid coins ranked on relative strength vs BTC
    L = liquid.drop(index=[c for c in ("BTC",) if c in liquid.index]).copy()
    if not L.empty:
        L["score"] = L.rs30.rank(pct=True).fillna(0) + L.rs90.rank(pct=True).fillna(0) * 0.5 + L.rs7.rank(pct=True).fillna(0) * 0.5 \
                     + L.breakout.astype(float) * 0.5 + L.above120.map(lambda v: 1.0 if v is True or v == 1 else 0.0) * 0.5
        L = L.sort_values("score", ascending=False)
    crowded = D[D.tags.str.contains("CROWDED")].sort_values("funding_apr", ascending=False)
    thin = D[D.tags.str.contains("THIN") & (D.r7.abs() > 0.25)]
    liqd = L.head(15)[L.head(15).read == "Long liquidation"] if not L.empty else L
    return {"regime": regime, "coins": D, "sectors": S, "leaders": L, "crowded": crowded, "thin": thin, "liquidating": liqd,
            "has_oi_hist": bool(D.oi1.notna().any())}

def _ma120_txt(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    return "above" if bool(v) else "below"

def crypto_section(X: dict, num: int, evs: list | None = None) -> str:
    h = [f"<h2 id='crypto'>{num} · Crypto: regime, sectors, leaders</h2>"]
    if not X:
        return "".join(h) + "<p class='mut'>Crypto data unavailable this run.</p>"
    R, S, L = X["regime"], X["sectors"], X["leaders"]
    col = {"UPTREND": "ON", "DOWNTREND": "OFF", "RANGE": "NEUTRAL", "MIXED": "NEUTRAL"}[R["label"]]
    f = lambda v, d=1: pct(v, d) if v is not None else "–"
    near = [f"{n} in {k} day{'s' if k != 1 else ''}" for _, n, k in (evs or []) if k <= 3]
    h.append(f"<div class='card'><div class='regime'><span class='big {col}' style='font-size:28px'>{R['label']}</span>"
             f"<span>BTC {fmt_price(R['btc'])} · {f(R['vs120'])} vs daily MA120 ({'rising' if R['ma120_rising'] else 'falling'}) · "
             f"{f(R['vs200'])} vs MA200 · {f(R['vs_wma30'])} vs weekly MA30</span></div>"
             f"<p>{esc(R['text'])}</p>"
             f"<div class='strip'><span><b>20-day range</b> {R['range20']:.0%}</span><span><b>MA20 vs MA50</b> {R['converge']:.1%} apart</span>"
             f"<span><b>ETH/BTC 30d</b> {f(R['eth_btc30'])}</span>"
             + (f"<span><b>BTC dominance</b> {R['dominance']:.1%}</span>" if R.get("dominance") else "")
             + (f"<span><b>Alts above 50-day</b> {R['breadth50']:.0%}</span>" if R.get("breadth50") is not None else "")
             + (f"<span><b>Alts above MA120</b> {R['breadth120']:.0%}</span>" if R.get("breadth120") is not None else "")
             + (f"<span><b>Funding (OI-weighted)</b> {R['funding_w']:+.0%} a year</span>" if R.get("funding_w") is not None else "")
             + "</div>"
             + (f"<p style='color:#f5c451'>⚠ {esc('; '.join(near))}: no heavy leverage into the release; take some profit first.</p>" if near else "")
             + f"<p class='mut'>Source: {esc(R['source'])} · {R['n_liquid']} perps with ≥ ${CRYPTO_MIN_OI / 1e6:.0f}m open interest.</p></div>")
    # sectors
    if not S.empty:
        hot = S[S.stage == "LEADING"]
        if len(hot):
            h.append("<p><b>Leading sectors:</b> " + ", ".join(f"{esc(r.sector)} (leader {esc(r.leader)})" for _, r in hot.iterrows())
                     + ". <span class='mut'>Trade the leader, not the laggards waiting to catch up.</span></p>")
        rows_ = "".join(
            f"<tr><td><b>{esc(r.sector)}</b><br><span class='badge {r.stage}'>{r.stage}</span></td>"
            f"<td>{theme_spark(r.spark)}<br><span class='mut'>7d {f(r.r7, 0)} · 30d {f(r.r30, 0)}</span></td>"
            f"<td class='mut'>vs BTC 7d {f(r.rs7, 0)} · 30d {f(r.rs30, 0)}<br>Breadth {r.breadth50:.0%} above 50-day"
            + (f"<br>Funding {r.funding_apr:+.0%}/yr" if pd.notna(r.funding_apr) else "") + (f" · OI 7d {f(r.oi7, 0)}" if pd.notna(r.oi7) else "") + "</td>"
            f"<td>Leader <b>{esc(r.leader)}</b> {f(r.leader_r30, 0)}<br><span class='mut'>{esc(r.members)}</span></td></tr>"
            for _, r in S.iterrows())
        h.append("<h3>Sectors</h3><div class='tw'><table class='stack'><tr class='hd'><th>Sector</th><th>90 days</th><th>Strength</th><th>Leader</th></tr>"
                 + rows_ + "</table></div>")
    # leaders
    if not L.empty:
        def tagh(t):
            cls = {"BREAKOUT": "FRESH", "NEW": "CONFIRMED", "CROWDED": "STRETCHED", "SQUEEZE": "EARLY", "THIN": "CONTRADICTED"}
            out = []
            for tg in ("BREAKOUT", "NEW 30D HIGH", "CROWDED LONGS", "SQUEEZE FUEL", "THIN"):
                if tg in t:
                    out.append(f"<span class='badge {cls[tg.split()[0]]}'>{tg}</span>")
            return "".join(out)
        rows_ = "".join(
            f"<tr><td><b>{esc(c)}</b> <span class='mut'>{esc(r.sector)}</span><br>{tagh(r.tags)}</td>"
            f"<td class='n'>{fmt_price(r.price)}<br><span class='{'up' if (r.chg1 or 0) >= 0 else 'dn'}'>{f(r.chg1)}</span></td>"
            f"<td class='mut'>vs BTC 7d {f(r.rs7, 0)} · 30d {f(r.rs30, 0)} · 90d {f(r.rs90, 0)}<br>"
            f"{_ma120_txt(r.above120)} MA120 ({f(r.vs120, 0)})"
            + (f" · volume {r.vsurge:.1f}× avg" if pd.notna(r.vsurge) and r.vsurge >= 1.5 else "") + "</td>"
            f"<td class='mut'>" + (f"Funding {r.funding_apr:+.0%}/yr<br>" if pd.notna(r.funding_apr) else "")
            + (f"OI ${r.oi_usd / 1e6:,.0f}m" if pd.notna(r.oi_usd) else "") + (f" · 1d {f(r.oi1, 0)}" if pd.notna(r.oi1) else "")
            + (f" · 7d {f(r.oi7, 0)}" if pd.notna(r.oi7) else "") + (f"<br><b>{esc(r.read)}</b>" if r.read else "") + "</td>"
            f"<td class='n'>ATR {r.atrp:.1%}<br>max {r.max_lev:g}x</td></tr>"
            for c, r in L.head(15).iterrows())
        h.append("<h3>Leader board: strongest vs BTC</h3><p class='mut'>Liquid perps ranked on 30-day strength versus BTC (plus 7d, 90d, breakouts and the MA120). "
                 "Max leverage keeps an isolated-margin liquidation beyond 3 ATR, capped at 5x for BTC/ETH and 3x for alts: set the stop first, then move spare margin out.</p>"
                 "<div class='tw'><table class='stack'><tr class='hd'><th>Coin</th><th class='n'>Price · 1d</th><th>Strength</th><th>Positioning</th><th class='n'>Risk</th></tr>"
                 + rows_ + "</table></div>")
    # warnings
    warn = []
    if len(X["crowded"]):
        warn.append("<b>Crowded longs</b> (funding over 40% a year, longs paying heavily; late to chase): " + esc(", ".join(X["crowded"].index[:10])))
    if len(X["liquidating"]):
        warn.append("<b>Leaders with long liquidation</b> (price and open interest both falling): " + esc(", ".join(X["liquidating"].index)))
    if len(X["thin"]):
        warn.append(f"<b>Thin and moving</b> (under ${CRYPTO_THIN_OI / 1e6:.0f}m open interest, ±25% in a week; easy to push around, don't short these): "
                    + esc(", ".join(X["thin"].index[:10])))
    if warn:
        h.append("<h3>Warnings</h3><div class='card'>" + "<br>".join(warn) + "</div>")
    h.append("<details class='fold'><summary>How to read the crypto section</summary><p class='mut'>"
             "<b>Regime</b>: UPTREND = BTC above a rising daily MA120; DOWNTREND = below a falling one; RANGE = 20-day range under 12% with MA20 and MA50 within 2% "
             "(averages converging: wait for the break); MIXED otherwise.<br>"
             "<b>Open interest read</b> (needs two daily runs): price up + OI up = new longs (trend fuel); price up + OI down = short covering (weaker); "
             "price down + OI up = new shorts; price down + OI down = long liquidation.<br>"
             "<b>Funding</b> is annualised. Very positive = longs crowded. Negative while price rises = shorts paying and can be squeezed.<br>"
             "<b>Sectors</b>: LEADING = beating BTC over 30 days with 60%+ of members above their 50-day; IMPROVING = beating BTC this week; "
             "edit CRYPTO_SECTORS in trade_ideas.py. Saved as crypto_coins.csv and crypto_sectors.csv; open interest history in crypto_oi.csv.</p></details>")
    return "".join(h)

CSS = """
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:0;background:#0f1115;color:#e6e6e6}
.w{max-width:1100px;margin:0 auto;padding:28px 18px}
h1{font-weight:500;margin:0 0 4px} h2{font-weight:500;margin:36px 0 6px;border-bottom:1px solid #2a2e37;padding-bottom:6px}
h3{font-weight:500;margin:22px 0 6px}
.mut{color:#9aa0aa;font-size:13px} .card{background:#171a21;border:1px solid #2a2e37;border-radius:10px;padding:16px}
.regime{display:flex;gap:16px;flex-wrap:wrap;align-items:center}.big{font-size:34px;font-weight:600}
.ON{color:#3ecf8e}.OFF{color:#ff6b6b}.NEUTRAL{color:#f5c451}
table{width:100%;border-collapse:collapse;font-size:13px;margin-top:6px} th,td{padding:7px 8px;border-bottom:1px solid #232733;text-align:left;vertical-align:top}
th{color:#9aa0aa;font-weight:500} th.n{text-align:right} td.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.L{color:#3ecf8e;font-weight:600}.S{color:#ff6b6b;font-weight:600} .tw{overflow-x:auto}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:14px}
.badge{display:inline-block;padding:2px 8px;border-radius:20px;font-size:11px;font-weight:600;letter-spacing:.3px;margin-right:4px}
.FRESH{background:#123d2b;color:#3ecf8e}.CONFIRMED{background:#1d3324;color:#9fe3bf}.MATURE{background:#2a2e37;color:#b8c4bb}.STRETCHED{background:#3d3412;color:#f5c451}
.EARLY{background:#1a2a44;color:#7fb0ff}.CONTRADICTED{background:#3d1a1a;color:#ff8f8f}.UNEXPLAINED{background:#2a2e37;color:#c9ccd3}
.EMERGING{background:#123d2b;color:#3ecf8e}.STRONG{background:#1d3324;color:#9fe3bf}.LATE{background:#3d2a1a;color:#ffb27f}.WATCH{background:#1a2a44;color:#7fb0ff}.NEUTRAL.badge{background:#2a2e37;color:#c9ccd3}.WEAK{background:#3d1a1a;color:#ff8f8f}
.LEADING{background:#123d2b;color:#3ecf8e}.IMPROVING{background:#1a2a44;color:#7fb0ff}.LAGGING{background:#2a2e37;color:#c9ccd3}.BENCHMARK{background:#2a2e37;color:#9aa0aa}
.NEW,.TRIGGERED,.UPGRADED{background:#2b2350;color:#c3b5ff}.DOWNGRADED{background:#3d2a1a;color:#ffb27f}
.ev{font-size:12.5px;margin:8px 0}.ev td{padding:3px 6px;border-bottom:1px solid #20242d}.ok{color:#3ecf8e}.no{color:#ff6b6b}
.plan{display:grid;grid-template-columns:auto 1fr;gap:2px 12px;font-size:13px;margin-top:8px}.plan b{color:#9aa0aa;font-weight:500}
.conv{font-size:26px;font-weight:600}
a{color:#7fb0ff}
.nav{position:sticky;top:0;z-index:20;background:rgba(15,17,21,.94);backdrop-filter:blur(6px);display:flex;gap:16px;overflow-x:auto;
     padding:10px 2px;margin:12px 0 0;border-bottom:1px solid #2a2e37;font-size:13px;white-space:nowrap;scrollbar-width:none}
.nav a{color:#9aa0aa;text-decoration:none}.nav a:hover{color:#e6e6e6}
h2,.card[id]{scroll-margin-top:56px}
.glance{margin-top:16px}.glance h3{margin:12px 0 4px;font-size:15px}.glance ul{margin:2px 0 6px 18px;padding:0}.glance li{margin:4px 0}
.glance .row{display:flex;flex-wrap:wrap;gap:8px 18px;align-items:baseline}
.tabs{position:sticky;top:0;z-index:30;background:rgba(15,17,21,.96);backdrop-filter:blur(6px);display:flex;gap:4px;overflow-x:auto;
  padding:8px 0;margin:10px 0 6px;border-bottom:1px solid #2a2e37;scrollbar-width:none}
.tabs a{white-space:nowrap;padding:6px 12px;border-radius:999px;color:#c9ccd3;text-decoration:none;font-size:14px}
.tabs a.on{background:#2b3240;color:#fff;font-weight:600}.tabs a.ext{color:#7fb0ff}
html.js section.tab{display:none}html.js section.tab.on{display:block}
#totop{display:none;position:fixed;right:14px;bottom:18px;z-index:40;width:42px;height:42px;border-radius:50%;border:1px solid #343a48;
  background:#1b1f27;color:#e6e6e6;font-size:18px;cursor:pointer}
.card.idea.lg{border-left:3px solid #3ecf8e}.card.idea.sh{border-left:3px solid #ff6b6b}
ul.keyf{margin:8px 0 2px 0;padding:0;list-style:none;font-size:13.5px}ul.keyf li{margin:2px 0}
details.pitch{margin:10px 0 2px;border:1px solid #2f4d7a;border-radius:10px;padding:8px 12px;background:#141922}
details.pitch>summary{cursor:pointer;color:#7fb0ff;font-weight:600}
.ptext{font-size:15px;line-height:1.55;margin:10px 0}.pitch h4{margin:12px 0 4px;font-size:13px;text-transform:uppercase;letter-spacing:.04em;color:#9aa0aa}
ul.pl{margin:0;padding-left:18px}ul.pl li{margin:3px 0}
.pgrid{display:grid;grid-template-columns:1fr 1fr;gap:4px 22px}@media (max-width:640px){.pgrid{grid-template-columns:1fr}}
.toppitch{border:1px solid #3ecf8e55}
.tag{display:inline-block;font-size:10.5px;color:#c9ccd3;background:#232733;border:1px solid #343a48;border-radius:4px;padding:0 5px;margin:2px 4px 0 0}
.scan{font-size:10.5px;color:#7fb0ff;border:1px solid #2f4d7a;border-radius:4px;padding:0 4px;margin-left:4px}
details.mg{margin:14px 0 4px}details.mg>summary{cursor:pointer;font-size:17px;font-weight:600;margin-bottom:8px}
.mcs{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:10px}
.mc{background:#171a21;border:1px solid #2a2e37;border-radius:12px;padding:10px 12px;min-width:0}
.mn{font-size:13px;color:#c9ccd3;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.mp{font-size:20px;font-weight:600;font-variant-numeric:tabular-nums;margin-top:2px}
.md{font-size:12.5px;font-variant-numeric:tabular-nums}.ms{margin:4px 0 2px}.mx{font-size:11px;color:#9aa0aa}
@media (max-width:640px){.mcs{grid-template-columns:repeat(3,minmax(0,1fr));gap:7px}.mc{padding:8px}.mp{font-size:15px}.mn{font-size:11.5px}.md{font-size:11px}.mx{font-size:10px}.mi{display:block}.mx .sep{display:none}}
.up{color:#3ecf8e}.dn{color:#ff6b6b}
.rng{position:relative;display:inline-block;width:70px;height:6px;background:#2a2e37;border-radius:3px;vertical-align:middle}
.rng i{position:absolute;top:-2px;width:3px;height:10px;background:#e6e6e6;border-radius:1px}
.strip{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:13px;margin-top:8px}.strip b{font-weight:500;color:#9aa0aa}
details.fold{border:1px solid #2a2e37;border-radius:10px;padding:10px 14px;margin:10px 0;background:#13161c}
details.fold>summary{cursor:pointer;font-weight:500}
details.evd>summary{cursor:pointer;color:#9aa0aa;font-size:12.5px;margin-top:8px}
@media (max-width:640px){
  .w{padding:14px 12px} h1{font-size:26px} .big{font-size:28px} h2{font-size:19px}
  .hide-m{display:none}
  .grid{grid-template-columns:1fr}
  table.stack tr.hd{display:none}
  table.stack tr{display:block;border-bottom:1px solid #232733;padding:8px 0}
  table.stack td{display:block;border:0;padding:2px 0;text-align:left!important}
}
"""

def esc(x):
    return html.escape("" if x is None or (isinstance(x, float) and np.isnan(x)) else str(x))

def fmt_price(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "–"
    return f"{p:,.4f}" if abs(p) < 10 else f"{p:,.2f}"

def spark_svg(sp: dict, d: int, w=320, h=90) -> str:
    c, m = sp["c"].dropna(), sp["ma50"].reindex(sp["c"].index)
    vals = pd.concat([c, m.dropna()]).tolist() + [sp["stop"]] + ([sp["level"]] if sp.get("level") else [])
    lo, hi = min(vals), max(vals)
    if hi <= lo:
        return ""
    X = lambda i: 4 + (w - 8) * i / (len(c) - 1)
    Y = lambda v: 6 + (h - 12) * (1 - (v - lo) / (hi - lo))
    line = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(c))
    ma = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(m) if not np.isnan(v))
    col = "#3ecf8e" if d > 0 else "#ff6b6b"
    g = [f"<svg viewBox='0 0 {w} {h}' width='100%' role='img' aria-label='1-year price with 50-day average and stop'>",
         f"<polyline points='{ma}' fill='none' stroke='#6b7280' stroke-width='1' stroke-dasharray='3 2'/>",
         f"<polyline points='{line}' fill='none' stroke='{col}' stroke-width='1.6'/>",
         f"<line x1='4' x2='{w - 4}' y1='{Y(sp['stop']):.1f}' y2='{Y(sp['stop']):.1f}' stroke='#ff6b6b' stroke-width='1' stroke-dasharray='5 3'/>"]
    if sp.get("level"):
        g.append(f"<line x1='4' x2='{w - 4}' y1='{Y(sp['level']):.1f}' y2='{Y(sp['level']):.1f}' stroke='#7fb0ff' stroke-width='1' stroke-dasharray='5 3'/>")
    if sp.get("trigger") is not None and sp["trigger"] in c.index:
        i = list(c.index).index(sp["trigger"])
        g.append(f"<circle cx='{X(i):.1f}' cy='{Y(c.iloc[i]):.1f}' r='3.5' fill='#f5c451'/>")
    g.append("</svg><div class='mut' style='font-size:11px'>1 year · solid = price · grey dashed = 50-day avg · "
             "red dashed = stop" + (" · blue dashed = trigger" if sp.get("level") else " · yellow dot = trigger") + "</div>")
    return "".join(g)

# ---------- markets monitor: render
def _mon_last(r):
    v = r["last"]
    if v is None: return "–"
    if r["unit"] == "yld":
        return f"{v * 100:.0f}bp" if r["group"] == "Spreads" else f"{v:.2f}%"
    if r["unit"] == "pts": return f"{v:.2f}"
    if r["group"] == "FX" and abs(v) < 10: return f"{v:.4f}"
    return fmt_price(v)

def _mon_chg(r, k):
    x = r.get(k)
    if x is None or (isinstance(x, float) and np.isnan(x)): return "<span class='mut'>–</span>"
    if r["unit"] == "px":
        nd = 2 if r["group"] == "FX" else 1; x = round(x * 100, nd); txt = f"{x:+.{nd}f}%"
    elif r["unit"] == "yld":
        x = round(x); txt = f"{x:+.0f}bp"
    else:
        x = round(x, 2); txt = f"{x:+.2f}"
    if x == 0: txt = txt.replace("+", "").replace("-", "")
    return f"<span class='{'up' if x > 0 else ('dn' if x < 0 else 'mut')}'>{txt}</span>"

def _mon_spark(r, w=84, h=22):
    c = r.get("spark")
    if c is None or len(c) < 3: return ""
    lo, hi = float(c.min()), float(c.max())
    if hi <= lo: return ""
    pts = " ".join(f"{2 + (w - 4) * i / (len(c) - 1):.1f},{2 + (h - 4) * (1 - (v - lo) / (hi - lo)):.1f}" for i, v in enumerate(c))
    col = "#3ecf8e" if c.iloc[-1] >= c.iloc[0] else "#ff6b6b"
    return f"<svg viewBox='0 0 {w} {h}' width='{w}' height='{h}' aria-label='3-month trend'><polyline points='{pts}' fill='none' stroke='{col}' stroke-width='1.3'/></svg>"

def monitor_strip(rows: list[dict], labels: list | None = None) -> str:
    by = {r["label"]: r for r in rows if r["last"] is not None}
    items = [f"<span><b>{esc(l)}</b> {_mon_last(by[l])} {_mon_chg(by[l], 'd1')}</span>" for l in (labels or MONITOR_STRIP) if l in by]
    return f"<div class='strip'>{''.join(items)} <a href='#markets'>all markets</a></div>" if items else ""

def monitor_section(rows: list[dict], num: int, open_groups: tuple | None = None) -> str:
    ok = [r for r in rows if r["last"] is not None]
    if not ok: return ""
    newest = max(r["date"] for r in ok)
    h = [f"<h2 id='markets'>{num} · Markets</h2><p class='mut'>Daily closes · yields and spreads move in basis points · "
         "tap a group to fold it · line = 3 months.</p>"]
    groups = list(dict.fromkeys(r["group"] for r in rows))
    for g in groups:
        cards = []
        for r in (x for x in rows if x["group"] == g):
            if r["last"] is None:
                cards.append(f"<div class='mc'><div class='mn'>{esc(r['label'])}</div><div class='mut'>no data</div></div>"); continue
            c1 = _mon_chg(r, "d1")
            cls = "up" if "class='up'" in c1 else ("dn" if "class='dn'" in c1 else "")
            absv = ""
            if r["unit"] == "px" and r.get("d1abs") is not None and round(r["d1abs"], 5) != 0:
                da, lv = r["d1abs"], abs(r["last"])
                absv = (f"{da:+.4f} " if r["group"] == "FX" and lv < 10 else f"{da:+,.2f} " if lv >= 10 else f"{da:+.4f} ")
            stale = (newest - r["date"]).days > 3
            spk = _mon_spark(r, 120, 28).replace("width='120' height='28'", "width='100%' height='28' preserveAspectRatio='none'")
            cards.append(f"<div class='mc'><div class='mn'>{esc(r['label'])}</div><div class='mp {cls}'>{_mon_last(r)}</div>"
                         f"<div class='md'>{c1.replace('>', '>' + absv, 1)}</div>"
                         f"<div class='ms'>{spk}</div>"
                         f"<div class='mx'><span class='mi'>1M {_mon_chg(r, 'm1')}</span><span class='sep'> · </span><span class='mi'>YTD {_mon_chg(r, 'ytd')}</span>"
                         + (f"<br>as of {r['date']:%d %b}" if stale else "") + "</div></div>")
        op = " open" if (open_groups is None or g in open_groups) else ""
        h.append(f"<details class='mg'{op}><summary>{esc(g)}</summary><div class='mcs'>{''.join(cards)}</div></details>")
    return "".join(h)

def fmt_cap(v, hk: bool = False) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)) or v <= 0: return ""
    cur = "HK$" if hk else "$"
    usd = v / 7.8 if hk else v                                   # size band in US$
    band = "mega" if usd >= 200e9 else "large" if usd >= 10e9 else "mid" if usd >= 2e9 else "small" if usd >= 300e6 else "micro"
    num = f"{v / 1e12:.1f}tn" if v >= 1e12 else f"{v / 1e9:.0f}bn" if v >= 1e10 else f"{v / 1e9:.1f}bn" if v >= 1e9 else f"{v / 1e6:.0f}m"
    return f"{cur}{num} {band} cap"

def co_info(r) -> str:
    """'Semiconductors · $65bn large cap' for stocks; empty for everything else."""
    if r.get("asset_class") != "Stocks": return ""
    ind = r.get("industry") if isinstance(r.get("industry"), str) else (r.get("sector") if isinstance(r.get("sector"), str) else "")
    parts = [x for x in (ind, fmt_cap(r.get("mcap"), str(r.get("ticker", "")).endswith(".HK"))) if x]
    return " · ".join(parts)

def strength_cell(e: dict) -> str:
    """Small meter: how strong this fact is (only shown where strength is graded)."""
    sv = e.get("s", 1.0)
    if sv >= 0.999 and not str(e.get("label", "")).startswith(("Next-year", "Analyst", "Revenue", "Operating", "Forward", "Relative", "Insider")):
        return "<td></td>"
    n = 1 + int(round((sv - 0.3) / 0.7 * 3))                      # 1-4 bars
    word = ["weak", "moderate", "strong", "very strong"][n - 1]
    return f"<td class='mut' title='strength {sv:.2f}' style='white-space:nowrap;font-size:11px'>{'▮' * n}{'▯' * (4 - n)} {word}</td>"

def anchor(t: str) -> str:
    return "c-" + "".join(ch if ch.isalnum() else "-" for ch in t)

def options_html(p: dict | None, r, open_: bool) -> str:
    if not p:
        return ""
    if p.get("none"):
        return f"<details class='evd'><summary>Options plan: none</summary><p class='mut'>{esc(p['none'])}</p></details>"
    m = lambda x: f"${x:,.0f}"
    exp = dt.date.fromisoformat(p["expiry"])
    legs = "".join(f"<tr><td class='{'ok' if a == 'Buy' else 'no'}'>{a}</td><td>{esc(p['und'])} {exp:%d %b %y} {l['K']:g} {k}</td>"
                   f"<td class='n'>{l['mid']:.2f}</td><td class='n mut'>IV {l['iv']:.0%}</td><td class='n mut hide-m'>OI {l['oi']:,}</td></tr>"
                   for a, l, k in p["legs"])
    net = abs(p["net"])
    up = p["kind"] in ("Long call", "Bull call spread", "Bull put spread")
    rows = [("Net", f"{'credit' if p['credit'] else 'debit'} {net:.2f} per share = {m(net * 100)} per contract"),
            ("Max loss", f"{m(p['max_loss'])} per contract"),
            ("Max gain", f"{m(p['max_gain'])} per contract" if p["max_gain"] else "open-ended"),
            ("Breakeven", f"{p['be']:,.2f} at expiry ({p['be_move']:+.1%} from {p['spot']:,.2f})"
                          + (f" · market-implied chance {p['p_win']:.0%}" if p.get("p_win") is not None else "")),
            ("Size", (f"{p['contracts']} contract{'s' if p['contracts'] != 1 else ''} ≈ {m(p['contracts'] * p['max_loss'])} at risk "
                      f"(1% of {m(ACCOUNT_SIZE)})") if p["contracts"] else f"1 contract risks {m(p['max_loss'])}, more than the 1% budget ({m(p['budget'])})"),
            ("Exit", (f"close if {esc(r['name'])} closes {'below' if r.direction == 'LONG' else 'above'} {fmt_price(r.stop)}"
                      + (f" (≈ {p['stop_u']:,.2f} on {p['und']})" if p["proxy"] and p.get("stop_u") else "")
                      + ("; take profit at 50% of max gain" if p["credit"] else "; take profits near the target or at 75% of max gain")
                      + "; review with 21 days left")),
            ("Volatility", (f"implied {p['iv']:.0%} vs realised {p['rv']:.0%} ({p['ratio']:.2f}×, {p['vol']})" if p.get("ratio") else "not enough data"))]
    head = (f"<p style='color:#7fb0ff;margin:4px 0'>Wait for the trigger first. If it triggers, this is the structure; re-price it then.</p>" if p["wait"] else "")
    return (f"<details class='evd'{' open' if open_ else ''}><summary>Options plan: {esc(p['kind'])} · {p['dte']} days"
            + (f" · on {esc(p['und'])}" if p["proxy"] else "") + "</summary>" + head
            + f"<table class='ev'>{legs}</table><div class='plan'>{''.join(f'<b>{k}</b><span>{v}</span>' for k, v in rows)}</div>"
            + f"<p class='mut' style='margin:6px 0'>{esc(p['why'])}</p>"
            + "".join(f"<div class='mut' style='color:#f5c451'>⚠ {esc(w)}</div>" for w in p["warn"]) + "</details>")

def idea_card(r, sparks, event_note: str = "", news: list | None = None, earn: dt.date | None = None, open_ev: bool = True, opt: dict | None = None, ext: dict | None = None, pitch: dict | None = None) -> str:
    d = 1 if r.direction == "LONG" else -1
    cl = "L" if d > 0 else "S"
    E = json.loads(r.evidence)
    rows = "".join(f"<tr><td class='{'ok' if e['vote'] == d else 'no'}'>{'✓' if e['vote'] == d else '✗'}</td>"
                   f"<td>{esc(e['label'])}</td><td class='n'>{esc(e['value'])}</td>{strength_cell(e)}</tr>" for e in E)
    chg = f"<span class='badge {r.change}'>{r.change}</span>" if r.get("change") else ""
    key = sorted([e for e in E if e["vote"] == d], key=lambda e: -e.get("w", 1) * e.get("s", 1) if e.get("w", 1) <= 1 else 0)[:3]
    key_html = ("<ul class='keyf'>" + "".join(f"<li><span class='ok'>✓</span> {esc(e['label'].split(' (')[0])} <b>{esc(e['value'])}</b>"
                + (f" <span class='mut'>{['weak', 'moderate', 'strong', 'very strong'][1 + int(round((e.get('s', 1) - 0.3) / 0.7 * 3)) - 1]}</span>" if e.get("s", 1) < 0.999 else "")
                + "</li>" for e in key) + "</ul>") if key else ""
    plan = [("Entry", f"{fmt_price(r.entry)}" + (" (on trigger)" if r.state == "EARLY" else " (wait for pullback)" if r.state == "STRETCHED" else " (at market)")),
            ("Stop", f"{fmt_price(r.stop)} ({r.risk_pct:.1%} away)" if r.risk_pct else "–"),
            ("Size", f"≈ {r['size']:.0%} of capital to risk 1%" if r.get("size") else "–"),
            ("Upside", (f"base {fmt_price(r.target_base)} ({r.upside:+.0%}) · stretch {fmt_price(r.target_stretch)} ({r.upside_stretch:+.0%})"
                        if pd.notna(r.get("target_base")) else "no target source points this way")),
            ("Asymmetry", (f"risk {r.risk_pct:.1%} to make {r.upside:.0%} → {r.payoff:.1f} : 1" + (" ✓" if r.payoff >= TRADE["min_payoff"] else f" (under {TRADE['min_payoff']:.0f} : 1)"))
                          if pd.notna(r.get("payoff")) and pd.notna(r.get("risk_pct")) else "–"),
            ("Upside from", r.target_basis if isinstance(r.get("target_basis"), str) and r.target_basis else "–"),
            ("Wrong if", f"daily close {'below' if d > 0 else 'above'} {fmt_price(r.stop)}, or the ✓ evidence flips")]
    return (f"<div class='card idea {'lg' if d > 0 else 'sh'}' id='{anchor(r.ticker)}'><div><span class='badge {r.state}'>{r.state}</span>{chg}"
            f"<span class='{cl}'>{r.direction}</span> <b>{esc(r['name'])}</b> <span class='mut'>{esc(r.ticker) if r.ticker != r['name'] else ''} · {esc(co_info(r) or r.asset_class)}</span>"
            + (" <span class='scan'>scan</span>" if r.get("scan") is True else "") + "</div>"
            + (f"<div>{tag_chips(r.get('tags'))}</div>" if tag_chips(r.get('tags')) else "") +
            f"<div style='margin-top:6px'><span class='conv'>{r.conviction:.0f}</span><span class='mut'> conviction · "
            f"{r.n_for} for / {r.n_against} against</span></div>"
            f"<div style='margin:6px 0'>{esc(r.timing)}</div>"
            + (f"<div class='mut' style='color:#f5c451'>⚠ Event risk: {esc(event_note)}</div>" if event_note else "")
            + (f"<div class='mut' style='color:#f5c451'>⚠ Earnings {earn:%a %d %b} ({(earn - dt.date.today()).days} days)</div>"
               if earn and 0 <= (earn - dt.date.today()).days <= 21 else "")
            + key_html +
            f"<div class='plan'>{''.join(f'<b>{k}</b><span>{esc(v)}</span>' for k, v in plan)}</div>"
            + ext_html(ext, r, bool(earn) and abs((earn - dt.date.today()).days) <= 1)
            + (pitch_html(pitch, r) if pitch else "")
            + f"<details class='evd'><summary>Chart and all evidence: {r.n_for} for / {r.n_against} against</summary>"
            + f"{spark_svg(sparks[r.ticker], d) if r.ticker in sparks else ''}<table class='ev'>{rows}</table></details>"
            + options_html(opt, r, False) + headlines_html(news) + "</div>")

def headlines_html(news: list | None) -> str:
    """Headline, source and link only (no article text). Links only if they are http(s)."""
    if not news:
        return ""
    items = []
    for n in news:
        url = n.get("url", "")
        title = esc(n["headline"])
        link = f"<a href='{esc(url)}' target='_blank' rel='noopener' style='color:#c9ccd3'>{title}</a>" if url.startswith(("https://", "http://")) else title
        items.append(f"<li>{link} <span class='mut'>· {esc(n.get('source', ''))} {esc(n.get('date', ''))}</span></li>")
    return "<div class='mut' style='margin-top:8px'>Recent headlines:</div><ul style='margin:4px 0 0 18px;padding:0;font-size:12.5px'>" + "".join(items) + "</ul>"

def evidence_summary(r) -> str:
    """Compact for/against for tables: counts plus short labels (full detail lives in the cards)."""
    d = 1 if r.direction == "LONG" else -1
    E = json.loads(r.evidence)
    short = lambda e: e["label"].split(" (")[0].split(",")[0]
    pro = ", ".join(dict.fromkeys(short(e) for e in E if e["vote"] == d))
    con = ", ".join(dict.fromkeys(short(e) for e in E if e["vote"] == -d))
    out = f"<span class='ok'>✓ {r.n_for}</span> {esc(pro[:90] + ('…' if len(pro) > 90 else ''))}"
    if con:
        out += f"<br><span class='no'>✗ {r.n_against}</span> {esc(con[:90])}"
    return out

def regime_section(R: dict, evs: list, title: str) -> str:
    """The liquidity regime card: reading, history, inputs, backtest, what's priced, upcoming events."""
    h = []
    mdl = R.get("model", "v1")
    tr = R.get("trend")
    trend_txt = ("" if tr is None else f" · <b style='color:{'#3ecf8e' if tr > 0.05 else '#ff6b6b' if tr < -0.05 else '#9aa0aa'}'>"
                 f"{'improving' if tr > 0.05 else 'deteriorating' if tr < -0.05 else 'steady'}</b> ({tr:+.2f} in 4 weeks)")
    other = (f"v1 (6 yes/no votes) reads {rname(R['v1_label'])} {R['v1_score']:+.2f}" if mdl == "v2" and "v1_score" in R else
             f"v2 (10 graded inputs) reads {rname(R['v2_label'])} {R['v2_score']:+.2f}" if "v2_score" in R else "")
    hist = R.get("history") if mdl == "v2" else (R.get("history_v1") or R.get("history"))
    h.append(f"<h2 id='regime'>{title}</h2><div class='card'>"
             + ("<p class='mut'>⚠ FRED unreachable — using market proxies: " + esc("; ".join(R.get('proxy_notes', []))) + "</p>" if R.get('proxy_notes') else "")
             + f"<div class='row' style='gap:12px;align-items:baseline'><span class='big {R['label']}'>{rname(R['label'])}</span><span>score {R['score']:+.2f}{trend_txt}</span></div>"
             + liquidity_momentum_html(R)
             + (f"<div>{regime_history_svg(hist)}<div class='mut' style='font-size:11px'>last 6 months, weekly (dashed line = 0)</div></div>" if hist else "")
             + f"<p class='mut'>Model in use: <b>{'v2 · 10 graded inputs' if mdl == 'v2' else 'v1 · 6 yes/no votes'}</b>"
             + (f" ({esc(R['backtest'].get('why', ''))})" if R.get("backtest") else " (backtest pending)") + (f". The other model: {other}." if other else ".") + "</p>"
             + "<table><tr><th>Input</th><th>Reading</th><th>Reads</th><th class='hide-m'>Why it matters</th></tr>")
    for _, lab, val, vote, expl in R["conditions"]:
        g_ = float(vote)
        if abs(g_) < 0.05:
            v = "<span class='mut'>neutral</span>" if val != "n/a" else "<span class='mut'>n/a</span>"
        elif mdl == "v2":
            n_ = 1 + int(min(abs(g_), 0.999) * 4)
            v = (f"<span class='{'L' if g_ > 0 else 'S'}'>{'easy' if g_ > 0 else 'tight'}</span> "
                 f"<span class='mut' style='font-size:11px'>{'▮' * n_}{'▯' * (4 - n_)} {g_:+.2f}</span>")
        else:
            v = "<span class='L'>easy</span>" if g_ > 0 else "<span class='S'>tight</span>"
        h.append(f"<tr><td>{esc(lab)}</td><td class='n'>{esc(val)}</td><td>{v}</td><td class='mut hide-m'>{esc(expl)}</td></tr>")
    h.append("</table>")
    h.append(regime_backtest_html(R.get("backtest", {}), mdl))
    if R.get("priced") is not None:
        pr = R["priced"]
        h.append(f"<p class='mut'>Already priced in: the 2-year yield is {pr:+.2f}pp versus Fed funds, so the market expects "
                 f"{'cuts' if pr < 0 else 'hikes'} of about {abs(pr):.2f}pp over the next two years. A thesis that only repeats this has little edge.</p>")
    if evs:
        h.append("<p><b>Upcoming events:</b> " + " · ".join(
            f"<span style='color:{'#f5c451' if k <= EVENT_WINDOW else 'inherit'}'>{esc(n)} {d_:%a %d %b} ({k}d)</span>" for d_, n, k in evs) + "</p>")
    h.append("</div>")
    return "".join(h)

def render(df, R, exits, asof, demo, sparks, had_prev, extras: dict | None = None) -> str:
    extras = extras or {}
    evs = extras.get("events", [])
    near = [f"{n} in {k} day{'s' if k != 1 else ''}" for d_, n, k in evs if k <= EVENT_WINDOW]
    event_note = "; ".join(near)
    NEWS, EARN, OPTS = extras.get("news", {}), extras.get("earnings", {}), extras.get("options", {})
    PITCH = extras.get("pitches", {})
    EXT = extras.get("ext", {})
    best = df[df.best_idea].sort_values("conviction", ascending=False)
    nxt = df[df.next_up].sort_values("conviction", ascending=False)
    sc = extras.get("scorecard")
    al = alert_rows(df)
    dcls = lambda r: "L" if r.direction == "LONG" else "S"
    nm_html = lambda r: (f"{esc(r['name'])}" + (f" <span class='mut'>{esc(r.ticker)}</span>" if r.ticker != r["name"] else "")
                         + (f"<div class='mut' style='font-size:11.5px'>{esc(co_info(r))}</div>" if co_info(r) else "")
                         + (f"<div>{tag_chips(r.get('tags'))}</div>" if tag_chips(r.get('tags')) else ""))
    h = [f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
         f"<title>Trade Ideas {asof}</title><style>{CSS}</style></head><body><div class='w'>"]
    h.append(f"<h1>Trade Ideas</h1><div class='mut'>As of {asof}{' · DEMO DATA (synthetic, not real markets)' if demo else ''}"
             " · Ideas for research, not trade signals. Not investment advice.</div>")
    h.append("<nav class='nav'><a href='#glance'>Glance</a><a href='premarket.html'>Pre-market</a><a href='#markets'>Markets</a><a href='#regime'>Regime</a><a href='#changes'>Changes</a><a href='#themes'>Themes</a><a href='#crypto'>Crypto</a>"
             "<a href='#best'>Best ideas</a><a href='#next'>Next up</a><a href='#all'>All ideas</a><a href='#moves'>Unexplained</a>"
             "<a href='#score'>Scorecard</a><a href='#alerts'>Alerts</a></nav>")
    # ---------- at a glance
    easy = sum(1 for c in R["conditions"] if float(c[3]) >= 0.05); tight = sum(1 for c in R["conditions"] if float(c[3]) <= -0.05)
    g = [f"<div class='card glance' id='glance'><div class='row'><span class='big {R['label']}' style='font-size:26px'>{rname(R['label'])}</span>"
         f"<span>Liquidity score {R['score']:+.2f} · {easy} easy / {tight} tight · {TOP_N[R['label']]} best-idea slots</span></div>"
         + monitor_strip(extras.get("monitor", []))]
    g.append("<h3>Best ideas</h3>" + ("<ul>" + "".join(
        f"<li><a href='#{anchor(r.ticker)}'><span class='{dcls(r)}'>{r.direction}</span> {esc(r['name'])}</a> "
        + (f"<span class='mut'>({esc(co_info(r))})</span> " if co_info(r) else "") +
        f"<span class='badge {r.state}'>{r.state}</span> conviction {r.conviction:.0f} · entry {fmt_price(r.entry)} · stop {fmt_price(r.stop)}"
        + (f" · <span class='mut'>options: {esc(OPTS[r.ticker]['kind'])}</span>" if OPTS.get(r.ticker) and OPTS[r.ticker].get("kind") else "")
        + (f" · <b style='color:{ {'A': '#3ecf8e', 'B': '#f5c451', 'C': '#ff6b6b'}[PITCH[r.ticker]['grade']] }'>grade {PITCH[r.ticker]['grade']}</b>" if PITCH.get(r.ticker) else "")
        + (f" <span class='badge {r.change}'>{r.change}</span>" if r.get("change") else "") + "</li>"
        for _, r in best.iterrows()) + "</ul>" if not best.empty else "<p class='mut'>None today: no strong thesis with price confirming. Staying small is a valid answer.</p>"))
    ag_ = df[df.get("against_regime", False) == True] if "against_regime" in df else df.iloc[0:0]
    if len(ag_):
        g.append(f"<h3>Strongest {'longs' if R['label'] == 'OFF' else 'shorts'} despite the {R['label']} regime</h3>"
                 "<p class='mut' style='margin:0 0 4px'>Strong case and price confirming, but against liquidity: smaller size, tighter stops, or wait for the regime to turn.</p><ul>"
                 + "".join(f"<li><span class='{dcls(r)}'>{r.direction}</span> {esc(r['name'])} <span class='mut'>({esc(co_info(r) or r.asset_class)})</span> "
                           f"<span class='badge {r.state}'>{r.state}</span> conviction {r.conviction:.0f} · entry {fmt_price(r.entry)} · stop {fmt_price(r.stop)}</li>"
                           for _, r in ag_.iterrows()) + "</ul>")
    if not nxt.empty:
        g.append("<h3>Next up (waiting for trigger)</h3><ul>" + "".join(
            f"<li><a href='#{anchor(r.ticker)}'><span class='{dcls(r)}'>{r.direction}</span> {esc(r['name'])}</a> "
            + (f"<span class='mut'>({esc(co_info(r))})</span> " if co_info(r) else "") + f"· conviction {r.conviction:.0f} · "
            f"trigger {fmt_price(r.trigger_level)}" + (f" ({(r.trigger_level / r.price - 1):+.1%} away)" if pd.notna(r.get("trigger_level")) else "") + "</li>"
            for _, r in nxt.iterrows()) + "</ul>")
    if had_prev:
        trig = df[df.change == "TRIGGERED"]
        line = []
        if not exits.empty:
            line.append(f"<span class='no'>Get out: {esc(', '.join(exits['name']))}</span>")
        if not trig.empty:
            line.append(f"Triggered: {esc(', '.join(trig['name']))}")
        if line:
            g.append("<h3>Since last run</h3><p>" + " · ".join(line) + " <a href='#changes'>details</a></p>")
    TH = extras.get("themes")
    if TH is not None and not TH.empty:
        em_ = TH[TH.stage == "EMERGING"]; late_ = TH[TH.stage == "LATE"]
        parts_ = []
        if not em_.empty:
            parts_.append("Just entered gate 2: " + ", ".join(f"<a href='#th-{r.key}'>{esc(r.theme)}</a> ({esc(r.leader)})" for _, r in em_.iterrows()))
        if not late_.empty:
            parts_.append("<span class='no'>Late-stage: " + esc(", ".join(late_.theme)) + "</span>")
        g.append("<h3>Themes</h3><p>" + (" · ".join(parts_) if parts_ else "<span class='mut'>no theme newly confirmed</span>") + " <a href='#themes'>all themes</a></p>")
    CX = extras.get("crypto")
    if CX:
        cr_ = CX["regime"]; colc = {"UPTREND": "ON", "DOWNTREND": "OFF"}.get(cr_["label"], "NEUTRAL")
        ld_ = ", ".join(CX["leaders"].index[:3]) if not CX["leaders"].empty else "none"
        hot_ = CX["sectors"][CX["sectors"].stage == "LEADING"].sector.tolist() if not CX["sectors"].empty else []
        g.append(f"<h3>Crypto</h3><p><span class='{colc}'><b>{cr_['label']}</b></span> · BTC {pct(cr_['vs120'])} vs MA120 · leaders {esc(ld_)}"
                 + (f" · leading sectors: {esc(', '.join(hot_))}" if hot_ else "") + " <a href='#crypto'>details</a></p>")
    if near:
        g.append(f"<p style='color:#f5c451'>⚠ Event risk: {esc('; '.join(near))}</p>")
    if sc is not None and not sc.empty and pd.notna(sc.iloc[0].get("n21")):
        r0 = sc.iloc[0]
        g.append(f"<p class='mut'>Scorecard: {int(r0['n21'])} ideas scored after 1 month · {r0['hit21']:.0%} moved the right way · avg {r0['avg21']:+.1%} <a href='#score'>more</a></p>")
    g.append("</div>")
    h.append("".join(g))
    h.append("<details class='fold'><summary>How to read this report</summary><p class='mut'>Conviction (0–100) comes only from the thesis evidence "
             "(macro, fundamentals, filings, positioning). Full marks need 4 agreeing independent facts; the six liquidity inputs together count as 3, "
             "because they describe one shared backdrop. Price only sets the timing:</p>"
             "<p><span class='badge FRESH'>FRESH</span><span class='mut'>price confirmed within 15 trading days, so the move is young.</span><br>"
             "<span class='badge CONFIRMED'>CONFIRMED</span><span class='mut'>confirmed 16–60 trading days ago.</span><br>"
             "<span class='badge MATURE'>MATURE</span><span class='mut'>confirmed over 3 months ago, so much of the move has happened.</span><br>"
             "<span class='badge STRETCHED'>STRETCHED</span><span class='mut'>valid but far from the 50-day average: wait for a pullback.</span><br>"
             "<span class='badge EARLY'>EARLY</span><span class='mut'>thesis in place, price not yet: act only on the trigger.</span><br>"
             "<span class='badge CONTRADICTED'>CONTRADICTED</span><span class='mut'>price says the thesis is wrong (for now).</span></p></details>")
    if extras.get("positions_html"):
        h.append(extras["positions_html"])
    # ---------- 1 markets
    h.append(monitor_section(extras.get("monitor", []), 1, open_groups=("Global indices", "Rates", "Spreads")))
    # ---------- 2 regime
    h.append(regime_section(R, evs, "2 · Liquidity regime"))
    # ---------- 2 changes
    h.append("<h2 id='changes'>3 · What changed since the last run</h2>")
    if not had_prev:
        h.append("<p class='mut'>First run with this version. From the next run on, this lists new, triggered, upgraded and exited ideas.</p>")
    else:
        ch = df[df.change.astype(bool)].sort_values("conviction", ascending=False)
        if ch.empty and exits.empty:
            h.append("<p class='mut'>Nothing changed.</p>")
        if not exits.empty:
            h.append("<h3>Get out: active ideas that broke</h3><table class='stack'><tr class='hd'><th>Idea</th><th>Reason</th></tr>")
            for _, e in exits.iterrows():
                h.append(f"<tr><td><b>{esc(e['name'])}</b> <span class='mut'>was {esc(e.was)} · {fmt_price(e.price_then)} → {fmt_price(e.price_now)}</span></td>"
                         f"<td class='no'>{esc(e.reason)}</td></tr>")
            h.append("</table>")
        if not ch.empty:
            rows_ = "".join(f"<tr><td><span class='badge {r.change}'>{r.change}</span> <span class='{dcls(r)}'>{r.direction}</span> {nm_html(r)}</td>"
                            f"<td><span class='badge {r.state}'>{r.state}</span> {r.conviction:.0f}</td><td class='mut'>{esc(r.timing)}</td></tr>" for _, r in ch.iterrows())
            h.append(f"<details class='fold'{' open' if len(ch) <= 6 else ''}><summary>{len(ch)} idea changes</summary>"
                     f"<table class='stack'><tr class='hd'><th>Change</th><th>State · conviction</th><th>Timing</th></tr>{rows_}</table></details>")
    # ---------- themes
    h.append(themes_section(extras.get("themes"), 4, extras.get("themes_prev", False), extras.get("sectors"), extras.get("radar_html", "")))
    # ---------- crypto
    if extras.get("crypto") is not None:
        h.append(crypto_section(extras.get("crypto"), 5, evs))
    # ---------- 3 best ideas
    h.append("<h2 id='best'>6 · Best ideas: thesis strong and price confirming</h2>"
             + validation_banner()
             + ("<p class='mut'>Built like a book (rules v2): goes with the liquidity regime (half risk when NEUTRAL, none against it), CONFIRMED first "
                "(FRESH only after 5 days), tradable, one per industry, not highly correlated, no new entry in the 3 days before earnings; "
                + ("only trades whose expected value stays positive after costs and a safety margin, ranked by that value per unit of volatility. "
                   if EV_TABLE else "3:1 asymmetry until the backtest's outcome table exists, ranked by conviction. ")
                + "Each card has a full pitch.</p>" if RULES == "v2" else
                "<p class='mut'>Built like a book: FRESH or CONFIRMED only, "
                "tradable (shorts: $2bn+, $10+, short interest under 15%), one per industry, not highly correlated with each other, no new entry "
                "in the 3 days before earnings; ranked by conviction. Each card has a full pitch.</p>"))
    if not best.empty and PITCH.get(best.iloc[0].ticker):
        r0 = best.iloc[0]
        h.append(f"<div class='card toppitch'><div class='mut' style='font-size:12px;text-transform:uppercase;letter-spacing:.05em'>Top pitch today</div>"
                 f"<div style='font-size:18px;margin:4px 0'><span class='{dcls(r0)}'>{r0.direction}</span> <b>{esc(r0['name'])}</b> "
                 f"<span class='mut'>{esc(r0.ticker)} · {esc(co_info(r0) or r0.asset_class)}</span></div>"
                 + pitch_html(PITCH[r0.ticker], r0, open_=True, title=f"The pitch · grade {PITCH[r0.ticker]['grade']}") + "</div>")
    bets = extras.get("bets", [])
    if len(bets) and sum(len(g_) for g_ in bets) > len(bets):
        nm = df.set_index("ticker")["name"]
        together = [" + ".join(nm.get(t, t) for t in g_) for g_ in bets if len(g_) > 1]
        h.append(f"<div class='card' style='margin-bottom:12px'><b>{int(df.best_idea.sum())} best ideas = {len(bets)} separate bets.</b> "
                 f"<span class='mut'>These moved together over the last 6 months (correlation ≥ 0.6), so size each group as one position: {esc('; '.join(together))}.</span></div>")
    h.append("<div class='grid'>" + ("".join(idea_card(r, sparks, event_note, NEWS.get(r.ticker), EARN.get(r.ticker), True, OPTS.get(r.ticker), EXT.get(r.ticker), PITCH.get(r.ticker)) for _, r in best.iterrows())
             if not best.empty else "<div class='card'>No idea has a strong thesis with price confirming. That is a valid answer: stay small and wait for the next-up list to trigger.</div>") + "</div>")
    # ---------- 4 next up
    h.append("<h2 id='next'>7 · Next up: strong thesis, waiting for price</h2><p class='mut'>The view is formed; now wait for the market to agree. Act only if the trigger hits.</p>")
    h.append("<div class='grid'>" + ("".join(idea_card(r, sparks, event_note, NEWS.get(r.ticker), EARN.get(r.ticker), False, OPTS.get(r.ticker), EXT.get(r.ticker), PITCH.get(r.ticker)) for _, r in nxt.iterrows())
             if not nxt.empty else "<div class='card mut'>None right now.</div>") + "</div>")
    # ---------- 5 all ideas (collapsed per asset class)
    h.append("<h2 id='all'>8 · All ideas with a thesis</h2><p class='mut'>Tap an asset class to open it. Ideas that don't qualify yet "
             "(conviction under 40, fewer than 2 independent supporting facts, or more against than for) are in a second fold.</p>")
    h.append(extras.get("ipos_html", ""))
    scs = extras.get("scan")
    if scs:
        h.append(f"<p class='mut'>Stock scan today: {scs['listed']:,} NYSE/Nasdaq listings → {scs['liquid']:,} liquid "
                 f"(≥ ${SCAN['min_dollar_vol'] / 1e6:.0f}m a day, price ≥ ${SCAN['min_price']:.0f}) → {scs['trending']:,} trending → "
                 f"{scs['shortlist']} checked in full → {int((df.qualifies & df.scan.fillna(False)).sum()) if 'scan' in df else 0} qualify. "
                 "Scanned names are tagged <span class='scan'>scan</span>.</p>")
    def idea_rows(sub):
        out_ = []
        for _, r in sub.iterrows():
            chg_html = f" <span class='badge {r.change}'>{r.change}</span>" if r.get("change") else ""
            out_.append(f"<tr><td><span class='{dcls(r)}'>{r.direction}</span> {nm_html(r)}{chg_html}</td>"
                        f"<td><span class='badge {r.state}'>{r.state}</span> <b>{r.conviction:.0f}</b></td>"
                        f"<td class='mut'>{evidence_summary(r)}</td><td class='mut'>{esc(r.timing)}</td>"
                        f"<td class='n'>entry {fmt_price(r.entry)}<br>stop {fmt_price(r.stop)}</td></tr>")
        return "<table class='stack'><tr class='hd'><th>Idea</th><th>State · conviction</th><th>For / against</th><th>Timing</th><th>Levels</th></tr>" + "".join(out_) + "</table>"
    for cls in ["Equities", "Stocks", "Bonds", "FX", "Commodities"]:
        sub = df[(df.asset_class == cls) & (df.direction != "—")].copy()
        if sub.empty:
            continue
        sub["o"] = sub.state.map(STATE_ORDER)
        q = sub[sub.qualifies].sort_values(["conviction", "o"], ascending=[False, True])
        nq = sub[~sub.qualifies].sort_values("conviction", ascending=False)
        fresh = int((q.state == "FRESH").sum())
        more = lambda x, k: (f"<p class='mut'>…and {len(x) - k} more in history/ideas_*.csv.</p>" if len(x) > k else "")
        h.append(f"<details class='fold'><summary>{cls} · {len(q)} qualify" + (f" · {fresh} FRESH" if fresh else "") + "</summary>"
                 + (idea_rows(q.head(60)) + more(q, 60) if len(q) else "<p class='mut'>None qualify.</p>")
                 + (f"<details class='fold'><summary class='mut'>{len(nq)} that don't qualify yet</summary>{idea_rows(nq.head(40))}{more(nq, 40)}</details>" if len(nq) else "")
                 + "</details>")
    # ---------- 6 unexplained
    un = df[df.state == "UNEXPLAINED"].copy()
    h.append("<h2 id='moves'>9 · Unexplained moves</h2><p class='mut'>Big trends with no thesis in this model. Not ideas: prompts to find out why.</p>")
    if un.empty:
        h.append("<p class='mut'>None.</p>")
    else:
        un["a"] = un.r3.abs(); un = un.sort_values("a", ascending=False)
        rows_ = "".join(f"<tr><td>{nm_html(r)}</td><td class='n'>3m {pct(r.r3, 0)} · 12m {pct(r.r12, 0)}</td>"
                        f"<td>{headlines_html(NEWS.get(r.ticker)).replace('Recent headlines:', '') or '<span class=mut>no headlines</span>'}</td></tr>" for _, r in un.iterrows())
        h.append(f"<details class='fold'{' open' if len(un) <= 5 else ''}><summary>{len(un)} unexplained moves</summary>"
                 f"<table class='stack'><tr class='hd'><th>Instrument</th><th>Move</th><th>Possible reason (recent headlines)</th></tr>{rows_}</table></details>")
    # ---------- 7 scorecard
    h.append("<h2 id='score'>10 · Scorecard: how past ideas did</h2>")
    if sc is not None and sc.attrs.get("verdict"):
        v_ = sc.attrs["verdict"]; col_ = "#3ecf8e" if v_.startswith("YES") else "#f5c451" if v_.startswith("NOT YET") else "#9aa0aa"
        h.append(f"<div class='card'><b>Does conviction predict returns?</b> <span style='color:{col_}'>{esc(v_)}</span></div>")
    if sc is None or sc.empty:
        h.append("<p class='mut'>Not enough history yet. Ideas need at least 5 trading days to be scored; it fills up automatically with daily runs.</p>")
    else:
        cell = lambda r_, h_: (f"{int(r_[f'n{h_}'])} · {r_[f'hit{h_}']:.0%} hit · {r_[f'avg{h_}']:+.1%} avg · {r_[f'stop{h_}']:.0%} stopped"
                               if pd.notna(r_.get(f"n{h_}")) else "–")
        rows_ = "".join(f"<tr><td><b>{esc(r_['group'])}</b></td><td class='mut'>1 week: {cell(r_, 5)}</td><td class='mut'>1 month: {cell(r_, 21)}</td>"
                        f"<td class='mut'>3 months: {cell(r_, 63)}</td></tr>" for _, r_ in sc.iterrows())
        h.append(f"<details class='fold' open><summary>Results by group</summary><table class='stack'><tr class='hd'><th>Group</th><th>After 1 week</th>"
                 f"<th>After 1 month</th><th>After 3 months</th></tr>{rows_}</table>"
                 "<p class='mut'>Each idea is logged when it first qualifies (data/idea_log.csv) and scored from the logged price. Hit = moved the right way. "
                 "For EARLY ideas the log price is before the trigger, so treat them as a rough guide. Under about 30 ideas per row is mostly noise. "
                 "Ideas that stopped trading (delisted, acquired) are scored at their last price, so failures aren't hidden"
                 + (f" ({sc.attrs.get('delisted')} so far)" if sc.attrs.get("delisted") else "") + ". Setup rows show whether the entry tags add anything.</p></details>")
    # ---------- 8 alerts
    h.append("<h2 id='alerts'>11 · Alerts to set</h2>")
    if al.empty:
        h.append("<p class='mut'>No actionable ideas, so no alerts.</p>")
    else:
        rows_ = "".join(f"<tr><td><b>{esc(a.alert)}</b> {esc(a.idea)} <span class='mut'>{esc(a.symbol)}</span></td>"
                        f"<td class='n'>{esc(a.condition)} {fmt_price(a.level)}</td><td class='mut'>{esc(a.meaning)}</td></tr>" for a in al.itertuples())
        h.append(f"<details class='fold'><summary>{len(al)} alert levels (TradingView or your broker)</summary>"
                 f"<table class='stack'><tr class='hd'><th>Alert</th><th>Level</th><th>Meaning</th></tr>{rows_}</table>"
                 "<p class='mut'>Also saved as data/tradingview_alerts.csv. data/tradingview_watchlist.txt imports the symbols into TradingView (Watchlist menu → Import list); "
                 "alerts must be set by hand.</p></details>")
    # ---------- method
    h.append(rules_html(R))
    h.append("</div></body></html>")
    return "".join(h)



# ============================================================================ regime-only mode
REGIME_NAME = {"ON": "EASING", "NEUTRAL": "NEUTRAL", "OFF": "TIGHTENING"}     # display names; ON/OFF stay as internal keys
def rname(L) -> str:
    return REGIME_NAME.get(str(L), str(L))

REGIME_TABS = [("today", "Today"), ("markets", "Markets"), ("crypto", "Crypto"), ("score", "Rules & evidence")]
REGIME_TAB_OF = {"positions": "today", "regime": "today", "playbook": "today", "markets": "markets", "crypto": "crypto"}
REGIME_TODAY = ["regime", "playbook", "positions"]

STANCE = {"ON": ("Risk-on", "#3ecf8e", "normal exposure to equities and crypto; don't short risk assets."),
          "NEUTRAL": ("No signal", "#9aa0aa", "the regime isn't telling you anything: keep your normal allocation and don't fight the trend either way."),
          "OFF": ("Defensive", "#ff6b6b", "cut exposure to equities, crypto and high-beta assets; no new longs there; keep dry powder.")}

def playbook_html(R: dict, bt: dict | None) -> str:
    """What the regime has meant historically, and what to do with it. Every number comes from the backtests."""
    lab = R["label"]; name, col, what = STANCE[lab]
    B = R.get("backtest") or {}
    mdl = R.get("model", "v2")
    bl = (B.get("models", {}).get(mdl, {}) or {}).get("by_label", {})
    share = (B.get("models", {}).get(mdl, {}) or {}).get("share", {})
    rows = ""
    for L in ("ON", "NEUTRAL", "OFF"):
        cells = ""
        for t in ("SPY", "QQQ", "BTC-USD"):
            x = bl.get(L, {}).get(t)
            cells += (f"<td class='n'>{x['fwd3m']:+.1%}<br><span class='mut'>{x['up3m']:.0%} up</span></td>" if x else "<td class='n mut'>–</td>")
        now = " style='outline:1px solid #f5c451'" if L == lab else ""
        rows += (f"<tr{now}><td><span class='big {L}' style='font-size:13px'>{rname(L)}</span><br><span class='mut'>{share.get(L, 0):.0%} of weeks</span></td>"
                 f"{cells}<td>{STANCE[L][0]}</td></tr>")
    ag = ((bt or {}).get("overall", {}) or {}).get("Qualifying, against the regime", {})
    wi = ((bt or {}).get("overall", {}) or {}).get("Qualifying, with the regime", {})
    cross = (f"<li>Trades <b>against</b> the regime lost <b>{ag['mean']:+.1%}</b> on average over 3 months (95% range {ag['lo']:+.1%} to {ag['hi']:+.1%}, "
             f"{ag['n']:,} trades); trades <b>with</b> it made {wi['mean']:+.1%} (range {wi['lo']:+.1%} to {wi['hi']:+.1%}). "
             "This is the strongest finding: the regime tells you what <i>not</i> to do.</li>"
             if ag.get("n") and wi.get("n") and ag.get("lo") is not None else "")
    liq = ((bt or {}).get("liquidity", {}) or {}).get("SPY", {}).get("all", {})
    lv = (f"<li>The level of the score has a modest link to the next 3 months of SPY (rank correlation {liq['level']:+.2f}); its recent change has none "
          f"({liq['change']:+.2f}). So the turning-point watch is shown as context only.</li>" if liq.get("level") is not None else "")
    return (f"<h2 id='playbook'>Playbook: what to do with the regime</h2>"
            f"<div class='card' style='border-left:3px solid {col}'><p style='margin:0 0 6px'><b style='color:{col}'>{rname(lab)} · {name}:</b> {what}</p>"
            "<p class='mut' style='margin:0'>Use it as a backdrop for your own positions and sizing, not as a buy/sell timer.</p></div>"
            "<table class='mon'><tr class='hd'><th>Regime</th><th class='n'>SPY next 3m</th><th class='n'>QQQ next 3m</th><th class='n'>BTC next 3m</th><th>Stance</th></tr>"
            + rows + "</table><p class='mut'>Average return over the following 3 months, weekly readings since "
            + esc(str(B.get("start", "2006"))) + " (Bitcoin from late 2014; data lagged by publication delays). Today's row is outlined.</p>"
            "<h3>What the evidence says</h3><ul class='pl'>"
            + "".join(f"<li>SPY over the next 3 months: easing {bl['ON']['SPY']['fwd3m']:+.1%}, neutral {bl['NEUTRAL']['SPY']['fwd3m']:+.1%}, "
                      f"tightening {bl['OFF']['SPY']['fwd3m']:+.1%}"
                      + (f"; Bitcoin: easing {bl['ON']['BTC-USD']['fwd3m']:+.1%}, tightening {bl['OFF']['BTC-USD']['fwd3m']:+.1%}" if 'BTC-USD' in bl.get('ON', {}) and 'BTC-USD' in bl.get('OFF', {}) else "")
                      + ".</li>" for _ in [0] if all(L in bl and 'SPY' in bl[L] for L in ('ON', 'NEUTRAL', 'OFF')))
            + cross + lv +
            "<li>Stock selection is switched off: in the monthly backtest the best-idea picks didn't beat random picks with the same risk, and "
            "higher conviction ranked trades slightly <i>worse</i>. <a href='backtest/'>Backtest ↗</a></li></ul>")

def regime_rules_html(R: dict) -> str:
    step = lambda title, body, open_=False: f"<details class='fold'{' open' if open_ else ''}><summary>{title}</summary>{body}</details>"
    ul = lambda xs: "<ul class='pl'>" + "".join(f"<li>{x}</li>" for x in xs) + "</ul>"
    v2_rows = "".join(f"<tr><td>{esc(lab)}</td><td class='mut'>{esc(why)}</td></tr>" for _, lab, why in V2_INPUTS)
    return ("<div class='rules'><h2 id='rules'>Rules and evidence</h2>"
            + step("1 · The liquidity regime", ul([
                f"Model in use: <b>{R.get('model', 'v1')}</b>, chosen by a weekly backtest since 2006 (rank correlation with SPY/QQQ/BTC over the next 3 months).",
                f"v2: 10 inputs, each scaled by tanh(change ÷ its 3-year standard deviation) and averaged. EASING at +{REGIME_V2_ON:.2f} or above, "
                f"TIGHTENING at −{REGIME_V2_ON:.2f} or below, 2 weeks in a row. Data lagged by publication delay (CPI 7 weeks, M2 9, BoJ 6, ECB and NFCI 1).",
                "v1 (fallback): 6 yes/no votes, EASING at +0.4, TIGHTENING at −0.4."])
                + f"<table class='mon'><tr class='hd'><th>Input</th><th>Why it matters</th></tr>{v2_rows}</table>", True)
            + step("2 · Playbook", ul([
                f"<b>EASING</b>: {STANCE['ON'][2]}", f"<b>NEUTRAL</b>: {STANCE['NEUTRAL'][2]}", f"<b>TIGHTENING</b>: {STANCE['OFF'][2]}",
                "Your positions are checked daily: stop, base / stretch target, a 30-day time stop, and a flag when the regime turns against a position."]))
            + step("3 · Why stock selection is off", ul([
                "Monthly backtest 2006–2026 (about 15,000 simulated trades, next-open entry, gap-aware stops, costs): best-idea picks did not beat "
                "random picks matched on date, direction and volatility; conviction had a slightly negative link to returns (t = −3.2).",
                "Pre-registered tests passed: trades against the regime lose (clearly); the walk-forward expected-value score ranks trades a little. "
                "Failed: conviction, CONFIRMED-before-FRESH, and the liquidity change beating its level.",
                "The engine is kept, not deleted: set the repository variable MODE to <code>full</code> to switch it back on. "
                "<a href='backtest/'>Full backtest ↗</a>"]))
            + "<p class='mut' style='font-size:11px'>Generated from data, not investment advice.</p></div>")

def render_regime(R, asof, demo, extras: dict) -> str:
    evs = extras.get("events", [])
    near = [f"{n} in {k} day{'s' if k != 1 else ''}" for d_, n, k in evs if k <= EVENT_WINDOW]
    name, col, what = STANCE[R["label"]]
    tr = R.get("trend")
    h = [f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
         f"<title>Liquidity Regime {asof}</title><style>{CSS}</style></head><body><div class='w'>",
         f"<h1>Liquidity Regime</h1><div class='mut'>As of {asof}{' · DEMO DATA (synthetic, not real markets)' if demo else ''}"
         " · A market backdrop, not trade signals. Not investment advice.</div>"]
    g = [f"<div class='card glance' id='glance'><div class='row'><span class='big {R['label']}' style='font-size:26px'>{R['label']}</span>"
         f"<span>Liquidity score {R['score']:+.2f}"
         + ("" if tr is None else f" · {'improving' if tr > 0.05 else 'deteriorating' if tr < -0.05 else 'steady'} ({tr:+.2f} in 4 weeks)")
         + f"</span></div><p style='margin:6px 0'><b style='color:{col}'>{name}:</b> {what}</p>"
         + monitor_strip(extras.get("monitor", []))]
    CX = extras.get("crypto")
    if CX:
        cr_ = CX["regime"]; colc = {"UPTREND": "ON", "DOWNTREND": "OFF"}.get(cr_["label"], "NEUTRAL")
        g.append(f"<p>Crypto trend: <span class='{colc}'><b>{cr_['label']}</b></span> · BTC {pct(cr_['vs120'])} vs its 120-day average</p>")
    if near:
        g.append(f"<p style='color:#f5c451'>⚠ Event risk: {esc('; '.join(near))}</p>")
    g.append("</div>")
    h.append("".join(g))
    h.append(regime_section(R, evs, "Liquidity regime"))
    h.append(playbook_html(R, extras.get("bt_summary")))
    if extras.get("positions_html"):
        h.append(extras["positions_html"])
    h.append(monitor_section(extras.get("monitor", []), 1, open_groups=("Global indices", "Rates", "Spreads")))
    if extras.get("crypto"):
        h.append(crypto_section(extras.get("crypto"), 2, evs))
    h.append(regime_rules_html(R))
    h.append("</div></body></html>")
    return "".join(h)

# ============================================================================ the rules (last tab)
def validation_banner() -> str:
    """Honest status line from the latest backtest summary, if there is one."""
    msg = ("<b>Not yet validated.</b> The year-end backtest found no proven edge in the best-idea picks (they did worse than random picks "
           "with the same rules). Treat these as research ideas, not signals, until the monthly backtest and the live scorecard say otherwise.")
    return f"<div class='card' style='border-left:3px solid #f5c451'><p style='margin:0'>⚠ {msg} <a href='backtest/'>Backtest ↗</a></p></div>"

def rules_html(R: dict) -> str:
    """Every rule the engine uses, written from the live settings so the page can't drift from the code."""
    T_ = TRADE; act = R.get("model", "v1")
    step = lambda title, body, open_=False: f"<details class='fold'{' open' if open_ else ''}><summary>{title}</summary>{body}</details>"
    ul = lambda xs: "<ul class='pl'>" + "".join(f"<li>{x}</li>" for x in xs) + "</ul>"
    n_core = len(UNIVERSE)
    v2_rows = "".join(f"<tr><td>{esc(lab)}</td><td class='mut'>{esc(why)}</td></tr>" for _, lab, why in V2_INPUTS)
    out = ["<div class='rules'><h2 id='rules'>Rules: how ideas are generated</h2>",
           "<p class='mut'>The view comes from evidence; price only decides <i>when</i>. An idea needs a reason (liquidity, fundamentals, "
           "positioning), the market agreeing, and a payoff worth the risk. Every number below is read from the settings this report ran with.</p>",
           step("1 · Universe: what gets looked at", ul([
               f"<b>Core list</b>: {n_core} instruments across indices, sectors, single stocks (US and Hong Kong), Treasuries, credit, FX, commodities and Bitcoin.",
               f"<b>Broad scan</b>: every NYSE/Nasdaq listing (incl. ADRs) priced at least ${SCAN['min_price']:.0f} and trading at least "
               f"${SCAN['min_dollar_vol'] / 1e6:.0f}m a day (50-day average), and trending either way (FRESH, CONFIRMED or EARLY, see step 5).",
               f"Survivors are ranked on the cheap evidence (liquidity regime + SEC filings); the top {SCAN['shortlist']} get the full check. "
               "Yesterday's qualifying scan names are always re-checked, so an idea can't silently vanish.",
               "Recent IPOs (under 210 trading days) are tracked separately in the IPO watch; delisted ideas are scored at their last price."]), True),
           step("2 · Liquidity regime: the backdrop", ul([
               f"Model in use: <b>{act}</b>. The weekly backtest (since 2006, SPY/QQQ/BTC 1- and 3-month forward returns) picks it: v2 is used only if "
               "its rank correlation with the next 3 months is above +0.02 and beats v1 by 0.02.",
               f"<b>v2</b>: 10 graded inputs, each scaled by tanh(change ÷ its 3-year standard deviation) to −1…+1 and averaged. "
               f"ON at +{REGIME_V2_ON:.2f} or above, OFF at −{REGIME_V2_ON:.2f} or below, needing 2 weeks in a row. Data is lagged by its "
               "publication delay (CPI 7 weeks, M2 9, BoJ 6, ECB and NFCI 1).",
               "<b>v1</b>: 6 yes/no votes (Fed not tightening, curve positive, real Fed funds under 2%, net liquidity rising, global balance sheets rising, "
               "credit spreads tightening). ON at +0.4, OFF at −0.4."])
               + f"<table class='mon'><tr class='hd'><th>v2 input</th><th>Why it matters</th></tr>{v2_rows}</table>"),
           step("3 · Evidence: the facts that vote", ul([
               "<b>Cyclical equities, sectors, industrial metals</b>: the liquidity inputs (together worth 3 facts). <b>Defensives</b>: the same, reversed, at 60% conviction.",
               "<b>US stocks</b>: liquidity regime (1 fact); next-year EPS estimate change over 90 days (±1%); analyst rating trend (Finnhub); "
               "revenue growth from SEC filings (long above +10% a year, short below 0%); operating margin change (±0.5pp); forward vs trailing EPS "
               "(long above +10%); insider open-market buying (SEC Form 4; sales ignored); sector ETF leading or lagging the S&amp;P 500 (half a fact); "
               f"relative strength vs the index over {RS_DAYS} days (±5%).",
               "<b>Treasuries / short rates</b>: Fed funds 6-month change, what the 2-year already prices vs Fed funds, CPI 6-month change, credit spreads.",
               "<b>Inflation assets</b>: CPI direction, 10-year real yield. <b>Credit</b>: HY spread change, regime. <b>Gold</b>: real yields, dollar index.",
               "<b>FX</b>: change in the 3-month interest-rate gap vs USD; AUD/NZD follow the regime, JPY/CHF move against it.",
               "<b>All futures markets</b>: speculator positioning from CFTC reports (crowded = against, washed out = for).",
               "Each fact has a <b>strength</b> of 0.3–1.0: its percentile versus the same fact across today's stocks (fixed bands elsewhere)."])),
           step("4 · Conviction: is the case strong enough?", ul([
               "Direction = the weighted majority of the votes. No price data is used here.",
               "Conviction = 100 × (supporting strength − ½ × opposing strength) ÷ max(total weight, 5 for stocks / 4 otherwise). "
               "So 100 needs 5 (or 4) agreeing facts that are all very strong.",
               "<b>Qualifies</b> when conviction ≥ 40, at least 2 facts' worth of support, and more facts for than against."])),
           step("5 · Timing: is the market agreeing?", ul([
               f"Price vs its 50- and 200-day averages. A 50-day cross only counts on a close {CROSS_BUFFER} ATR beyond the average, and is only undone by a close that far back.",
               "<b>FRESH</b>: both averages agree, crossed in the last 15 trading days, under 2.5 ATR past the 50-day. "
               "<b>CONFIRMED</b>: 16–60 days. <b>MATURE</b>: over 60 days. <b>STRETCHED</b>: more than 3 ATR past the 50-day.",
               "<b>EARLY</b>: thesis ready, price not yet; the trigger is a close beyond the 50-day (+ buffer) or the 200-day. "
               "<b>CONTRADICTED</b>: price is on the wrong side of both averages."])),
           step("6 · Plan, upside and asymmetry", ul([
               "Entry: today's price (the 50-day for STRETCHED, the trigger for EARLY). Stop: beyond the 50-day by 1 ATR and at least 1.5 ATR from entry.",
               f"Size: risks {RISK_PER_IDEA:.0%} of the account at the stop, capped at {T_['max_notional']:.0%} of the account in notional.",
               "Upside comes from up to four sources: the 52-week high/low (skipped within 2%), the 3-month 1σ move, the analysts' average target, "
               "and forward EPS × the industry peers' median forward P/E.",
               "<b>Base target</b> = the median of those, capped at a 3-month 2σ move. <b>Stretch</b> = the best of them (incl. 2σ and the analysts' high/low target).",
               f"<b>Asymmetry</b> = base upside ÷ downside to the stop. A best idea needs at least <b>{T_['min_payoff']:.0f} : 1</b>, "
               f"which breaks even at a {1 / (1 + T_['min_payoff']):.0%} hit rate."])),
           step("7 · Best ideas: building the book", ul([
               "Candidates: qualifying, FRESH or CONFIRMED, tradable, at least the minimum asymmetry, and no earnings in the next "
               f"{T_['earn_buffer_days']} days.",
               f"Tradable: liquid (≥ ${T_['min_dollar_vol'] / 1e6:.0f}m a day). Longs ≥ ${T_['long_min_price']:.0f} and ≥ ${T_['long_min_cap'] / 1e6:.0f}m market cap. "
               f"Shorts ≥ ${T_['short_min_price']:.0f}, ≥ ${T_['short_min_cap'] / 1e9:.0f}bn, short interest under {T_['short_max_si']:.0%}, no Hong Kong.",
               "Ranked by conviction, then timing (FRESH first), then asymmetry.",
               f"Picked like a portfolio: at most {CLASS_CAP.get('Stocks', 2)} stocks and 2 per other asset class, one per industry, and correlation "
               f"under {T_['max_corr']} (6 months of daily returns, in the idea's direction) with ideas already picked.",
               f"Slots by regime: ON {TOP_N['ON']}, NEUTRAL {TOP_N['NEUTRAL']}, OFF {TOP_N['OFF']}.",
               "<b>Next up</b>: the best EARLY ideas (up to 4), same filters, act only on the trigger. "
               "<b>Against the regime</b>: up to 3 ideas with conviction ≥ 65 that fight the backdrop, shown but never forced into the book."])),
           step(f"7b · Rules v2 ({'in use' if RULES == 'v2' else 'built, not yet in use'})", ul([
               "Built after the first backtest review. v1 stays frozen (branch v1-frozen) so both can be compared on the same history.",
               "<b>Regime as a risk budget</b>: best ideas only with the liquidity regime; when NEUTRAL at half risk; never against it.",
               "<b>Timing</b>: CONFIRMED first; FRESH only once the cross is 5+ trading days old (FRESH was the worst state in the backtest).",
               f"<b>Earnings facts counted once</b>: EPS revisions, ratings, revenue, margins and forward EPS together weigh at most {EARN_GROUP_CAP:.0f} facts.",
               "<b>Expected value instead of 3:1</b>: from the backtest, how often similar past trades (same direction, regime fit, timing state, target distance "
               "in standard deviations and volatility band) hit the target first, the stop first or neither. EV = those odds × the payoffs − costs "
               "(spread by liquidity, borrow for shorts), minus one standard error as a safety margin. Must be positive; ranked by EV per unit of volatility.",
               f"<b>Size</b>: 1% risk (0.5% when NEUTRAL), notional capped at the smaller of {TRADE['max_notional']:.0%} and {VOL_BUDGET:.0%} ÷ annual volatility.",
               "<b>Exits</b>: also when the regime turns against the position, or after 30 trading days with under a quarter of the move to target (time stop).",
               "<b>Liquidity direction of travel</b> (13-week change) is shown on the Markets tab but not used until the backtest shows it adds information."])),
           step("8 · Pitch and grade", ul([
               "Each best / next-up idea gets a written pitch: the case, why now, what's priced in, 3-month scenarios with market-implied odds "
               "(no-drift simulation using options-implied or realised volatility), catalysts, risks, what would change the view, and how to put it on.",
               "Checklist: thesis, timing, regime fit, asymmetry, tradable, no earnings in 5 days, not crowded, independent of the other picks.",
               "<b>A</b> = no fails and at most 1 soft spot. <b>C</b> = 2+ fails or not tradable. <b>B</b> = everything else. Grades are logged so the scorecard can test them."])),
           step("9 · Getting out and checking the work", ul([
               "<b>Get out</b>: a previous best or next-up idea that no longer qualifies, flips direction or closes beyond its stop.",
               "<b>Your positions</b> (private, encrypted): exit on the stop or a broken thesis; partial profits at the base target; most of it at the stretch target.",
               "<b>Scorecard</b>: every idea is logged and marked to market at 1 and 3 months, by conviction band, grade and setup.",
               "<b>Backtest</b>: ideas rebuilt at every month-end since 2006 with only the data available then, traded with next-open entry, "
               "gap-aware stops and costs; v1 and v2 rules compared against matched random picks, judged by tests written down before the run. "
               "<a href='backtest/'>Open the backtest ↗</a>"])),
           "<p class='mut' style='font-size:11px'>Generated from data, not investment advice.</p></div>"]
    return "".join(out)

# ============================================================================ TradingView export
TV_MAP = {  # Yahoo ticker -> TradingView symbol (anything not listed: US tickers pass through as-is)
    "DX-Y.NYB": "TVC:DXY", "GC=F": "COMEX:GC1!", "SI=F": "COMEX:SI1!", "HG=F": "COMEX:HG1!",
    "CL=F": "NYMEX:CL1!", "BZ=F": "TVC:UKOIL", "NG=F": "NYMEX:NG1!", "ZC=F": "CBOT:ZC1!",
    "ZW=F": "CBOT:ZW1!", "ZS=F": "CBOT:ZS1!", "BTC-USD": "BITSTAMP:BTCUSD", "^HSI": "HSI:HSI",
}

def tv_symbol(t: str) -> str:
    if t in TV_MAP:
        return TV_MAP[t]
    if t.endswith(".HK"):
        return "HKEX:" + str(int(t[:-3]))              # 0700.HK -> HKEX:700
    if t.endswith("=X"):
        return "FX:" + t[:-2]                           # EURUSD=X -> FX:EURUSD
    return t.replace("-", ".")                          # BRK-B -> BRK.B

def alert_rows(df: pd.DataFrame) -> pd.DataFrame:
    """One or two price alerts per actionable idea: the trigger (EARLY) and the stop (active ideas)."""
    rows = []
    act = df[df.qualifies & df.state.isin(["FRESH", "CONFIRMED", "MATURE", "STRETCHED", "EARLY"])]
    act = act[act.best_idea | act.next_up | act.state.isin(["FRESH", "CONFIRMED"])]
    for _, r in act.sort_values("conviction", ascending=False).iterrows():
        d = 1 if r.direction == "LONG" else -1
        base = {"symbol": tv_symbol(r.ticker), "idea": f"{r.direction} {r['name']}", "state": r.state,
                "conviction": int(r.conviction)}
        if r.state == "EARLY" and pd.notna(r.get("trigger_level")):
            rows.append({**base, "alert": "TRIGGER", "condition": f"close {'crosses up' if d > 0 else 'crosses down'}",
                         "level": round(float(r.trigger_level), 4), "meaning": "price now confirms the thesis: idea becomes active"})
        if r.state == "STRETCHED" and pd.notna(r.get("entry")):
            rows.append({**base, "alert": "PULLBACK", "condition": f"price {'crosses down' if d > 0 else 'crosses up'}",
                         "level": round(float(r.entry), 4), "meaning": "back near the 50-day average: better entry zone"})
        if (r.best_idea or r.next_up) and pd.notna(r.get("target_base")):
            for k, col_ in (("TARGET BASE", "target_base"), ("TARGET STRETCH", "target_stretch")):
                rows.append({**base, "alert": k, "condition": f"price {'crosses up' if d > 0 else 'crosses down'}",
                             "level": round(float(r[col_]), 4), "meaning": "profit target: consider taking partial profits / trailing the stop"})
        if pd.notna(r.get("stop")):
            rows.append({**base, "alert": "STOP", "condition": f"close {'crosses down' if d > 0 else 'crosses up'}",
                         "level": round(float(r.stop), 4), "meaning": "idea is wrong: exit / do not enter"})
    return pd.DataFrame(rows)

def write_tradingview(df: pd.DataFrame, out: str) -> tuple[str, str]:
    """Watchlist file for TradingView's 'Import list' (sections with ###) and an alert-level sheet."""
    sec = [("BEST IDEAS", df[df.best_idea]), ("NEXT UP (wait for trigger)", df[df.next_up]),
           ("OTHER ACTIVE IDEAS", df[df.qualifies & df.state.isin(["FRESH", "CONFIRMED", "MATURE", "STRETCHED"]) & ~df.best_idea])]
    parts = []
    for title, sub in sec:
        syms = [tv_symbol(t) for t in sub.sort_values("conviction", ascending=False).ticker]
        if syms:
            parts.append(f"###{title}," + ",".join(syms))
    wl = dpath(out, "tradingview_watchlist.txt")
    with open(wl, "w") as fh:
        fh.write(",".join(parts) + "\n")
    al = dpath(out, "tradingview_alerts.csv")
    alert_rows(df).to_csv(al, index=False)
    return wl, al

# ============================================================================ check a past trade (point-in-time)
def finnhub_recs_asof(t: str, key: str, asof: dt.date) -> dict:
    """Analyst rating trend using only monthly snapshots dated on or before `asof`."""
    try:
        rows = _get_json(f"{FH}/stock/recommendation?symbol={t.replace('-', '.')}&token={key}")
    except Exception:
        return {}
    rows = sorted([r for r in rows if r.get("period", "9999") <= str(asof)], key=lambda r: r["period"], reverse=True)
    if len(rows) < 4:
        return {}
    score = lambda p: (2 * p.get("strongBuy", 0) + p.get("buy", 0) - p.get("sell", 0) - 2 * p.get("strongSell", 0)) / \
        max(1, sum(p.get(k, 0) for k in ("strongBuy", "buy", "hold", "sell", "strongSell")))
    return {"rec_now": score(rows[0]), "rec_3m": score(rows[3]),
            "rec_n": sum(rows[0].get(k, 0) for k in ("strongBuy", "buy", "hold", "sell", "strongSell"))}

def evaluate_stock(t: str, prices: dict, macro: dict, fund: dict, side: int):
    R = macro_regime(macro)
    E = macro_evidence("stock", R, macro, prices, fund, t)
    d, conv, n_for, n_against, w_for = score_thesis(E, "stock")
    pf = price_frame(prices[t])
    tm = timing(pf, side)
    qualifies = bool(d) and conv >= 40 and w_for >= 2 and n_for > n_against
    return {"R": R, "E": E, "dir": d, "conv": conv, "n_for": n_for, "n_against": n_against, "tm": tm, "pf": pf,
            "qualifies": qualifies}

def check_trade(ticker: str, date: str, side_txt: str, out: str, demo_data=None):
    import re
    if not re.fullmatch(r"[A-Za-z0-9.\-]{1,12}", ticker):
        sys.exit("Ticker looks invalid.")
    D = dt.date.fromisoformat(date)
    side = 1 if side_txt.lower().startswith("l") else -1
    t = ticker.upper()
    print(f"Checking {'LONG' if side > 0 else 'SHORT'} {t} from {D} ...")
    if demo_data:
        prices, macro, fund_now = demo_data
        fund_now = dict(fund_now.get(t, {}))
        fund_then = {k: v for k, v in fund_now.items() if k.startswith(("sec_", "rec_", "insider"))}   # no Yahoo data 'then'
    else:
        macro = load_macro_live((D - dt.timedelta(days=900)).isoformat())
        prices = load_prices_live(sorted({t, "SPY", "^HSI", "DX-Y.NYB", *PROXY_TICKERS}), out)
        if t not in prices:
            sys.exit(f"No price data for {t}.")
        # THEN: only information available on D (Yahoo EPS revisions are left out: no history available)
        fund_then = {}
        if is_us_stock(t):
            fund_then.update(load_sec([t], asof=str(D)).get(t, {}))
            ins = load_insiders([t], out, asof=D).get(t)
            if ins:
                fund_then["insider"] = ins
            if FINNHUB_KEY:
                fund_then.update(finnhub_recs_asof(t, FINNHUB_KEY, D))
        # NOW: everything available today
        fund_now = load_fundamentals_live([t]).get(t, {})
        if is_us_stock(t):
            fund_now.update(load_sec([t]).get(t, {}))
            ins = load_insiders([t], out).get(t)
            if ins:
                fund_now["insider"] = ins
            if FINNHUB_KEY:
                fund_now.update(finnhub_recs_asof(t, FINNHUB_KEY, dt.date.today()))
    ts_D = pd.Timestamp(D)
    cut = lambda ser: ser[ser.index <= ts_D] if ser is not None and hasattr(ser, "index") else ser
    macro_then = {k: (cut(v) if isinstance(v, pd.Series) else v) for k, v in macro.items() if not k.startswith("_")}
    prices_then = {k: v[v.index.normalize() <= ts_D] for k, v in prices.items()}
    if not demo_data:
        macro_then, _ = fill_macro_gaps(macro_then, prices_then)
        macro, _ = fill_macro_gaps(macro, prices)
    if len(prices_then[t]) < 210:
        sys.exit(f"Not enough price history before {D} for {t}.")
    then = evaluate_stock(t, prices_then, macro_then, fund_then, side)
    now = evaluate_stock(t, prices, macro, fund_now, side)
    # what happened after D
    full = prices[t]
    after = full[full.index.normalize() > ts_D]
    entry = float(prices_then[t]["Close"].iloc[-1])
    stop = then["tm"]["stop"]
    last = float(full["Close"].iloc[-1])
    ret = side * (last / entry - 1)
    if len(after):
        worst = side * ((after["Low"].min() if side > 0 else after["High"].max()) / entry - 1)
        best = side * ((after["High"].max() if side > 0 else after["Low"].min()) / entry - 1)
        hit = after[(after["Low"] <= stop)] if side > 0 else after[(after["High"] >= stop)]
        stop_hit = hit.index[0].date() if len(hit) else None
    else:
        worst = best = 0.0; stop_hit = None
    agrees = then["dir"] == side
    would_be_best = then["qualifies"] and agrees and then["tm"]["state"] in ("FRESH", "CONFIRMED")
    # verdict text
    lines_then = [f"Thesis: {'LONG' if then['dir'] > 0 else 'SHORT' if then['dir'] < 0 else 'none'}, conviction {then['conv']:.0f} "
                  f"({then['n_for']} for / {then['n_against']} against). Regime {then['R']['label']} ({then['R']['score']:+.2f}).",
                  f"Timing from your side: {then['tm']['state']}. {then['tm']['timing']}",
                  ("It would have been a best-idea candidate." if would_be_best else
                   "It would have agreed with your direction but not ranked as a best idea." if agrees and then["qualifies"] else
                   "It would have agreed with your direction, but the evidence was too thin to qualify." if agrees else
                   "It would NOT have supported this trade.")]
    st_now = now["tm"]["state"]
    action = ("Stop was hit: the engine would have had you out." if stop_hit else
              "Thesis has flipped against you: the engine would exit." if now["dir"] == -side else
              "Price is moving against you (wrong side of both averages): the engine would exit or tighten the stop." if st_now == "CONTRADICTED" else
              "No thesis left either way: the trade now rests on price alone; keep the stop tight." if now["dir"] == 0 else
              f"Thesis intact but price hasn't confirmed yet: keep the stop at {fmt_price(stop)}, don't add until {now['tm']['timing'].split('Trigger: ')[-1]}" if st_now == "EARLY" else
              "Working but stretched far above the 50-day average: don't add here; a partial trim is reasonable." if st_now == "STRETCHED" else
              "Thesis and price both support the trade: the engine would hold.")
    if then["tm"]["state"] in ("EARLY", "CONTRADICTED") and agrees:
        lines_then.append("Note: you bought before price confirmed the thesis, which the engine would have treated as early.")
    # report
    sp = {"c": full["Close"].iloc[-300:], "ma50": full["Close"].rolling(50).mean().iloc[-300:], "stop": stop,
          "trigger": prices_then[t].index[-1], "level": None}
    ev_rows = lambda E, d: "".join(f"<tr><td class='{'ok' if e['vote'] == d else 'no'}'>{'✓' if e['vote'] == d else '✗'}</td>"
                                   f"<td>{esc(e['label'])}</td><td class='n'>{esc(e['value'])}</td>{strength_cell(e)}</tr>" for e in E) or "<tr><td class='mut'>No evidence</td></tr>"
    h = [f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
         f"<title>Trade check {t} {D}</title><style>{CSS}</style></head><body><div class='w'>",
         f"<h1>Trade check: {'LONG' if side > 0 else 'SHORT'} {esc(t)} from {D:%d %b %Y}</h1>",
         f"<div class='mut'>{'DEMO DATA · ' if demo_data else ''}The engine rebuilt what it would have seen on that day, using only data available then. "
         "Yahoo EPS revisions are left out of the 'then' view because no history exists for them.</div>",
         "<div class='grid' style='margin-top:14px'>",
         f"<div class='card'><b>What happened since</b><div class='plan'><b>Entry</b><span>{fmt_price(entry)} (close on {prices_then[t].index[-1]:%d %b})</span>"
         f"<b>Now</b><span>{fmt_price(last)} · <span class='{'ok' if ret >= 0 else 'no'}'>{ret:+.1%}</span></span>"
         f"<b>Best point</b><span>{best:+.1%}</span><b>Worst point</b><span>{worst:+.1%}</span>"
         f"<b>Stop</b><span>{fmt_price(stop)} " + (f"<span class='no'>hit on {stop_hit:%d %b}</span>" if stop_hit else "not hit") + "</span></div>"
         f"{spark_svg(sp, side)}</div>",
         f"<div class='card'><b>Verdict</b><p>{'<br>'.join(esc(x) for x in lines_then)}</p><p><b>Today:</b> {esc(action)}</p></div></div>",
         f"<h2>Evidence on {D:%d %b %Y} (then)</h2><table class='ev'>{ev_rows(then['E'], side)}</table>",
         f"<h2>Evidence today (now)</h2><p class='mut'>Thesis {'LONG' if now['dir'] > 0 else 'SHORT' if now['dir'] < 0 else 'none'}, "
         f"conviction {now['conv']:.0f}, timing {now['tm']['state']}: {esc(now['tm']['timing'])}</p><table class='ev'>{ev_rows(now['E'], side)}</table>",
         "<p class='mut'>One trade can't prove or disprove the engine. It shows whether its reasoning matched yours and whether its risk rules "
         "would have helped. The scorecard, built over months, is the real test.</p></div></body></html>"]
    os.makedirs(out, exist_ok=True)
    path = hpath(out, f"check_{t}_{D}.html")
    for p_ in (path, os.path.join(out, "check_latest.html")):
        with open(p_, "w", encoding="utf-8") as fh:
            fh.write("".join(h))
    print("\n".join(["", *lines_then, f"Since then: {ret:+.1%} (best {best:+.1%}, worst {worst:+.1%}); stop {fmt_price(stop)} "
                     + (f"hit on {stop_hit}" if stop_hit else "not hit"), f"Today: {action}", f"Report: {os.path.abspath(path)}"]))

# ============================================================================ main
def main():
    ap = argparse.ArgumentParser(description="Cross-asset trade idea generator (macro-liquidity framework)")
    ap.add_argument("--demo", action="store_true", help="use synthetic data (no internet needed)")
    ap.add_argument("--out", default="trade_ideas_output", help="output folder")
    ap.add_argument("--seed", type=int, default=7, help=argparse.SUPPRESS)
    ap.add_argument("--no-fundamentals", action="store_true", help="skip per-stock fundamentals (faster)")
    ap.add_argument("--no-options", action="store_true", help="skip the options plan")
    ap.add_argument("--positions", default=None, help="CSV of your positions (default: positions.csv, or the POSITIONS secret)")
    ap.add_argument("--no-crypto", action="store_true", help="skip the crypto section")
    ap.add_argument("--universe", choices=["broad", "core"], default=os.environ.get("UNIVERSE", "broad"),
                    help="broad = scan every liquid NYSE/Nasdaq stock and ADR (slower); core = the built-in list only")
    ap.add_argument("--premarket", action="store_true", help="quick check of the last ideas against pre-market prices")
    ap.add_argument("--force", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--site", action="store_true", help="also write index.html (for GitHub Pages)")
    ap.add_argument("--check", help="check a past trade: ticker, e.g. HPE")
    ap.add_argument("--date", help="date you entered the trade, YYYY-MM-DD (with --check)")
    ap.add_argument("--side", default="long", help="long or short (with --check)")
    a = ap.parse_args()
    migrate_layout(a.out)
    if MODE == "regime":
        a.universe, a.no_fundamentals, a.no_options = "core", True, True
        UNIVERSE[:] = [u for u in UNIVERSE if u[3] != "stock"]       # stock selection off
    if a.premarket and MODE == "regime":
        print("Pre-market check skipped: stock selection is off (MODE=regime).")
        return
    if a.premarket:
        premarket_run(a.out, a.demo, a.force)
        return
    if a.check:
        if not a.date:
            sys.exit("--check needs --date YYYY-MM-DD")
        raise_open_file_limit()
        demo = None
        if a.demo:
            tick = [u[0] for u in UNIVERSE]
            demo = make_demo(tick + [a.check.upper()], a.seed)
        check_trade(a.check, a.date, a.side, a.out, demo)
        return
    os.makedirs(a.out, exist_ok=True)
    raise_open_file_limit()
    tickers = [u[0] for u in UNIVERSE]
    stocks = [u[0] for u in UNIVERSE if u[3] == "stock"]
    start = (dt.date.today() - dt.timedelta(days=2400)).isoformat()
    extra, scan_stats = [], None
    radar_I, radar_S, ipo_list, all_names = pd.DataFrame(), pd.DataFrame(), [], {}
    data_dir = os.path.dirname(dpath(a.out, "x"))
    if a.demo:
        print("Demo mode: synthetic data")
        scan_names = {t: t for t in DEMO_SCAN} if a.universe == "broad" else {}
        prices, macro, funds = make_demo(tickers + [t for t in monitor_tickers() + theme_tickers() + sector_tickers() if t not in tickers] + list(scan_names), a.seed)
        if scan_names:
            R0 = macro_regime(macro)
            cands, scan_stats = scan_funnel(prices, set(tickers), scan_names)
            short_ = scan_shortlist(cands, prices, macro, funds, R0, SCAN["shortlist"])
            extra = [(t, scan_names[t], "Stocks", "stock", "SPY") for t in short_]
            scan_stats["shortlist"] = len(short_)
            inds = ["Semiconductors & Related Devices", "Services-Prepackaged Software", "Pharmaceutical Preparations",
                    "Retail-Eating Places", "Construction Special Trade Contractors", "State Commercial Banks"]
            rt = scan_stats["liquid_list"] + [t for t in stocks if is_us_stock(t)]
            all_names = {**{u[0]: u[1] for u in UNIVERSE}, **scan_names}
            radar_I, radar_S = build_radar(prices, rt, {t: inds[sum(map(ord, t)) % len(inds)] for t in rt}, all_names)
            ipo_list = scan_stats["ipo_list"]
            if "SPY" in prices:                                   # a synthetic recent listing so the IPO watch is exercised
                base_ = prices["SPY"].iloc[-60:].copy()
                prices["ANT"] = base_ / float(base_["Close"].iloc[0]) * 83.0 * np.linspace(1.0, 1.25, len(base_))[:, None]
                all_names["ANT"] = "Anthropic (demo)"; ipo_list = ipo_list + ["ANT"]
    else:
        print("Downloading macro data from FRED ...");  macro = load_macro_live(start)
        print("Downloading prices from Yahoo Finance ...");  prices = load_prices_live(sorted(set(tickers + BENCHMARKS + PROXY_TICKERS + monitor_tickers() + theme_tickers() + sector_tickers())), a.out)
        us = [t for t in stocks if is_us_stock(t)]
        sec = {}
        if a.universe == "broad":
            print("Broad scan: listing every NYSE/Nasdaq stock and ADR from the SEC ...")
            names = load_us_listings(a.out)
            todo = [t for t in names if t not in prices]
            print(f"  {len(names)} listings; downloading prices for {len(todo)} (takes 10-20 minutes) ...")
            prices.update(load_prices_live(todo, a.out, batch=40, quiet=True))
            cands, scan_stats = scan_funnel(prices, set(tickers), names)
            print(f"  {scan_stats['liquid']} liquid (≥ ${SCAN['min_dollar_vol'] / 1e6:.0f}m a day, ≥ ${SCAN['min_price']:.0f}); "
                  f"{len(cands)} trending - reading their SEC filings ...")
            if not a.no_fundamentals:
                sec = load_sec(us + cands)
            R0 = macro_regime(fill_macro_gaps(dict(macro), prices)[0])
            short_ = scan_shortlist(cands, prices, macro, sec, R0, SCAN["shortlist"])
            try:                                          # always re-check yesterday's qualifying scan names (honest exits)
                pv_ = pd.read_csv(dpath(a.out, "latest_ideas.csv"))
                carry = [t for t in pv_[pv_.qualifies.astype(str).str.lower().eq("true") & pv_.get("scan", False).astype(str).str.lower().eq("true")].ticker
                         if t in names and t in prices and t not in short_ and len(prices[t]) >= 210]
                if carry:
                    print(f"  + {len(carry)} of yesterday's scan ideas re-checked")
                    if not a.no_fundamentals:
                        sec.update(load_sec([t for t in carry if t not in sec]))
                    short_ = short_ + carry
            except Exception:
                pass
            extra = [(t, names[t], "Stocks", "stock", "SPY") for t in short_]
            for i_, u_ in enumerate(UNIVERSE):            # proper company names for the core list too
                if u_[3] == "stock" and u_[1] == u_[0] and u_[0] in names:
                    UNIVERSE[i_] = (u_[0], names[u_[0]]) + tuple(u_[2:])
            scan_stats["shortlist"] = len(short_)
            print(f"  shortlist: {len(short_)} stocks get the full evidence check")
            print("Theme radar: industry breadth across all liquid stocks ...")
            rt = scan_stats["liquid_list"] + us
            all_names = {**names, **{u[0]: u[1] for u in UNIVERSE}}
            try:
                radar_I, radar_S = build_radar(prices, rt, load_sic(rt, data_dir), all_names)
                print(f"  {int(radar_I.heating.sum()) if not radar_I.empty else 0} industries heating up")
            except Exception as e_:
                print(f"  ! radar failed ({e_.__class__.__name__}: {e_})")
            ipo_list = scan_stats["ipo_list"]
            keep = set(tickers) | set(BENCHMARKS) | set(PROXY_TICKERS) | set(monitor_tickers()) | set(theme_tickers()) | set(sector_tickers()) | set(short_) | set(ipo_list)
            prices = {t: v for t, v in prices.items() if t in keep}
        if a.universe != "broad":
            try:
                radar_I, radar_S = build_radar(prices, us, load_sic(us, data_dir), {u[0]: u[1] for u in UNIVERSE})
            except Exception as e_:
                print(f"  ! radar failed ({e_.__class__.__name__})")
        deep = stocks + [x[0] for x in extra]
        deep_us = [t for t in deep if is_us_stock(t)]
        funds = {} if a.no_fundamentals else (print(f"Downloading stock fundamentals for {len(deep)} stocks (slow) ...") or load_fundamentals_live(deep))
        if not a.no_fundamentals:
            if not sec:
                print("Downloading SEC filings data ...")
                sec = load_sec(deep_us)
            for t, rec in sec.items():
                if t in deep:
                    funds.setdefault(t, {}).update(rec)
            print("Reading SEC Form 4 insider filings (first run is slower; later runs use a cache) ...")
            for t, rec in load_insiders(deep_us, a.out, max_filings=25 if len(deep_us) < 100 else 12).items():
                funds.setdefault(t, {})["insider"] = rec
        if FINNHUB_KEY:
            print("Downloading Finnhub analyst trends and earnings dates ...")
            recs, earnings = load_finnhub(deep_us, FINNHUB_KEY)
            for t, rec in recs.items():
                funds.setdefault(t, {}).update(rec)
        print("Downloading CFTC positioning ...")
        macro["_cot"] = load_cot()
    earnings = locals().get("earnings", {})
    proxy_notes = []
    if not a.demo:
        macro, proxy_notes = fill_macro_gaps(macro, prices)
        for n_ in proxy_notes: print('  · ' + n_)
    if not a.demo and len(prices) < 0.5 * len(tickers):
        sys.exit(f"\nOnly {len(prices)}/{len(tickers)} instruments downloaded - stopping rather than writing a misleading report.\n"
                 "Check your internet connection, then run again. If it keeps failing, see the troubleshooting notes in README.md.")
    if "DX-Y.NYB" in prices:
        macro["dxy"] = prices["DX-Y.NYB"]["Close"]
    R = macro_regime(macro)
    R["proxy_notes"] = proxy_notes
    # --- regime model: v1 (6 yes/no votes) or v2 (10 graded inputs), whichever the weekly backtest favours
    bt_path = dpath(a.out, "regime_backtest.json")
    try:
        B = json.load(open(bt_path))
    except Exception:
        B = {}
    stale = not B or (dt.date.today() - dt.date.fromisoformat(B.get("computed", "2000-01-01"))).days >= 7
    if stale:
        try:
            if a.demo:
                hp = {t: prices[t] for t in ("SPY", "QQQ", "BTC-USD") if t in prices}
                B = regime_backtest(macro, hp)
            else:
                print("Regime backtest (weekly since 2006, runs once a week) ...")
                mh = load_macro_live("2002-01-01", keys=["fed_funds", "ust2y", "ust10y", "real10y", "cpi", "fed_assets", "tga", "rrp",
                                                        "ecb_assets", "boj_assets", "hy_spread", "nfci", "sofr", "iorb", "ioer", "m2"])
                hp = load_history_max(["SPY", "QQQ", "BTC-USD", "DX-Y.NYB"], a.out)
                if "DX-Y.NYB" in hp: mh["dxy"] = hp["DX-Y.NYB"]["Close"]
                B = regime_backtest(mh, hp)
            if B:
                json.dump(B, open(bt_path, "w"), indent=1)
                print(f"  {B.get('why')}")
        except Exception as e_:
            print(f"  ! regime backtest failed ({e_.__class__.__name__}: {e_}); keeping the previous result")
    active = REGIME_MODEL if REGIME_MODEL in ("v1", "v2") else (B.get("winner") or "v1")
    R2 = v2_regime(macro, R)
    if active == "v2" and R2:
        R2["v1_score"], R2["v1_label"] = R["score"], R["label"]
        R = R2
    else:
        R["model"] = "v1"
        try:                                              # same 2-week confirmation for the v1 label
            P_ = regime_panel(macro)
            if not P_.empty:
                R["label_raw"], R["label"] = R["label"], str(P_["v1_label"].iloc[-1])
        except Exception:
            pass
        if R2:
            R["v2_score"], R["v2_label"], R["history"], R["trend_v2"] = R2["score"], R2["label"], R2.get("history"), R2.get("trend")
            R["d13"] = R2.get("d13")
            R["history_v1"] = R2.get("history_v1")
            hv = R2.get("history_v1") or []
            R["trend"] = (hv[-1] - hv[-5]) if len(hv) > 5 else None
    R["backtest"], R["active_model"] = B, R.get("model", "v1")
    sectors = build_sectors(prices)
    EARNINGS_DATES.clear(); EARNINGS_DATES.update(locals().get("earnings", {}) or {})
    load_ev_table(a.out)
    print(f"Rules: {RULES}" + (f" · outcome table trained to {EV_TABLE.get('trained_to')} ({EV_TABLE.get('n_trades')} trades)" if EV_TABLE else
                              (" · no outcome table yet (run the backtest), using the v1 gate" if RULES == "v2" else "")))
    df, sparks = build_ideas(prices, macro, funds, R, extra)
    if df.empty:
        sys.exit("No usable price data — check your internet connection or yfinance version.")
    # headlines only for the short list that matters: best ideas, next up, unexplained moves
    short = list(df[df.best_idea | df.next_up | (df.state == "UNEXPLAINED")].ticker)[:20]
    news = {}
    if not a.demo and short:
        print(f"Fetching headlines for {len(short)} instruments ...")
        fh_list = [t for t in short if is_us_stock(t) and "=" not in t and not t.startswith("^")]
        news = load_news(fh_list, FINNHUB_KEY) if FINNHUB_KEY else {}
        news.update({t: v for t, v in yahoo_news([t for t in short if not news.get(t)]).items() if v})
    ext = {}
    if not a.demo:
        ext_list = list(df[df.best_idea | df.next_up | (df.qualifies & df.state.isin(["FRESH", "CONFIRMED", "EARLY"]))].ticker)
        if ext_list:
            print(f"After-hours prices for {len(ext_list)} ideas ...")
            ext = load_extended(ext_list, prices, a.out)
    prev_path = dpath(a.out, "latest_ideas.csv")
    if not a.demo:                                       # names we no longer track but still need a price for
        need = set()
        if os.path.exists(prev_path):
            try:
                pv = pd.read_csv(prev_path); need |= set(pv[pv.qualifies.astype(str).str.lower().eq("true")].ticker)
            except Exception: pass
        lp = dpath(a.out, "idea_log.csv")
        if os.path.exists(lp):
            try:
                lg = pd.read_csv(lp, parse_dates=["logged"])
                need |= set(lg[lg.logged > pd.Timestamp.now() - pd.Timedelta(days=120)].ticker)
            except Exception: pass
        need = sorted(t for t in need if t not in prices)[:600]
        if need:
            print(f"Prices for {len(need)} past ideas no longer in today's list (exits and scorecard) ...")
            prices.update(load_prices_live(need, a.out, batch=40, quiet=True))
    df, exits, had_prev = changes_vs_previous(df, prev_path, prices)
    pos_df = load_positions(a.positions)
    pos_html = ""
    if not pos_df.empty:
        miss = [t for t in pos_df.ticker if t not in prices]
        if miss and not a.demo:
            prices.update(load_prices_live(miss, a.out, quiet=True))
        pos_html = positions_section(position_rows(pos_df, prices, df), pos_df.attrs.get("source", "file"))
        print(f"Positions: {len(pos_df)} checked" + (" (encrypted in the report)" if pos_df.attrs.get("source") == "secret" and pos_html else ""))
    ipos = build_ipos(prices, ipo_list, all_names, (load_sic(ipo_list, data_dir) if (ipo_list and not a.demo) else {}))
    if not ipos.empty:
        ipos.to_csv(os.path.join(data_dir, "recent_ipos.csv"), index=False)
    asof = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M")
    df.to_csv(hpath(a.out, f"ideas_{stamp}.csv"), index=False)
    df.to_csv(prev_path, index=False)
    report = hpath(a.out, f"trade_ideas_{stamp}.html")
    bets = independent_bets(df, prices)
    evs_p = upcoming_events(n=8)
    pick_p = df[df.best_idea | df.next_up | df.get("against_regime", False)]
    df["grade"] = ""
    for i_, r_ in pick_p.iterrows():                      # grade first (logged, so the scorecard can test the checklist)
        try: df.at[i_, "grade"] = build_pitch(r_, R, prices, df, None, earnings.get(r_.ticker), evs_p, None)["grade"]
        except Exception as e_: print(f"  ! pitch {r_.ticker}: {e_.__class__.__name__}: {e_}")
    log, scorecard = update_log_and_scorecard(df, prices, a.out)
    opts = {}
    if not a.no_options:
        pick = df[df.best_idea | df.next_up]
        need = {t: option_underlying(t) for t in pick.ticker}
        unders = sorted({u[0] for u in need.values() if u})
        if unders:
            print(f"Loading option chains for {len(unders)} underlyings ...")
            if a.demo:
                chains = demo_option_chains(unders, {need[t][0]: prices[t] for t in pick.ticker if need[t] and t in prices})
            else:
                chains = load_option_chains(unders, a.out)
            ff = last(macro.get("fed_funds")); r_free = (ff or 4.0) / 100
            evs = upcoming_events(n=8)
            opts = {r.ticker: option_plan(r, chains, r_free, earnings.get(r.ticker), evs) for _, r in pick.iterrows()}
            options_csv(opts, dpath(a.out, "options_plan.csv"))
    pitches = {}
    for _, r_ in df[df.best_idea | df.next_up | df.get("against_regime", False)].iterrows():
        try: pitches[r_.ticker] = build_pitch(r_, R, prices, df, opts.get(r_.ticker), earnings.get(r_.ticker), evs_p, scorecard)
        except Exception as e_: print(f"  ! pitch {r_.ticker}: {e_.__class__.__name__}: {e_}")
    monitor = build_monitor(macro, prices)
    monitor_csv(monitor, dpath(a.out, "markets.csv"))
    eps_rev = {}
    if a.demo:
        rng_ = np.random.default_rng(a.seed + 3)
        eps_rev = {t: float(rng_.normal(0.02, 0.06)) for t in theme_tickers()}
    elif not a.no_fundamentals:
        known = {t: f["eps_now"] / abs(f["eps_90d"]) - np.sign(f["eps_90d"]) for t, f in funds.items()
                 if f.get("eps_now") is not None and f.get("eps_90d")}
        todo_ = [t for t in theme_tickers() if t not in known]
        print(f"Downloading EPS revisions for {len(todo_)} theme stocks ...")
        eps_rev = known | load_eps_revisions(todo_)
    themes = build_themes(prices, eps_rev)
    themes_prev = dpath(a.out, "themes.csv")
    had_prev_th = os.path.exists(themes_prev)
    themes = theme_changes(themes, themes_prev)
    if not themes.empty:
        themes.drop(columns="spark").to_csv(themes_prev, index=False)
    crypto = {}
    if not a.no_crypto:
        print("Downloading crypto data (Hyperliquid perps) ...")
        cdata = demo_crypto(a.seed) if a.demo else load_crypto(a.out)
        crypto = build_crypto(cdata, dpath(a.out, "crypto_oi.csv"))
        if crypto:
            crypto["coins"].to_csv(dpath(a.out, "crypto_coins.csv"))
            crypto["sectors"].drop(columns="spark", errors="ignore").to_csv(dpath(a.out, "crypto_sectors.csv"), index=False)
    extras = {"events": upcoming_events(), "bets": bets, "scorecard": scorecard, "news": news, "earnings": earnings,
              "monitor": monitor, "options": opts, "scan": scan_stats, "ext": ext,
              "themes": themes, "themes_prev": had_prev_th, "crypto": crypto, "sectors": sectors,
              "ipos_html": ipos_html(ipos), "positions_html": pos_html, "pitches": pitches,
              "radar_html": radar_html(radar_I, radar_S, set(df[df.best_idea | df.next_up].ticker) if not df.empty else set())}
    if not radar_I.empty:
        radar_I.to_csv(os.path.join(data_dir, "radar_industries.csv"), index=False)
    try:
        extras["bt_summary"] = json.load(open(os.path.join(a.out, "backtest", "summary.json")))
    except Exception:
        extras["bt_summary"] = None
    page = tabify((render_regime(R, asof, a.demo, extras) if MODE == "regime" else render(df, R, exits, asof, a.demo, sparks, had_prev, extras)),
                  f"Generated {dt.datetime.now(NY_TZ).astimezone(ZoneInfo('Asia/Hong_Kong')):%a %d %b %H:%M} Hong Kong time"
                  + (" · ⚠ some data sources failed, see the Markets tab" if R.get("proxy_notes") else ""))
    for path in (report, os.path.join(a.out, "index.html" if a.site else "latest_report.html")):
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(page)
    wl, al = write_tradingview(df, a.out)
    with open(dpath(a.out, "regime.json"), "w") as fh:
        json.dump({k: v for k, v in R.items() if k != "conditions"} | {"conditions": [c[:4] for c in R["conditions"]]}, fh, indent=1, default=str)
    q = df[df.qualifies]
    print(f"\nRegime: {R['label']} ({R['score']:+.2f}) · {len(q)} qualifying ideas · "
          f"{int(df.best_idea.sum())} best · {int(df.next_up.sum())} next up")
    for label, sub in (("BEST", df[df.best_idea]), ("NEXT", df[df.next_up])):
        for _, r in sub.sort_values("conviction", ascending=False).iterrows():
            print(f"  {label}  {r.state:9s} {r.direction:5s} {r['name']:<28s} conviction {r.conviction:3.0f} "
                  f"({r.n_for} for/{r.n_against} against)  entry {fmt_price(r.entry)}  stop {fmt_price(r.stop)}")
    if not exits.empty:
        print(f"Get out: {', '.join(exits.ticker)}")
    if len(bets) < int(df.best_idea.sum()):
        print(f"Best ideas form {len(bets)} separate bets: " + " | ".join("+".join(g) for g in bets))
    if not themes.empty:
        em_ = themes[themes.stage == "EMERGING"]
        print("Themes just entering gate 2: " + (", ".join(f"{r.theme} (leader {r.leader})" for _, r in em_.iterrows()) or "none"))
    if crypto:
        cr_ = crypto["regime"]; lead_ = list(crypto["leaders"].index[:3]) if not crypto["leaders"].empty else []
        print(f"Crypto: {cr_['label']} (BTC {pct(cr_['vs120'])} vs MA120) · leaders: {', '.join(lead_) or 'none'}")
    nxt_ev = [f"{n} in {k}d" for _, n, k in extras["events"][:2]]
    if nxt_ev:
        print("Next events: " + ", ".join(nxt_ev))
    print(f"\nReport: {os.path.abspath(report)}")
    print(f"TradingView: {os.path.abspath(wl)} (import list) · {os.path.abspath(al)} (alert levels)")

if __name__ == "__main__":
    main()
