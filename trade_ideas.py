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

def load_macro_live(start: str) -> dict[str, pd.Series]:
    out, fails = {}, 0
    for k, sid in FRED.items():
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
    cache = os.path.join(out_dir, "us_listings.json")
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
    st = {"listed": len(names), "with_prices": 0, "liquid": 0, "trending": 0}
    keep = []
    for t, d in prices.items():
        if t in core or t not in names:
            continue
        st["with_prices"] += 1
        if len(d) < 210 or float(d["Close"].iloc[-1]) < SCAN["min_price"]:
            continue
        dv = dollar_volume(d)
        if not dv >= SCAN["min_dollar_vol"]:
            continue
        st["liquid"] += 1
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
            facts = _get_json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{c:010d}.json", {"User-Agent": SEC_UA})["facts"].get("us-gaap", {})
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
    cache_path = os.path.join(out_dir, "form4_cache.json")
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
    return [ev(f"Insider open-market buying, 90 days (SEC Form 4): {who}, latest {ins['last']}", val, 1)]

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
    d = pd.date_range(end=pd.Timestamp.today(), periods=900, freq="D")
    lin = lambda a, b: pd.Series(np.linspace(a, b, len(d)), index=d)
    m = pd.date_range(end=pd.Timestamp.today(), periods=30, freq="MS")
    mlin = lambda a, b: pd.Series(np.linspace(a, b, len(m)), index=m)
    macro = {"fed_funds": lin(5.3, 3.6), "ust2y": lin(4.8, 3.5), "ust10y": lin(4.3, 4.4),
             "real10y": lin(2.1, 1.8), "cpi": pd.Series(np.linspace(300, 324, len(m)), index=m),
             "fed_assets": lin(7.6e6, 6.7e6), "tga": lin(750, 800), "rrp": lin(600, 20),
             "hy_spread": lin(4.0, 3.1), "r3m_USD": mlin(5.4, 3.8), "r3m_EUR": mlin(3.9, 2.0),
             "r3m_GBP": mlin(5.3, 3.9), "r3m_JPY": mlin(0.0, 0.7), "r3m_AUD": mlin(4.3, 3.7),
             "r3m_CAD": mlin(5.0, 2.7), "r3m_CHF": mlin(1.7, 0.0), "r3m_NZD": mlin(5.6, 3.0),
             "ecb_assets": lin(6.9e6, 6.3e6), "boj_assets": mlin(7.5e6, 7.3e6),
             "ust3m": lin(5.4, 3.7), "ust5y": lin(4.2, 3.8), "ust30y": lin(4.4, 4.7), "be10y": lin(2.3, 2.3), "ig_spread": lin(1.3, 0.85)}
    fund = {t: {"revenue_growth": rng.normal(0.08, 0.12), "fwd_eps": 5 + rng.normal(0.5, 1),
                "ttm_eps": 5.0, "eps_now": 6 + rng.normal(0, 0.3), "eps_90d": 6.0,
                "margin_now": 0.2 + rng.normal(0, 0.03), "margin_prev": 0.2}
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

def ev(label: str, value: str, vote: int, w: float = 1.0) -> dict:
    return {"label": label, "value": value, "vote": int(vote), "w": float(w)}

def regime_evidence(R: dict, flip: int = 1) -> list[dict]:
    lines = [(lab, val, vote) for _, lab, val, vote, _ in R["conditions"] if vote != 0]
    w = REGIME_WEIGHT / len(lines) if lines else 1.0
    return [ev(lab, val, vote * flip, w) for lab, val, vote in lines]

def fundamental_evidence(f: dict) -> list[dict]:
    out = []
    if f.get("eps_now") and f.get("eps_90d"):
        rev = f["eps_now"] / f["eps_90d"] - 1
        out.append(ev("Next-year EPS estimate, change over 90 days", f"{rev:+.1%}", sgn(rev, 0.01)))
    if f.get("rec_now") is not None and f.get("rec_3m") is not None:      # Finnhub
        dr = f["rec_now"] - f["rec_3m"]
        out.append(ev(f"Analyst ratings trend, 3 months ({f.get('rec_n', '?')} analysts, Finnhub)", f"{dr:+.2f}", sgn(dr, 0.1)))
    if f.get("sec_rev_growth") is not None:                                 # SEC filings beat Yahoo when available
        g = f["sec_rev_growth"]
        out.append(ev(f"Revenue growth, trailing 12m y/y (SEC filings to {f.get('sec_period', '')})", f"{g:+.0%}", 1 if g > 0.10 else (-1 if g < 0 else 0)))
    elif f.get("revenue_growth") is not None:
        g = f["revenue_growth"]
        out.append(ev("Revenue growth (latest quarter, y/y)", f"{g:+.0%}", 1 if g > 0.10 else (-1 if g < 0 else 0)))
    if f.get("sec_margin_now") is not None and f.get("sec_margin_prev") is not None:
        dm = f["sec_margin_now"] - f["sec_margin_prev"]
        out.append(ev("Operating margin, trailing 12m vs prior 12m (SEC filings)", f"{dm * 100:+.1f}pp", sgn(dm, 0.005)))
    elif f.get("margin_now") is not None and f.get("margin_prev") is not None:
        dm = f["margin_now"] - f["margin_prev"]
        out.append(ev("Operating margin, last 4Q vs prior 4Q", f"{dm * 100:+.1f}pp", sgn(dm, 0.005)))
    if f.get("fwd_eps") and f.get("ttm_eps") and f["ttm_eps"] > 0:
        fg = f["fwd_eps"] / f["ttm_eps"] - 1
        out.append(ev("Forward EPS vs trailing EPS", f"{fg:+.0%}", 1 if fg > 0.10 else (-1 if fg < 0 else 0)))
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
        E = ([reg_line] if reg_line["vote"] else []) + fundamental_evidence(fund or {}) + insider_evidence((fund or {}).get("insider"))
        rs = relative_strength(ticker, prices)
        if rs is not None:
            bname = "Hang Seng" if ticker.endswith(".HK") else "S&P 500"
            E.append(ev(f"Relative strength vs the {bname}, 3 months", f"{rs:+.1%}", 1 if rs > 0.05 else (-1 if rs < -0.05 else 0)))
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

def score_thesis(E: list[dict], driver: str):
    """Direction and conviction from evidence only (weighted: the liquidity inputs share one weight of 3).
    Full conviction needs 4 agreeing independent facts (5 for single stocks). Returns (dir, conviction, n_for, n_against, w_for)."""
    if not E:
        return 0, 0.0, 0, 0, 0.0
    W = sum(e.get("w", 1.0) for e in E)
    mv = sum(e["vote"] * e.get("w", 1.0) for e in E) / W
    d = sgn(mv, 0.2)
    if d == 0:
        return 0, 0.0, 0, 0, 0.0
    n_for = sum(e["vote"] == d for e in E)
    n_against = sum(e["vote"] == -d for e in E)
    w_for = sum(e.get("w", 1.0) for e in E if e["vote"] == d)
    w_against = sum(e.get("w", 1.0) for e in E if e["vote"] == -d)
    floor = 5 if driver == "stock" else 4                 # stocks have more possible facts: full conviction needs 5
    conv = 100 * max(0.0, w_for - 0.5 * w_against) / max(W, floor)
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
    out.update(entry=entry, stop=stop, risk_pct=risk,
               size=(RISK_PER_IDEA / risk) if risk else None,
               room_to_extreme=room, r_multiple=(room / risk) if (risk and room and room > 0) else None)
    return out

# ============================================================================ idea assembly
STATE_ORDER = {"FRESH": 0, "CONFIRMED": 1, "MATURE": 2, "STRETCHED": 3, "EARLY": 4, "CONTRADICTED": 5}

def build_ideas(prices, macro, funds, R, extra: list | None = None):
    rows, sparks = [], {}
    core = {u[0] for u in UNIVERSE}
    for t, name, cls, driver, bmk in UNIVERSE + (extra or []):
        d_ = prices.get(t)
        if d_ is None or len(d_) < 210:
            continue
        pf = price_frame(d_)
        E = macro_evidence(driver, R, macro, prices, funds.get(t), t)
        d, conv, n_for, n_against, w_for = score_thesis(E, driver)
        base = {"ticker": t, "name": name, "asset_class": cls, "price": float(pf["c"].iloc[-1]), "atr": pf["atr"], "scan": t not in core,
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
        sup = [f"{e['label']} {e['value']}" for e in E if e["vote"] == d]
        con = [f"{e['label']} {e['value']}" for e in E if e["vote"] == -d]
        rows.append({**base, "direction": "LONG" if d > 0 else "SHORT", "conviction": conv,
                     "n_for": n_for, "n_against": n_against, "w_for": w_for, "state": tm["state"], "timing": tm["timing"],
                     "entry": tm["entry"], "stop": tm["stop"], "risk_pct": tm["risk_pct"], "size": tm["size"],
                     "room_to_extreme": tm["room_to_extreme"], "r_multiple": tm["r_multiple"],
                     "trigger_date": str(tm.get("trigger_date", ""))[:10], "days_since": tm.get("days_since"),
                     "move_since": tm.get("move_since"), "trigger_level": tm.get("trigger_level"),
                     "supporting": " | ".join(sup), "against": " | ".join(con), "evidence": json.dumps(E)})
        sparks[t] = {"c": pf["c"].iloc[-252:], "ma50": pf["ma50"].iloc[-252:], "stop": tm["stop"],
                     "trigger": tm.get("trigger_date"), "level": tm.get("trigger_level")}
    df = pd.DataFrame(rows)
    if df.empty:
        return df, sparks
    qualifies = (df.conviction >= 40) & (df.w_for >= 2) & (df.n_for > df.n_against)   # 2+ independent facts
    df["qualifies"] = qualifies
    active = df[qualifies & df.state.isin(["FRESH", "CONFIRMED"])].copy()
    active["o"] = active.state.map(STATE_ORDER)
    active["rr"] = active.r_multiple.fillna(0)
    active = active.sort_values(["conviction", "o", "rr"], ascending=[False, True, False])   # tie-break: more room per unit of risk
    best, per = [], {}
    for _, r in active.iterrows():
        if per.get(r.asset_class, 0) < CLASS_CAP.get(r.asset_class, 2):
            best.append(r.ticker); per[r.asset_class] = per.get(r.asset_class, 0) + 1
        if len(best) >= TOP_N[R["label"]]:
            break
    df["best_idea"] = df.ticker.isin(best)
    nxt = df[qualifies & (df.state == "EARLY")].sort_values("conviction", ascending=False).head(4).ticker
    df["next_up"] = df.ticker.isin(nxt)
    return df, sparks

def changes_vs_previous(df: pd.DataFrame, prev_path: str):
    """Tag each idea NEW / TRIGGERED / UPGRADED / DOWNGRADED and list exits."""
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
        if not bool(p.get("qualifies", False)) or p.state not in ("FRESH", "CONFIRMED", "MATURE", "STRETCHED") or t not in cur.index:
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
    path = os.path.join(out, "idea_log.csv")
    log = pd.read_csv(path, parse_dates=["logged"]) if os.path.exists(path) else pd.DataFrame(
        columns=["logged", "ticker", "name", "asset_class", "direction", "state", "conviction", "price", "stop"])
    today = pd.Timestamp(dt.date.today())
    new = []
    for _, r in df[df.qualifies].iterrows():
        recent = log[(log.ticker == r.ticker) & (log.direction == r.direction)]
        if len(recent) and (today - pd.to_datetime(recent.logged).max()).days < 30:
            continue
        new.append({"logged": today, "ticker": r.ticker, "name": r["name"], "asset_class": r.asset_class,
                    "direction": r.direction, "state": r.state, "conviction": r.conviction,
                    "price": r.price, "stop": r.stop})
    if new:
        log = pd.concat([log, pd.DataFrame(new)], ignore_index=True)
    log.to_csv(path, index=False)
    # score
    rows = []
    for _, L in log.iterrows():
        p = prices.get(L.ticker)
        if p is None:
            continue
        after = p[p.index.normalize() > pd.Timestamp(L.logged)]
        d = 1 if L.direction == "LONG" else -1
        rec = {"state": L.state, "conviction": float(L.conviction), "asset_class": L.asset_class}
        for h in (5, 21, 63):
            if len(after) >= h:
                path_ = after.iloc[:h]
                hit_stop = bool((path_["Low"] <= L.stop).any()) if d > 0 else bool((path_["High"] >= L.stop).any())
                rec[f"r{h}"] = d * (float(path_["Close"].iloc[-1]) / float(L.price) - 1)
                rec[f"s{h}"] = hit_stop
        rows.append(rec)
    S = pd.DataFrame(rows)
    if S.empty or not any(c.startswith("r") for c in S.columns):
        return log, pd.DataFrame()
    S["band"] = pd.cut(S.conviction, [0, 59.9, 79.9, 100], labels=["40–59", "60–79", "80–100"])
    out_rows = []
    for label, grp in [("All ideas", S)] + [(f"State: {k}", g) for k, g in S.groupby("state")] + \
                      [(f"Conviction {k}", g) for k, g in S.groupby("band", observed=True)]:
        row = {"group": label}
        for h in (5, 21, 63):
            if f"r{h}" in grp and grp[f"r{h}"].notna().any():
                g = grp[grp[f"r{h}"].notna()]
                row[f"n{h}"] = len(g); row[f"hit{h}"] = float((g[f"r{h}"] > 0).mean())
                row[f"avg{h}"] = float(g[f"r{h}"].mean()); row[f"stop{h}"] = float(g[f"s{h}"].mean())
        if len(row) > 1:                      # skip groups with nothing scored yet
            out_rows.append(row)
    return log, pd.DataFrame(out_rows)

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
    move = max(room if (room and room > 0) else 0, 2 * (risk or 0.05))           # target: 52w extreme, at least 2× the stop distance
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
                   "(52-week extreme, or 2× the stop distance) pays for part of the bought one.")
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
    return {**out, "kind": kind, "expiry": exp, "dte": (exp_d - dt.date.today()).days, "legs": legs,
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
    path = os.path.join(out, "latest_ideas.csv")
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
         f"<a href='latest_report.html'>full report</a></p>",
         f"<div class='card'>{monitor_strip(mon, ['Nasdaq 100 futures', 'S&P 500 futures', 'Dow futures', 'US 10-year', 'Dollar index', 'Gold', 'WTI crude', 'Bitcoin'])}</div>",
         "<h2>Best ideas and next up</h2>", tbl(sorted(key, key=lambda z: order[z[2]])),
         "<h2>Other qualifying ideas with something to flag</h2>", tbl(other[:20]),
         monitor_section(mon, 0).replace("0 · Markets", "Markets"), "</body></html>"]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "premarket.html"), "w") as f:
        f.write("".join(h))
    print(f"Pre-market check: {os.path.join(out, 'premarket.html')} ({len(rows)} ideas with pre-market trades)")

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

def themes_section(T: pd.DataFrame, num: int, had_prev: bool) -> str:
    h = [f"<h2 id='themes'>{num} · Themes: which sector trends are starting</h2>"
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
        "<p class='mut'>Edit the THEMES list in trade_ideas.py to add or change baskets. Saved each run as themes.csv.</p></details>")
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

def monitor_section(rows: list[dict], num: int) -> str:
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
        h.append(f"<details class='mg' open><summary>{esc(g)}</summary><div class='mcs'>{''.join(cards)}</div></details>")
    return "".join(h)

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

def idea_card(r, sparks, event_note: str = "", news: list | None = None, earn: dt.date | None = None, open_ev: bool = True, opt: dict | None = None, ext: dict | None = None) -> str:
    d = 1 if r.direction == "LONG" else -1
    cl = "L" if d > 0 else "S"
    E = json.loads(r.evidence)
    rows = "".join(f"<tr><td class='{'ok' if e['vote'] == d else 'no'}'>{'✓' if e['vote'] == d else '✗'}</td>"
                   f"<td>{esc(e['label'])}</td><td class='n'>{esc(e['value'])}</td></tr>" for e in E)
    chg = f"<span class='badge {r.change}'>{r.change}</span>" if r.get("change") else ""
    plan = [("Entry", f"{fmt_price(r.entry)}" + (" (on trigger)" if r.state == "EARLY" else " (wait for pullback)" if r.state == "STRETCHED" else " (at market)")),
            ("Stop", f"{fmt_price(r.stop)} ({r.risk_pct:.1%} away)" if r.risk_pct else "–"),
            ("Size", f"≈ {r['size']:.0%} of capital to risk 1%" if r.get("size") else "–"),
            ("Room", f"{r.room_to_extreme:+.1%} to the 52-week {'high' if d > 0 else 'low'} ({r.r_multiple:.1f}× risk)"
                     if r.get("r_multiple") else "at or beyond the 52-week extreme"),
            ("Wrong if", f"daily close {'below' if d > 0 else 'above'} {fmt_price(r.stop)}, or the ✓ evidence flips")]
    return (f"<div class='card' id='{anchor(r.ticker)}'><div><span class='badge {r.state}'>{r.state}</span>{chg}"
            f"<span class='{cl}'>{r.direction}</span> <b>{esc(r['name'])}</b> <span class='mut'>{esc(r.ticker) if r.ticker != r['name'] else ''} · {esc(r.asset_class)}</span>"
            + (" <span class='scan'>scan</span>" if r.get("scan") is True else "") + "</div>"
            f"<div style='margin-top:6px'><span class='conv'>{r.conviction:.0f}</span><span class='mut'> conviction · "
            f"{r.n_for} for / {r.n_against} against</span></div>"
            f"<div style='margin:6px 0'>{esc(r.timing)}</div>"
            + (f"<div class='mut' style='color:#f5c451'>⚠ Event risk: {esc(event_note)}</div>" if event_note else "")
            + (f"<div class='mut' style='color:#f5c451'>⚠ Earnings {earn:%a %d %b} ({(earn - dt.date.today()).days} days)</div>"
               if earn and 0 <= (earn - dt.date.today()).days <= 21 else "") +
            f"{spark_svg(sparks[r.ticker], d) if r.ticker in sparks else ''}"
            f"<details class='evd'{' open' if open_ev else ''}><summary>Evidence: {r.n_for} for / {r.n_against} against</summary><table class='ev'>{rows}</table></details>"
            f"<div class='plan'>{''.join(f'<b>{k}</b><span>{esc(v)}</span>' for k, v in plan)}</div>"
            + ext_html(ext, r, bool(earn) and abs((earn - dt.date.today()).days) <= 1) + options_html(opt, r, open_ev) + headlines_html(news) + "</div>")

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

def render(df, R, exits, asof, demo, sparks, had_prev, extras: dict | None = None) -> str:
    extras = extras or {}
    evs = extras.get("events", [])
    near = [f"{n} in {k} day{'s' if k != 1 else ''}" for d_, n, k in evs if k <= EVENT_WINDOW]
    event_note = "; ".join(near)
    NEWS, EARN, OPTS = extras.get("news", {}), extras.get("earnings", {}), extras.get("options", {})
    EXT = extras.get("ext", {})
    best = df[df.best_idea].sort_values("conviction", ascending=False)
    nxt = df[df.next_up].sort_values("conviction", ascending=False)
    sc = extras.get("scorecard")
    al = alert_rows(df)
    dcls = lambda r: "L" if r.direction == "LONG" else "S"
    nm_html = lambda r: f"{esc(r['name'])}" + (f" <span class='mut'>{esc(r.ticker)}</span>" if r.ticker != r["name"] else "")
    h = [f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
         f"<title>Trade Ideas {asof}</title><style>{CSS}</style></head><body><div class='w'>"]
    h.append(f"<h1>Trade Ideas</h1><div class='mut'>As of {asof}{' · DEMO DATA (synthetic, not real markets)' if demo else ''}"
             " · Ideas for research, not trade signals. Not investment advice.</div>")
    h.append("<nav class='nav'><a href='#glance'>Glance</a><a href='premarket.html'>Pre-market</a><a href='#markets'>Markets</a><a href='#regime'>Regime</a><a href='#changes'>Changes</a><a href='#themes'>Themes</a><a href='#crypto'>Crypto</a>"
             "<a href='#best'>Best ideas</a><a href='#next'>Next up</a><a href='#all'>All ideas</a><a href='#moves'>Unexplained</a>"
             "<a href='#score'>Scorecard</a><a href='#alerts'>Alerts</a></nav>")
    # ---------- at a glance
    easy = sum(1 for c in R["conditions"] if c[3] == 1); tight = sum(1 for c in R["conditions"] if c[3] == -1)
    g = [f"<div class='card glance' id='glance'><div class='row'><span class='big {R['label']}' style='font-size:26px'>{R['label']}</span>"
         f"<span>Liquidity score {R['score']:+.2f} · {easy} easy / {tight} tight · {TOP_N[R['label']]} best-idea slots</span></div>"
         + monitor_strip(extras.get("monitor", []))]
    g.append("<h3>Best ideas</h3>" + ("<ul>" + "".join(
        f"<li><a href='#{anchor(r.ticker)}'><span class='{dcls(r)}'>{r.direction}</span> {esc(r['name'])}</a> "
        f"<span class='badge {r.state}'>{r.state}</span> conviction {r.conviction:.0f} · entry {fmt_price(r.entry)} · stop {fmt_price(r.stop)}"
        + (f" · <span class='mut'>options: {esc(OPTS[r.ticker]['kind'])}</span>" if OPTS.get(r.ticker) and OPTS[r.ticker].get("kind") else "")
        + (f" <span class='badge {r.change}'>{r.change}</span>" if r.get("change") else "") + "</li>"
        for _, r in best.iterrows()) + "</ul>" if not best.empty else "<p class='mut'>None today: no strong thesis with price confirming. Staying small is a valid answer.</p>"))
    if not nxt.empty:
        g.append("<h3>Next up (waiting for trigger)</h3><ul>" + "".join(
            f"<li><a href='#{anchor(r.ticker)}'><span class='{dcls(r)}'>{r.direction}</span> {esc(r['name'])}</a> · conviction {r.conviction:.0f} · "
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
    # ---------- 1 markets
    h.append(monitor_section(extras.get("monitor", []), 1))
    # ---------- 2 regime
    h.append("<h2 id='regime'>2 · Liquidity regime</h2><div class='card'>"
             + ("<p class='mut'>⚠ FRED unreachable — using market proxies: " + esc("; ".join(R.get('proxy_notes', []))) + "</p>" if R.get('proxy_notes') else "")
             + "<table><tr><th>Input</th><th>Reading</th><th>Vote</th><th class='hide-m'>Why it matters</th></tr>")
    for _, lab, val, vote, expl in R["conditions"]:
        v = {1: "<span class='L'>easy</span>", -1: "<span class='S'>tight</span>", 0: "n/a"}[vote]
        h.append(f"<tr><td>{esc(lab)}</td><td class='n'>{esc(val)}</td><td>{v}</td><td class='mut hide-m'>{esc(expl)}</td></tr>")
    h.append("</table>")
    if R.get("priced") is not None:
        pr = R["priced"]
        h.append(f"<p class='mut'>Already priced in: the 2-year yield is {pr:+.2f}pp versus Fed funds, so the market expects "
                 f"{'cuts' if pr < 0 else 'hikes'} of about {abs(pr):.2f}pp over the next two years. A thesis that only repeats this has little edge.</p>")
    if evs:
        h.append("<p><b>Upcoming events:</b> " + " · ".join(
            f"<span style='color:{'#f5c451' if k <= EVENT_WINDOW else 'inherit'}'>{esc(n)} {d_:%a %d %b} ({k}d)</span>" for d_, n, k in evs) + "</p>")
    h.append("</div>")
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
    h.append(themes_section(extras.get("themes"), 4, extras.get("themes_prev", False)))
    # ---------- crypto
    if extras.get("crypto") is not None:
        h.append(crypto_section(extras.get("crypto"), 5, evs))
    # ---------- 3 best ideas
    h.append("<h2 id='best'>6 · Best ideas: thesis strong and price confirming</h2><p class='mut'>FRESH or CONFIRMED only (move under 3 months old), "
             "ranked by conviction, then by room relative to risk. At most 2 per asset class.</p>")
    bets = extras.get("bets", [])
    if len(bets) and sum(len(g_) for g_ in bets) > len(bets):
        nm = df.set_index("ticker")["name"]
        together = [" + ".join(nm.get(t, t) for t in g_) for g_ in bets if len(g_) > 1]
        h.append(f"<div class='card' style='margin-bottom:12px'><b>{int(df.best_idea.sum())} best ideas = {len(bets)} separate bets.</b> "
                 f"<span class='mut'>These moved together over the last 6 months (correlation ≥ 0.6), so size each group as one position: {esc('; '.join(together))}.</span></div>")
    h.append("<div class='grid'>" + ("".join(idea_card(r, sparks, event_note, NEWS.get(r.ticker), EARN.get(r.ticker), True, OPTS.get(r.ticker), EXT.get(r.ticker)) for _, r in best.iterrows())
             if not best.empty else "<div class='card'>No idea has a strong thesis with price confirming. That is a valid answer: stay small and wait for the next-up list to trigger.</div>") + "</div>")
    # ---------- 4 next up
    h.append("<h2 id='next'>7 · Next up: strong thesis, waiting for price</h2><p class='mut'>The view is formed; now wait for the market to agree. Act only if the trigger hits.</p>")
    h.append("<div class='grid'>" + ("".join(idea_card(r, sparks, event_note, NEWS.get(r.ticker), EARN.get(r.ticker), False, OPTS.get(r.ticker), EXT.get(r.ticker)) for _, r in nxt.iterrows())
             if not nxt.empty else "<div class='card mut'>None right now.</div>") + "</div>")
    # ---------- 5 all ideas (collapsed per asset class)
    h.append("<h2 id='all'>8 · All ideas with a thesis</h2><p class='mut'>Tap an asset class to open it. Ideas that don't qualify yet "
             "(conviction under 40, fewer than 2 independent supporting facts, or more against than for) are in a second fold.</p>")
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
        more = lambda x, k: (f"<p class='mut'>…and {len(x) - k} more in ideas_*.csv.</p>" if len(x) > k else "")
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
    if sc is None or sc.empty:
        h.append("<p class='mut'>Not enough history yet. Ideas need at least 5 trading days to be scored; it fills up automatically with daily runs.</p>")
    else:
        cell = lambda r_, h_: (f"{int(r_[f'n{h_}'])} · {r_[f'hit{h_}']:.0%} hit · {r_[f'avg{h_}']:+.1%} avg · {r_[f'stop{h_}']:.0%} stopped"
                               if pd.notna(r_.get(f"n{h_}")) else "–")
        rows_ = "".join(f"<tr><td><b>{esc(r_['group'])}</b></td><td class='mut'>1 week: {cell(r_, 5)}</td><td class='mut'>1 month: {cell(r_, 21)}</td>"
                        f"<td class='mut'>3 months: {cell(r_, 63)}</td></tr>" for _, r_ in sc.iterrows())
        h.append(f"<details class='fold' open><summary>Results by group</summary><table class='stack'><tr class='hd'><th>Group</th><th>After 1 week</th>"
                 f"<th>After 1 month</th><th>After 3 months</th></tr>{rows_}</table>"
                 "<p class='mut'>Each idea is logged when it first qualifies (idea_log.csv) and scored from the logged price. Hit = moved the right way. "
                 "For EARLY ideas the log price is before the trigger, so treat them as a rough guide. Under about 30 ideas per row is mostly noise.</p></details>")
    # ---------- 8 alerts
    h.append("<h2 id='alerts'>11 · Alerts to set</h2>")
    if al.empty:
        h.append("<p class='mut'>No actionable ideas, so no alerts.</p>")
    else:
        rows_ = "".join(f"<tr><td><b>{esc(a.alert)}</b> {esc(a.idea)} <span class='mut'>{esc(a.symbol)}</span></td>"
                        f"<td class='n'>{esc(a.condition)} {fmt_price(a.level)}</td><td class='mut'>{esc(a.meaning)}</td></tr>" for a in al.itertuples())
        h.append(f"<details class='fold'><summary>{len(al)} alert levels (TradingView or your broker)</summary>"
                 f"<table class='stack'><tr class='hd'><th>Alert</th><th>Level</th><th>Meaning</th></tr>{rows_}</table>"
                 "<p class='mut'>Also saved as tradingview_alerts.csv. tradingview_watchlist.txt imports the symbols into TradingView (Watchlist menu → Import list); "
                 "alerts must be set by hand.</p></details>")
    # ---------- method
    h.append("<details class='fold'><summary>Method</summary><ol class='mut'>"
             "<li><b>Thesis</b>: every instrument collects evidence: six liquidity inputs (including ECB and Bank of Japan balance sheets), policy and inflation direction, rate gaps, real yields, what's already priced in, speculator positioning (CFTC) and, for US stocks, analyst EPS revisions, analyst rating trends (Finnhub), revenue and margins from SEC filings, and insider open-market buying from SEC Form 4 filings. Each one votes long or short.</li>"
             "<li><b>Conviction</b> = (supporting − ½ × opposing) ÷ max(total weight, 4). The six liquidity inputs share a combined weight of 3; every other fact weighs 1. No price data is used.</li>"
             "<li><b>Regime</b>: ON when the liquidity score is +0.4 or higher (e.g. 5 of 6 inputs easy), OFF at −0.4 or lower, otherwise NEUTRAL.</li>"
             "<li><b>Timing</b> comes from price versus the 50- and 200-day averages, when price last crossed the 50-day in the thesis direction, the move since, and the distance from the 50-day in ATRs.</li>"
             "<li><b>Plan</b>: the stop sits beyond the 50-day average plus 1 ATR (at least 1.5 ATR from entry). Size risks 1% of capital. Room is the distance to the 52-week extreme.</li>"
             "<li><b>Concentration</b>: only FRESH or CONFIRMED ideas with conviction ≥ 40 and at least 2 independent supporting facts can be best ideas; slots are 6, 4 or 3 by regime, max 2 per asset class; ties go to more room per unit of risk.</li></ol></details>")
    h.append("</div></body></html>")
    return "".join(h)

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
    wl = os.path.join(out, "tradingview_watchlist.txt")
    with open(wl, "w") as fh:
        fh.write(",".join(parts) + "\n")
    al = os.path.join(out, "tradingview_alerts.csv")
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
                                   f"<td>{esc(e['label'])}</td><td class='n'>{esc(e['value'])}</td></tr>" for e in E) or "<tr><td class='mut'>No evidence</td></tr>"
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
    path = os.path.join(out, f"check_{t}_{D}.html")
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
    start = (dt.date.today() - dt.timedelta(days=900)).isoformat()
    extra, scan_stats = [], None
    if a.demo:
        print("Demo mode: synthetic data")
        scan_names = {t: t for t in DEMO_SCAN} if a.universe == "broad" else {}
        prices, macro, funds = make_demo(tickers + [t for t in monitor_tickers() + theme_tickers() if t not in tickers] + list(scan_names), a.seed)
        if scan_names:
            R0 = macro_regime(macro)
            cands, scan_stats = scan_funnel(prices, set(tickers), scan_names)
            short_ = scan_shortlist(cands, prices, macro, funds, R0, SCAN["shortlist"])
            extra = [(t, scan_names[t], "Stocks", "stock", "SPY") for t in short_]
            scan_stats["shortlist"] = len(short_)
    else:
        print("Downloading macro data from FRED ...");  macro = load_macro_live(start)
        print("Downloading prices from Yahoo Finance ...");  prices = load_prices_live(sorted(set(tickers + BENCHMARKS + PROXY_TICKERS + monitor_tickers() + theme_tickers())), a.out)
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
            extra = [(t, names[t], "Stocks", "stock", "SPY") for t in short_]
            for i_, u_ in enumerate(UNIVERSE):            # proper company names for the core list too
                if u_[3] == "stock" and u_[1] == u_[0] and u_[0] in names:
                    UNIVERSE[i_] = (u_[0], names[u_[0]]) + tuple(u_[2:])
            scan_stats["shortlist"] = len(short_)
            print(f"  shortlist: {len(short_)} stocks get the full evidence check")
            keep = set(tickers) | set(BENCHMARKS) | set(PROXY_TICKERS) | set(monitor_tickers()) | set(theme_tickers()) | set(short_)
            prices = {t: v for t, v in prices.items() if t in keep}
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
    R = macro_regime(macro)
    R["proxy_notes"] = proxy_notes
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
    prev_path = os.path.join(a.out, "latest_ideas.csv")
    df, exits, had_prev = changes_vs_previous(df, prev_path)
    asof = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M")
    df.to_csv(os.path.join(a.out, f"ideas_{stamp}.csv"), index=False)
    df.to_csv(prev_path, index=False)
    report = os.path.join(a.out, f"trade_ideas_{stamp}.html")
    bets = independent_bets(df, prices)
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
            options_csv(opts, os.path.join(a.out, "options_plan.csv"))
    monitor = build_monitor(macro, prices)
    monitor_csv(monitor, os.path.join(a.out, "markets.csv"))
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
    themes_prev = os.path.join(a.out, "latest_themes.csv")
    had_prev_th = os.path.exists(themes_prev)
    themes = theme_changes(themes, themes_prev)
    if not themes.empty:
        themes.drop(columns="spark").to_csv(os.path.join(a.out, "themes.csv"), index=False)
        themes.drop(columns="spark").to_csv(themes_prev, index=False)
    crypto = {}
    if not a.no_crypto:
        print("Downloading crypto data (Hyperliquid perps) ...")
        cdata = demo_crypto(a.seed) if a.demo else load_crypto(a.out)
        crypto = build_crypto(cdata, os.path.join(a.out, "crypto_oi.csv"))
        if crypto:
            crypto["coins"].to_csv(os.path.join(a.out, "crypto_coins.csv"))
            crypto["sectors"].drop(columns="spark", errors="ignore").to_csv(os.path.join(a.out, "crypto_sectors.csv"), index=False)
    extras = {"events": upcoming_events(), "bets": bets, "scorecard": scorecard, "news": news, "earnings": earnings,
              "monitor": monitor, "options": opts, "scan": scan_stats, "ext": ext,
              "themes": themes, "themes_prev": had_prev_th, "crypto": crypto}
    page = render(df, R, exits, asof, a.demo, sparks, had_prev, extras)
    for path in (report, os.path.join(a.out, "latest_report.html")) + ((os.path.join(a.out, "index.html"),) if a.site else ()):
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(page)
    wl, al = write_tradingview(df, a.out)
    with open(os.path.join(a.out, "regime.json"), "w") as fh:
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
