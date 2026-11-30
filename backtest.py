#!/usr/bin/env python3
"""
Year-end backtest of the Trade Ideas engine.

At each year-end (default: the last 20) it rebuilds the ideas with ONLY the data that existed on that date:
  - prices up to that day
  - FRED macro data shifted by its publication lag (CPI ~7 weeks, M2 ~9, ...)
  - SEC filings filed on or before that day (revenue growth, operating margin, shares outstanding)
  - CFTC positioning reports released by that day
  - the liquidity regime as it read that week
Then it follows every pick forward:
  - as a TRADE: enter at the year-end close (or on the trigger for "next up" ideas, within 1 month),
    exit on a daily close beyond the stop, at the base target, or after 3 months
  - as BUY-AND-HOLD: 3-month and 12-month return in the idea's direction, against the S&P 500

What can't be rebuilt point-in-time is left out, not faked: analyst estimate revisions, analyst targets,
forward P/E, short interest, Finnhub ratings and insider buying. Stock ideas therefore run on fewer facts
than the live engine. Universe = today's NYSE/Nasdaq listings, so delisted companies are missing
(survivorship bias: results lean optimistic).

    python backtest.py --out docs              # GitHub (needs internet)
    python backtest.py --demo --out /tmp/bt    # synthetic data, offline
"""
import argparse, datetime as dt, gzip, io, json, math, os, sys, time, urllib.request, zipfile
import numpy as np, pandas as pd
import trade_ideas as T

HORIZON, HOLD12, TRIGGER_WINDOW = 63, 252, 21
START_DATA = "2002-01-01"

# ------------------------------------------------------------------ data loading
def download_max(tickers, out_dir, batch=40, start=START_DATA):
    yf = T._setup_yfinance(out_dir)
    out = {}
    def grab(b, threads):
        try:
            raw = yf.download(b, start=start, interval="1d", auto_adjust=True, group_by="ticker",
                              progress=False, threads=threads, timeout=30)
        except Exception:
            return
        for t in b:
            try:
                d = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
                d = d[[c for c in ("Open", "High", "Low", "Close", "Volume") if c in d.columns]].dropna(subset=["Open", "High", "Low", "Close"])
                if len(d) > 60:
                    d.index = pd.to_datetime(d.index).tz_localize(None) if getattr(d.index, "tz", None) else pd.to_datetime(d.index)
                    out[t] = d.astype("float32")
            except Exception:
                pass
    for i in range(0, len(tickers), batch):
        grab(tickers[i:i + batch], 4)
        time.sleep(0.3)
        if (i // batch) % 25 == 24:
            print(f"  ... {i + batch}/{len(tickers)} tickers, {len(out)} with data", flush=True)
    for t in [t for t in tickers if t not in out][:80]:
        grab([t], False)
    print(f"  prices: {len(out)}/{len(tickers)} tickers")
    return out

KEEP_CONCEPTS = T.REV_CONCEPTS + ["OperatingIncomeLoss"]

def _save_gz(obj, path):
    with gzip.open(path + ".tmp", "wt") as f: json.dump(obj, f)
    os.replace(path + ".tmp", path)

def sec_compact(tickers, cache_path=None):
    """Download each company's SEC facts once; keep only what the backtest needs (small). Cached between runs."""
    out = {}
    if cache_path and os.path.exists(cache_path):
        try:
            with gzip.open(cache_path, "rt") as f: out = json.load(f)
        except Exception: out = {}
    have = len(out)
    tickers = [t for t in tickers if t not in out]
    print(f"  {have} cached, {len(tickers)} to download")
    try:
        cik = T.sec_cik_map()
    except Exception as e:
        print(f"  ! SEC ticker map unavailable ({e.__class__.__name__})"); return out
    for n, t in enumerate(tickers, 1):
        c = cik.get(t.upper()) or cik.get(t.upper().replace("-", "."))
        if not c: continue
        try:
            allf = T._get_json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{c:010d}.json", {"User-Agent": T.SEC_UA})["facts"]
            g = allf.get("us-gaap", {})
            keep = lambda es: [{k: e.get(k) for k in ("start", "end", "val", "filed", "frame") if k in e} for es_ in [es] for e in es_]
            rec = {"gaap": {k: {"units": {"USD": keep(g[k].get("units", {}).get("USD", []))}} for k in KEEP_CONCEPTS if k in g},
                   "shares": [{"val": e.get("val"), "filed": e.get("filed", "")} for e in
                              allf.get("dei", {}).get("EntityCommonStockSharesOutstanding", {}).get("units", {}).get("shares", [])]}
            out[t] = rec
        except Exception:
            pass
        time.sleep(0.12)
        if n % 200 == 0:
            print(f"    SEC {n}/{len(tickers)}", flush=True)
            if cache_path: _save_gz(out, cache_path)
    if cache_path: _save_gz(out, cache_path)
    return out

def sec_asof(rec, asof: str) -> dict:
    """Same rules as trade_ideas.load_sec, from the compact record, using filings made on or before `asof`."""
    facts = rec.get("gaap", {}); best = None; out = {}
    for name in T.REV_CONCEPTS:
        if name in facts:
            p = T.ttm_pair(T.quarterly_series(facts[name], asof))
            if p and (best is None or p[2] > best[2]): best = p
    if best and best[1] > 0:
        out["sec_rev_growth"], out["sec_period"] = best[0] / best[1] - 1, best[2]
        if "OperatingIncomeLoss" in facts:
            oi = T.ttm_pair(T.quarterly_series(facts["OperatingIncomeLoss"], asof))
            if oi and oi[2] == best[2] and best[0] > 0:
                out["sec_margin_now"], out["sec_margin_prev"] = oi[0] / best[0], oi[1] / best[1]
    sh = [e for e in rec.get("shares", []) if e.get("filed", "") <= asof and e.get("val")]
    if sh:
        lf = max(e["filed"] for e in sh)
        out["shares"] = sum(float(e["val"]) for e in sh if e["filed"] == lf)
    return out

def load_profiles(tickers, cache_path):
    """Sector / industry only (they don't change much and carry no look-ahead in the scores). Cached."""
    try: cache = json.load(open(cache_path))
    except Exception: cache = {}
    todo = [t for t in tickers if t not in cache]
    if todo:
        yf = T._setup_yfinance(os.path.dirname(cache_path))
        print(f"  sector/industry for {len(todo)} stocks ...")
        for n, t in enumerate(todo, 1):
            try:
                info = yf.Ticker(t).info or {}
                cache[t] = {"sector": info.get("sector"), "industry": info.get("industry")}
            except Exception:
                cache[t] = {}
            if n % 100 == 0:
                print(f"    {n}/{len(todo)}", flush=True); json.dump(cache, open(cache_path, "w"))
        json.dump(cache, open(cache_path, "w"))
    return cache

def load_cot_history(first_year: int) -> pd.DataFrame:
    frames = []
    for y in range(first_year, dt.date.today().year + 1):
        try:
            req = urllib.request.Request(f"https://www.cftc.gov/files/dea/history/deacot{y}.zip", headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                z = zipfile.ZipFile(io.BytesIO(r.read()))
            name = next(n for n in z.namelist() if n.lower().endswith(".txt"))
            frames.append(pd.read_csv(z.open(name), low_memory=False, dtype={"CFTC Contract Market Code": str}))
        except Exception as e:
            print(f"  ! CFTC {y} unavailable ({e.__class__.__name__})")
    if not frames: return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True); df.columns = [c.strip() for c in df.columns]
    df["code"] = df["CFTC Contract Market Code"].astype(str).str.strip().str.zfill(6)
    df["date"] = pd.to_datetime(df["As of Date in Form YYYY-MM-DD"])
    return df

def cot_asof(df: pd.DataFrame, date: pd.Timestamp) -> dict:
    """Same output as trade_ideas.load_cot, using reports published by `date` (Tuesday data, released Friday)."""
    if df.empty: return {}
    out = {}
    avail = df[df.date + pd.Timedelta(days=3) <= date]
    for t, (code, sign) in T.COT_CODES.items():
        sub = avail[avail.code == code].sort_values("date")
        if len(sub) < 52: continue
        net = sign * (sub["Noncommercial Positions-Long (All)"] - sub["Noncommercial Positions-Short (All)"]) / sub["Open Interest (All)"]
        net = net.tail(156)
        out[t] = {"pct": float((net <= net.iloc[-1]).mean()), "net": float(net.iloc[-1]),
                  "date": sub.date.iloc[-1].strftime("%d %b %Y"), "market": str(sub["Market and Exchange Names"].iloc[-1]).strip()}
    return out

# ------------------------------------------------------------------ point-in-time helpers
def lagged(s: pd.Series, key: str) -> pd.Series:
    s = s.dropna().copy()
    s.index = pd.to_datetime(s.index).tz_localize(None) if getattr(s.index, "tz", None) else pd.to_datetime(s.index)
    lag = T.PUB_LAG.get(key, 0)
    if lag: s.index = s.index + pd.Timedelta(weeks=lag)
    return s

def macro_asof(MACRO_L: dict, date) -> dict:
    return {k: v[v.index <= date] for k, v in MACRO_L.items() if isinstance(v, pd.Series) and len(v[v.index <= date])}

def regime_asof(m_asof: dict, P_full: pd.DataFrame, date) -> dict:
    base = T.macro_regime(m_asof)
    Pc = P_full[P_full.index <= date]
    orig = T.regime_panel
    T.regime_panel = lambda m, _P=Pc: _P
    try:
        R2 = T.v2_regime(m_asof, base) if len(Pc) else {}
    finally:
        T.regime_panel = orig
    want = os.environ.get("BT_REGIME", "v2")
    if want == "v2" and R2:
        R2["v1_score"], R2["v1_label"] = base["score"], base["label"]
        return R2
    base["model"] = "v1"
    if len(Pc): base["label"] = str(Pc["v1_label"].iloc[-1])
    return base

def year_ends(prices: dict, n: int) -> list[pd.Timestamp]:
    spy = prices["SPY"].index
    ends = []
    for y in sorted({d.year for d in spy}):
        dec = spy[(spy.year == y) & (spy.month == 12)]
        if len(dec) and dec[-1].day >= 20: ends.append(dec[-1])
    return ends[-n:]

# ------------------------------------------------------------------ simulation
def simulate(d_full: pd.DataFrame, date, d: int, state: str, entry: float, stop: float, target, spy: pd.Series) -> dict:
    fut = d_full[d_full.index > date]
    c0 = float(d_full.loc[:date, "Close"].iloc[-1])
    res = {"close_at_signal": c0}
    if fut.empty:
        return {**res, "status": "no data after signal"}
    # entry
    if state == "EARLY":
        win = fut.iloc[:TRIGGER_WINDOW]
        hit = win[(win.Close - entry) * d >= 0]
        if hit.empty:
            return {**res, "status": "not triggered within 1 month"}
        e_date, e_px = hit.index[0], float(hit.Close.iloc[0])
    else:
        e_date, e_px = date, c0
    path = d_full[d_full.index > e_date].Close.iloc[:HORIZON].astype(float)
    if path.empty:
        return {**res, "status": "no data after entry"}
    exit_px, exit_d, why = float(path.iloc[-1]), path.index[-1], "time (3 months)" if len(path) >= HORIZON else "open (still running)"
    for t_, px in path.items():
        if (px - stop) * d <= 0:
            exit_px, exit_d, why = float(px), t_, "stop"; break
        if target is not None and not pd.isna(target) and (px - target) * d >= 0:
            exit_px, exit_d, why = float(px), t_, "base target"; break
    trade = d * (exit_px / e_px - 1)
    cl = d_full.Close.astype(float)
    after = cl[cl.index > date]
    r3 = d * (float(after.iloc[min(HORIZON, len(after)) - 1]) / c0 - 1) if len(after) else np.nan
    r12 = d * (float(after.iloc[min(HOLD12, len(after)) - 1]) / c0 - 1) if len(after) else np.nan
    s0 = float(spy[spy.index <= date].iloc[-1]); sa = spy[spy.index > date]
    spy12 = float(sa.iloc[min(HOLD12, len(sa)) - 1]) / s0 - 1 if len(sa) else np.nan
    return {**res, "status": "ok", "entry_date": str(e_date.date()), "entry_px": e_px, "exit_date": str(exit_d.date()),
            "exit_px": exit_px, "exit_why": why, "days_held": int(len(path[path.index <= exit_d])),
            "trade_ret": trade, "risk_pct_real": abs(e_px - stop) / e_px, "ret_3m": r3, "ret_12m": r12, "spy_12m": spy12,
            "complete_12m": len(after) >= HOLD12}

# ------------------------------------------------------------------ main loop
def run(prices_full, MACRO_L, P_full, SEC, PROF, COT, names, years, universe_core, scan=True):
    rows, yr_meta = [], []
    spy_full = prices_full["SPY"].Close.astype(float)
    core_set = {u[0] for u in T.UNIVERSE}
    for date in years:
        asof = str(date.date())
        print(f"\n=== {asof} ===", flush=True)
        px = {t: d.loc[:date] for t, d in prices_full.items()}
        px = {t: d for t, d in px.items() if len(d) > 60}
        m = macro_asof(MACRO_L, date)
        if "DX-Y.NYB" in px: m["dxy"] = px["DX-Y.NYB"]["Close"].astype(float)
        m["_cot"] = cot_asof(COT, date)
        R = regime_asof(m, P_full, date)
        print(f"  regime {R.get('model')} {R['label']} {R['score']:+.2f}")
        # stock fundamentals as of the date
        funds = {}
        def fund_for(t):
            f = dict(PROF.get(t) or {})
            if t in SEC: f.update(sec_asof(SEC[t], asof))
            return f
        for u in T.UNIVERSE:
            if u[3] == "stock": funds[u[0]] = fund_for(u[0])
        extra = []
        if scan and names:
            cands, st = T.scan_funnel({t: d for t, d in px.items() if t not in core_set}, core_set, names)
            for t in cands: funds[t] = fund_for(t)
            short_ = T.scan_shortlist(cands, px, m, funds, R, T.SCAN["shortlist"])
            extra = [(t, names.get(t, t), "Stocks", "stock", "SPY") for t in short_]
            print(f"  scan: {st['liquid']} liquid, {len(cands)} trending, {len(short_)} shortlisted")
        T.SECTOR_STATE.clear(); T.STRENGTH_REF.clear()
        df, _ = T.build_ideas(px, m, funds, R, extra)
        if df.empty:
            print("  no ideas"); continue
        q = df[df.qualifies & df.direction.isin(["LONG", "SHORT"])]
        yr_meta.append({"date": asof, "regime": R["label"], "regime_score": R["score"], "model": R.get("model"),
                        "qualifying": int(len(q)), "best": int(df.best_idea.sum()), "next": int(df.next_up.sum()),
                        "universe": int(len(df))})
        for _, r in q.iterrows():
            d = 1 if r.direction == "LONG" else -1
            sim = simulate(prices_full[r.ticker], date, d, r.state, float(r.entry), float(r.stop),
                           r.get("target_base"), spy_full) if r.ticker in prices_full else {"status": "no prices"}
            rows.append({"signal_date": asof, "regime": R["label"], "ticker": r.ticker, "name": r["name"], "asset_class": r.asset_class,
                         "scan": bool(r.scan), "direction": r.direction, "state": r.state, "conviction": r.conviction,
                         "n_for": r.n_for, "n_against": r.n_against, "payoff": r.get("payoff"), "upside": r.get("upside"),
                         "risk_pct": r.risk_pct, "entry": r.entry, "stop": r.stop, "target_base": r.get("target_base"),
                         "target_basis": r.get("target_basis"), "tradable": bool(r.tradable),
                         "best_idea": bool(r.best_idea), "next_up": bool(r.next_up), "against_regime": bool(r.get("against_regime", False)),
                         "supporting": r.supporting, "against": r.against, **sim})
        b = df[df.best_idea]
        print("  best: " + ", ".join(f"{x.direction[0]} {x.ticker}" for _, x in b.iterrows()))
    return pd.DataFrame(rows), pd.DataFrame(yr_meta)

# ------------------------------------------------------------------ summary + report
def stats(x: pd.DataFrame) -> dict:
    ok = x[x.status == "ok"]
    if ok.empty: return {"n": 0}
    w, l = ok[ok.trade_ret > 0].trade_ret, ok[ok.trade_ret <= 0].trade_ret
    full = ok[ok.complete_12m == True]
    return {"n": int(len(ok)), "hit": float((ok.trade_ret > 0).mean()), "avg_win": float(w.mean()) if len(w) else np.nan,
            "avg_loss": float(l.mean()) if len(l) else np.nan, "expectancy": float(ok.trade_ret.mean()),
            "exp_R": float((ok.trade_ret / ok.risk_pct_real).mean()),
            "target": float((ok.exit_why == "base target").mean()), "stopped": float((ok.exit_why == "stop").mean()),
            "ret_3m": float(ok.ret_3m.mean()), "ret_12m": float(full.ret_12m.mean()) if len(full) else np.nan,
            "beat_spy_12m": float(((full.ret_12m - np.where(full.direction == "LONG", full.spy_12m, -full.spy_12m)) > 0).mean()) if len(full) else np.nan}

def random_baseline(prices_full, picks: pd.DataFrame, spy, n_rep=20, seed=3) -> dict:
    """Same dates, same directions, same stop/target distances, random liquid instruments: does the thesis add anything?"""
    rng = np.random.default_rng(seed); rets = []
    pool_by_date = {}
    for _, r in picks[picks.status == "ok"].iterrows():
        date = pd.Timestamp(r.signal_date); d = 1 if r.direction == "LONG" else -1
        if date not in pool_by_date:
            pool_by_date[date] = [t for t, x in prices_full.items() if len(x[x.index <= date]) > 250 and len(x[x.index > date]) > 5
                                  and T.dollar_volume(x[x.index <= date]) >= T.SCAN["min_dollar_vol"]]
        pool = pool_by_date[date]
        if not pool: continue
        for t in rng.choice(pool, size=min(n_rep, len(pool)), replace=False):
            x = prices_full[t]; c0 = float(x.loc[:date, "Close"].iloc[-1])
            rp, up = float(r.risk_pct_real), float(r.upside) if pd.notna(r.upside) else 3 * float(r.risk_pct_real)
            s = simulate(x, date, d, "FRESH", c0, c0 * (1 - d * rp), c0 * (1 + d * up), spy)
            if s.get("status") == "ok": rets.append(s["trade_ret"])
    return {"n": len(rets), "expectancy": float(np.mean(rets)) if rets else np.nan, "hit": float(np.mean(np.array(rets) > 0)) if rets else np.nan}

def pct(x, d=1): return "–" if x is None or pd.isna(x) else f"{x:+.{d}%}"
def pc0(x): return "–" if x is None or pd.isna(x) else f"{x:.0%}"

def report(res: pd.DataFrame, meta: pd.DataFrame, base: dict, out_dir: str, notes: list):
    os.makedirs(out_dir, exist_ok=True)
    res.to_csv(os.path.join(out_dir, "all_qualifying.csv"), index=False)
    best = res[res.best_idea]
    best.to_csv(os.path.join(out_dir, "best_ideas.csv"), index=False)
    meta.to_csv(os.path.join(out_dir, "years.csv"), index=False)
    groups = {"Best ideas": best, "Next up (if triggered)": res[res.next_up], "All qualifying": res}
    S = {k: stats(v) for k, v in groups.items()}
    by = lambda col, sub=res: {str(k): stats(v) for k, v in sub.groupby(col)}
    conv_band = pd.cut(res.conviction, [39, 59, 79, 101], labels=["40-59", "60-79", "80-100"])
    pay_band = pd.cut(res.payoff, [0, 2, 3, 5, 1e9], labels=["under 2:1", "2-3:1", "3-5:1", "over 5:1"])
    summary = {"overall": S, "random_baseline": base, "by_conviction": {str(k): stats(v) for k, v in res.groupby(conv_band, observed=True)},
               "by_payoff": {str(k): stats(v) for k, v in res.groupby(pay_band, observed=True)}, "by_regime": by("regime"),
               "by_state": by("state"), "by_direction": by("direction"), "by_class": by("asset_class"),
               "best_by_year": {str(k): stats(v) for k, v in best.groupby("signal_date")}, "notes": notes,
               "computed": str(dt.date.today())}
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=1, default=float)
    # ---- console summary (also in the run log)
    print("\n================ BACKTEST SUMMARY ================")
    for k, s in S.items():
        if s.get("n"):
            print(f"{k:24s} n={s['n']:4d} hit {pc0(s['hit'])}  avg win {pct(s['avg_win'])}  avg loss {pct(s['avg_loss'])}  "
                  f"expectancy {pct(s['expectancy'], 2)} per trade  target {pc0(s['target'])} stop {pc0(s['stopped'])}  12m {pct(s['ret_12m'])}  beat SPY {pc0(s['beat_spy_12m'])}")
    print(f"{'Random, same rules':24s} n={base['n']:4d} hit {pc0(base['hit'])}  expectancy {pct(base['expectancy'], 2)}")
    for name_, key in (("conviction", "by_conviction"), ("asymmetry", "by_payoff"), ("regime", "by_regime")):
        print(f"-- by {name_}: " + " | ".join(f"{k}: n={v['n']} exp {pct(v.get('expectancy'), 2)} hit {pc0(v.get('hit'))}" for k, v in summary[key].items() if v.get("n")))
    # ---- HTML
    css = T.CSS
    def stat_row(k, s):
        if not s.get("n"): return f"<tr><td>{T.esc(k)}</td><td colspan='8' class='mut'>no trades</td></tr>"
        return (f"<tr><td>{T.esc(k)}</td><td class='n'>{s['n']}</td><td class='n'>{pc0(s['hit'])}</td><td class='n up'>{pct(s['avg_win'])}</td>"
                f"<td class='n dn'>{pct(s['avg_loss'])}</td><td class='n'><b>{pct(s['expectancy'], 2)}</b></td><td class='n'>{pc0(s['target'])} / {pc0(s['stopped'])}</td>"
                f"<td class='n'>{pct(s['ret_12m'])}</td><td class='n'>{pc0(s['beat_spy_12m'])}</td></tr>")
    head = ("<tr class='hd'><th></th><th class='n'>Trades</th><th class='n'>Hit rate</th><th class='n'>Avg win</th><th class='n'>Avg loss</th>"
            "<th class='n'>Expectancy</th><th class='n'>Target / stop</th><th class='n'>12m hold</th><th class='n'>Beat S&amp;P 12m</th></tr>")
    tbl = lambda d_: "<table class='mon'>" + head + "".join(stat_row(k, v) for k, v in d_.items()) + "</table>"
    yr_html = ["<table class='mon'><tr class='hd'><th>Year-end</th><th>Regime</th><th>Picks (trade result · 12-month hold)</th><th class='n'>Avg trade</th></tr>"]
    for _, y in meta.iterrows():
        b = best[best.signal_date == y.date]
        cells = []
        for _, r in b.iterrows():
            if r.status != "ok":
                cells.append(f"<span class='mut'>{r.direction[0]} {T.esc(r.ticker)} ({T.esc(r.status)})</span>"); continue
            cls = "up" if r.trade_ret > 0 else "dn"
            cells.append(f"<span class='{'L' if r.direction == 'LONG' else 'S'}'>{r.direction[0]}</span> <b>{T.esc(r.ticker)}</b> "
                         f"<span class='{cls}'>{pct(r.trade_ret)}</span> <span class='mut'>({T.esc(r.exit_why)} · 12m {pct(r.ret_12m)})</span>")
        avg = b[b.status == "ok"].trade_ret.mean() if len(b) else np.nan
        yr_html.append(f"<tr><td>{y.date[:4]}</td><td>{y.regime} {y.regime_score:+.2f}</td><td>{'<br>'.join(cells) or '<span class=mut>no best idea</span>'}</td>"
                       f"<td class='n {'up' if avg > 0 else 'dn'}'>{pct(avg)}</td></tr>")
    yr_html.append("</table>")
    page = (f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>Trade Ideas · year-end backtest</title><style>{css}</style></head><body><div class='wrap'>"
            f"<h1>Year-end backtest</h1><p class='mut'>Ideas rebuilt at each year-end with only the data available that day, "
            f"then followed for 3 months as a trade (stop, base target, time exit) and 12 months as a hold. Computed {dt.date.today()}.</p>"
            f"<h2>Does it work?</h2>{tbl({**S, 'Random picks, same rules': {**base, 'avg_win': np.nan, 'avg_loss': np.nan, 'target': np.nan, 'stopped': np.nan, 'ret_12m': np.nan, 'beat_spy_12m': np.nan} if base.get('n') else {'n': 0}})}"
            "<p class='mut'>Expectancy = average trade return. Random picks: same dates, directions, stop and target distances on random liquid instruments, so the gap shows what the thesis adds.</p>"
            f"<h2>Best ideas, year by year</h2>{''.join(yr_html)}"
            f"<h2>Does higher conviction do better?</h2>{tbl(summary['by_conviction'])}"
            f"<h2>Does more asymmetry do better?</h2>{tbl(summary['by_payoff'])}"
            f"<h2>By regime</h2>{tbl(summary['by_regime'])}<h2>By timing state</h2>{tbl(summary['by_state'])}"
            f"<h2>Long vs short</h2>{tbl(summary['by_direction'])}<h2>By asset class</h2>{tbl(summary['by_class'])}"
            "<h2>Read before trusting this</h2><ul class='pl'>" + "".join(f"<li>{T.esc(n_)}</li>" for n_ in notes) + "</ul>"
            "<p class='mut'>Files: best_ideas.csv, all_qualifying.csv, years.csv, summary.json in this folder.</p></div></body></html>")
    open(os.path.join(out_dir, "index.html"), "w").write(page)
    print(f"\nReport: {os.path.join(out_dir, 'index.html')}")

NOTES = [
    "Point-in-time: prices to the signal day; FRED data shifted by its publication lag; SEC filings filed by that day; CFTC reports released by that day.",
    "Left out because they can't be rebuilt honestly: analyst estimate revisions and targets, forward P/E (so the peer-valuation upside), short interest, Finnhub ratings, insider buying. Stock ideas run on fewer facts than the live engine.",
    "SEC XBRL data mostly starts in 2009-2011, so stock fundamentals are thin before then.",
    "Universe = today's NYSE/Nasdaq listings plus the core list: companies that were delisted or went bust are missing (survivorship bias - results lean optimistic, mostly for longs).",
    "Sector and industry labels are today's.",
    "Settings are today's code, unchanged; nothing was tuned to make the past look good.",
    "Trades exit on daily closes (a stop can be worse than planned on a gap). No costs, slippage or borrow fees.",
    "Regime model: v2 for every year by default (BT_REGIME=v1 to compare). v2 was chosen using the full-history regime backtest, which is mild hindsight.",
]

# ------------------------------------------------------------------ demo (offline)
def demo_data(n_days=2600, seed=5):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n_days)
    tick = sorted({u[0] for u in T.UNIVERSE} | set(T.BENCHMARKS) | set(T.sector_tickers()) | {"DX-Y.NYB"} | set(T.DEMO_SCAN))
    P = {}
    for t in tick:
        r = rng.normal(rng.normal(0.0003, 0.0006), 0.018, n_days)
        c = 100 * np.exp(np.cumsum(r))
        P[t] = pd.DataFrame({"Open": c, "High": c * 1.01, "Low": c * 0.99, "Close": c, "Volume": 5e5 * np.ones(n_days)}, index=idx).astype("float32")
    d = pd.date_range(end=pd.Timestamp.today(), periods=n_days * 7 // 5, freq="D")
    walk = lambda a, s: pd.Series(a + np.cumsum(rng.normal(0, s, len(d))), index=d)
    M = {"fed_funds": walk(3, 0.02).clip(0), "ust2y": walk(3, 0.03), "ust10y": walk(3.5, 0.03), "real10y": walk(1, 0.02),
         "cpi": pd.Series(np.linspace(220, 320, len(d)), index=d).resample("MS").last(), "fed_assets": walk(4e6, 5e3), "tga": walk(500, 5),
         "rrp": walk(100, 3).clip(0), "hy_spread": walk(4, 0.03).clip(2), "ecb_assets": walk(5e6, 5e3), "boj_assets": walk(6e6, 5e3),
         "nfci": walk(-0.3, 0.01), "m2": pd.Series(np.linspace(15e3, 22e3, len(d)), index=d).resample("MS").last()}
    for c_ in ("USD", "EUR", "GBP", "JPY", "AUD", "CAD", "CHF", "NZD"):
        M[f"r3m_{c_}"] = walk(2, 0.02).resample("MS").last()
    names = {t: t for t in T.DEMO_SCAN}
    rng2 = np.random.default_rng(1)
    def fake_sec(t):
        q = []; base = 100.0
        for i, end in enumerate(pd.date_range("2008-03-31", pd.Timestamp.today(), freq="QE")):
            base *= 1 + rng2.normal(0.02, 0.05)
            q.append({"start": str((end - pd.Timedelta(days=90)).date()), "end": str(end.date()), "val": base, "filed": str((end + pd.Timedelta(days=40)).date())})
        return {"gaap": {"Revenues": {"units": {"USD": q}}}, "shares": [{"val": 1e8, "filed": "2008-05-01"}]}
    stocks = [u[0] for u in T.UNIVERSE if u[3] == "stock"] + list(names)
    SEC = {t: fake_sec(t) for t in stocks}
    PROF = {t: {"sector": "Technology", "industry": ["Semis", "Software", "Retail", "Banks"][hash(t) % 4]} for t in stocks}
    return P, M, SEC, PROF, names

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs"); ap.add_argument("--years", type=int, default=20)
    ap.add_argument("--demo", action="store_true"); ap.add_argument("--no-scan", action="store_true")
    ap.add_argument("--cache", default=".bt_cache", help="folder for the SEC / profile caches (kept between GitHub runs)")
    a = ap.parse_args()
    out_dir = os.path.join(a.out, "backtest"); os.makedirs(out_dir, exist_ok=True)
    data_dir = a.cache; os.makedirs(data_dir, exist_ok=True)
    T.raise_open_file_limit()
    if a.demo:
        P, M, SEC, PROF, names = demo_data(); COT = pd.DataFrame()
        years = year_ends(P, min(a.years, 6))
    else:
        core = sorted({u[0] for u in T.UNIVERSE} | set(T.BENCHMARKS) | set(T.PROXY_TICKERS) | set(T.sector_tickers()) | {"DX-Y.NYB"})
        print("FRED macro history ...", flush=True)
        M = T.load_macro_live("1999-01-01")
        print(f"Prices since {START_DATA} for the core list ({len(core)}) ...", flush=True)
        P = download_max(core, data_dir, batch=20)
        names = {}
        if not a.no_scan:
            names = T.load_us_listings(a.out)
            todo = [t for t in names if t not in P]
            print(f"Prices since {START_DATA} for {len(todo)} listed stocks (30-60 minutes) ...", flush=True)
            P.update(download_max(todo, data_dir, batch=40))
        years = year_ends(P, a.years)
        print("Which stocks ever made the scan? (to limit the SEC downloads) ...", flush=True)
        core_set = {u[0] for u in T.UNIVERSE}
        need = {u[0] for u in T.UNIVERSE if u[3] == "stock" and T.is_us_stock(u[0])}
        for date in years:
            px = {t: d.loc[:date] for t, d in P.items() if t not in core_set and t in names}
            need |= set(T.scan_funnel({t: d for t, d in px.items() if len(d) > 60}, core_set, names)[0])
        print(f"SEC filings for {len(need)} stocks (once each) ...", flush=True)
        SEC = sec_compact(sorted(need), os.path.join(data_dir, "sec_compact.json.gz"))
        PROF = load_profiles(sorted(need | {u[0] for u in T.UNIVERSE if u[3] == "stock"}), os.path.join(data_dir, "bt_profiles.json"))
        print("CFTC positioning history ...", flush=True)
        COT = load_cot_history(years[0].year - 3)
    MACRO_L = {k: lagged(v, k) for k, v in M.items() if isinstance(v, pd.Series)}
    Mw = dict(M)
    if "DX-Y.NYB" in P: Mw["dxy"] = P["DX-Y.NYB"]["Close"].astype(float)
    P_full = T.regime_panel(Mw)
    print(f"Year-ends: {', '.join(str(y.date()) for y in years)}", flush=True)
    res, meta = run(P, MACRO_L, P_full, SEC, PROF, COT, names, years, None, scan=not a.no_scan)
    if res.empty:
        sys.exit("No qualifying ideas in any year - nothing to report.")
    base = random_baseline(P, res[res.best_idea | res.next_up] if (res.best_idea | res.next_up).any() else res, P["SPY"].Close.astype(float))
    report(res, meta, base, out_dir, NOTES)

if __name__ == "__main__":
    main()
