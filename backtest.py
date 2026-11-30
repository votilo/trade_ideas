#!/usr/bin/env python3
"""
Monthly backtest of the Trade Ideas engine: v1 rules (frozen) vs v2 rules, on the same history.

At every month-end since 2006 it rebuilds the ideas with ONLY the data that existed that day (prices; FRED shifted by
its publication lag; SEC filings filed by then; CFTC reports released by then; the liquidity regime as it read that
week), then trades them realistically: next-open entry, daily-bar stops and targets (gaps fill at the open), costs
and short borrow. It compares the v1 and v2 books, random picks matched on date/direction/volatility, and tests
which signals actually rank trades. The pre-registered tests are written to docs/backtest/hypotheses.md first.
It also writes docs/data/ev_table.json: the walk-forward outcome table the live v2 rules use.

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


# ================================================================== v2 backtest: monthly, realistic fills, v1 vs v2 rules
MIN_EV_TRADES = 300          # the v2 outcome table is only used once this many earlier trades have finished
RANDOM_REPS = 10
CHECKPOINT = None            # path: trades so far are saved every 24 months (in case the job times out)
SPLIT = "2016-01-01"         # the out-of-sample era for anything that learns (the EV table) - fixed in hypotheses.md

def month_ends(prices: dict, start="2006-01-01") -> list[pd.Timestamp]:
    idx = prices["SPY"].index
    idx = idx[idx >= start]
    s = pd.Series(idx, index=idx)
    ends = s.groupby([idx.year, idx.month]).max().tolist()
    last = idx[-1]
    return [d for d in ends if not (d.year == last.year and d.month == last.month)]   # complete months only

def precompute(prices: dict) -> tuple[dict, dict]:
    """Per instrument: 50-day average $ volume and 60-day realised vol, so the random pools are cheap."""
    DV, RV = {}, {}
    for t, d in prices.items():
        c = d["Close"].astype("float64")
        if "Volume" in d:
            dv = (c * d["Volume"].astype("float64")).rolling(50).mean()
            DV[t] = dv.astype("float32")
        RV[t] = (np.log(c).diff().rolling(60).std() * math.sqrt(252)).astype("float32")
    return DV, RV

def at(series: pd.Series, date):
    s = series.loc[:date]
    return float(s.iloc[-1]) if len(s) and pd.notna(s.iloc[-1]) else np.nan

def simulate2(d_full: pd.DataFrame, date, d: int, state: str, entry_lvl: float, stop: float, target,
              asset_class: str, dollar_vol) -> dict:
    """Realistic execution: enter at the NEXT open (EARLY: the open after the trigger close, within 21 days).
    Exits use daily highs/lows: a gap through the stop fills at the open; a touch fills at the stop;
    if stop and target are both touched on one day, assume the stop came first. Costs and borrow deducted."""
    fut = d_full[d_full.index > date]
    if fut.empty: return {"status": "no data after signal"}
    if state == "EARLY":
        win = fut.iloc[:TRIGGER_WINDOW]
        hit = win[(win.Close - entry_lvl) * d >= 0]
        if hit.empty: return {"status": "not triggered"}
        sig_day = hit.index[0]
    else:
        sig_day = date
    bars = d_full[d_full.index > sig_day].iloc[:HORIZON]
    if bars.empty: return {"status": "no data after signal"}
    O, H, L, C = (bars[k].astype(float).to_numpy() for k in ("Open", "High", "Low", "Close"))
    e_px = O[0]
    if not np.isfinite(e_px) or e_px <= 0: return {"status": "bad price"}
    if (e_px - stop) * d <= 0: return {"status": "opened beyond the stop"}
    tgt = float(target) if target is not None and not pd.isna(target) else None
    exit_px, why, k = C[-1], ("time" if len(bars) >= HORIZON else "open"), len(bars) - 1
    for i in range(len(bars)):
        if i > 0 and (O[i] - stop) * d <= 0:
            exit_px, why, k = O[i], "stop (gap)", i; break
        touched_stop = (L[i] <= stop) if d > 0 else (H[i] >= stop)
        if touched_stop:
            exit_px, why, k = stop, "stop", i; break
        if tgt is not None:
            if i > 0 and (O[i] - tgt) * d >= 0:
                exit_px, why, k = O[i], "target", i; break
            if ((H[i] >= tgt) if d > 0 else (L[i] <= tgt)):
                exit_px, why, k = tgt, "target", i; break
    gross = d * (exit_px / e_px - 1)
    cost = T.trade_cost(asset_class, dollar_vol, "LONG" if d > 0 else "SHORT", k + 1)
    return {"status": "ok", "entry_date": bars.index[0], "entry_px": e_px, "exit_date": bars.index[k], "exit_px": float(exit_px),
            "outcome": "target" if why == "target" else ("stop" if why.startswith("stop") else why), "exit_why": why,
            "days_held": k + 1, "gross": gross, "cost": cost, "net": gross - cost, "risk_real": abs(e_px - stop) / e_px}

# ------------------------------------------------------------------ walk-forward outcome table
def build_ev_table(done: pd.DataFrame, trained_to) -> dict:
    """From finished trades only: how often similar trades hit target / stop / neither, by the keys in trade_ideas.ev_keys."""
    if len(done) < MIN_EV_TRADES: return {}
    x = done[done.outcome.isin(["target", "stop", "time"])]
    if len(x) < MIN_EV_TRADES: return {}
    keys = [T.ev_keys(r.direction, r.regime_fit, r.state, r.upside, r.rv) for r in x.itertuples()]
    cells = {}
    for lvl in range(4):
        col = [k[lvl] for k in keys]
        g = x.assign(_k=col).groupby("_k")
        for k_, grp in g:
            n = len(grp)
            pT, pS = float((grp.outcome == "target").mean()), float((grp.outcome == "stop").mean())
            tm = grp[grp.outcome == "time"].gross
            cells[k_] = {"n": n, "pT": pT, "pS": pS, "pN": 1 - pT - pS, "rN": float(tm.mean()) if len(tm) else 0.0,
                         "sd": float(grp.net.std()) if n > 1 else 0.2}
    return {"cells": cells, "trained_to": str(pd.Timestamp(trained_to).date()), "n_trades": int(len(x)),
            "note": "Walk-forward outcome table from backtest.py. Keys: direction|regime fit|timing state|target distance|volatility band."}

# ------------------------------------------------------------------ v2 scoring on the same ideas
def rescore_v2(df: pd.DataFrame) -> pd.DataFrame:
    """v2 conviction: earnings facts capped as one group (stocks only). If the direction would change, the idea drops out of v2."""
    conv2, q2 = [], []
    T.RULES = "v2"
    try:
        for r in df.itertuples():
            if r.direction not in ("LONG", "SHORT"):
                conv2.append(0.0); q2.append(False); continue
            if r.asset_class != "Stocks":
                conv2.append(r.conviction); q2.append(bool(r.qualifies)); continue
            E = json.loads(r.evidence) if isinstance(r.evidence, str) else []
            d, c, nf, na, wf = T.score_thesis(E, "stock")
            same = d == (1 if r.direction == "LONG" else -1)
            conv2.append(c if same else 0.0)
            q2.append(bool(same and c >= 40 and wf >= 2 and nf > na))
    finally:
        T.RULES = "v1"
    df = df.copy(); df["conviction_v2"], df["qualifies_v2"] = conv2, q2
    return df

def v2_books(df: pd.DataFrame, px: dict, label: str) -> tuple[list, list]:
    T.RULES = "v2"
    try:
        x = df.copy(); x["conviction"], x["qualifies"] = x.conviction_v2, x.qualifies_v2
        ok_ = x.qualifies & (x.regime_fit != "against")
        fresh_ok = (x.state == "FRESH") & (pd.to_numeric(x.days_since, errors="coerce").fillna(0) >= 5)
        best = T.build_book(x[ok_ & ((x.state == "CONFIRMED") | fresh_ok)], px, T.TOP_N[label], new_only=True)
        nxt = T.build_book(x[ok_ & (x.state == "EARLY")], px, 4, cap_class=False, exclude=set(best))
    finally:
        T.RULES = "v1"
    return best, nxt

# ------------------------------------------------------------------ main loop
def run2(P, MACRO_L, P_full, SEC, PROF, COT, names, dates, DV, RV, sec_fetch=None, prof_fetch=None, scan=True, seed=11):
    rng = np.random.default_rng(seed)
    core_set = {u[0] for u in T.UNIVERSE}
    trades, rnd, meta = [], [], []
    done_cache = pd.DataFrame()
    t0 = time.time()
    for n_d, date in enumerate(dates, 1):
        asof = str(date.date())
        px = {t: d.loc[:date] for t, d in P.items()}
        px = {t: d for t, d in px.items() if len(d) > 60}
        m = macro_asof(MACRO_L, date)
        if "DX-Y.NYB" in px: m["dxy"] = px["DX-Y.NYB"]["Close"].astype(float)
        m["_cot"] = cot_asof(COT, date)
        R = regime_asof(m, P_full, date)
        # walk-forward outcome table: only trades that had finished before this date
        if trades:
            allt = pd.DataFrame(trades)
            done = allt[(allt.status == "ok") & (pd.to_datetime(allt.exit_date) < date) & allt.outcome.isin(["target", "stop", "time"])]
        else:
            done = pd.DataFrame()
        T.EV_TABLE.clear(); T.EV_TABLE.update(build_ev_table(done, date) if len(done) else {})
        funds = {}
        def fund_for(t):
            f = dict(PROF.get(t) or {})
            if t in SEC: f.update(sec_asof(SEC[t], asof))
            return f
        stock_core = [u[0] for u in T.UNIVERSE if u[3] == "stock"]
        extra = []
        cands = []
        if scan and names:
            cands, st = T.scan_funnel({t: d for t, d in px.items() if t not in core_set}, core_set, names)
            if sec_fetch: sec_fetch([t for t in cands if t not in SEC])
            if prof_fetch: prof_fetch([t for t in cands if t not in PROF])
        for t in stock_core + list(cands): funds[t] = fund_for(t)
        if cands:
            short_ = T.scan_shortlist(cands, px, m, funds, R, T.SCAN["shortlist"])
            extra = [(t, names.get(t, t), "Stocks", "stock", "SPY") for t in short_]
        T.SECTOR_STATE.clear(); T.STRENGTH_REF.clear(); T.RULES = "v1"
        df, _ = T.build_ideas(px, m, funds, R, extra)
        if df.empty: continue
        df = rescore_v2(df)
        b2, n2 = v2_books(df, px, R["label"])
        df["best_v2"], df["next_v2"] = df.ticker.isin(b2), df.ticker.isin(n2)
        sel = df[(df.qualifies | df.qualifies_v2) & df.direction.isin(["LONG", "SHORT"])]
        for r in sel.itertuples():
            d = 1 if r.direction == "LONG" else -1
            sim = simulate2(P[r.ticker], date, d, r.state, float(r.entry), float(r.stop), r.target_base, r.asset_class, r.dollar_vol)
            trades.append({"date": asof, "regime": R["label"], "regime_score": R["score"], "ticker": r.ticker, "asset_class": r.asset_class,
                           "scan": bool(r.scan), "direction": r.direction, "state": r.state, "regime_fit": r.regime_fit,
                           "conviction": r.conviction, "conviction_v2": r.conviction_v2, "q1": bool(r.qualifies), "q2": bool(r.qualifies_v2),
                           "best_v1": bool(r.best_idea), "next_v1": bool(r.next_up), "best_v2": bool(r.best_v2), "next_v2": bool(r.next_v2),
                           "tradable": bool(r.tradable), "payoff": r.payoff, "upside": r.upside, "risk_pct": r.risk_pct, "rv": r.rv,
                           "ev": r.ev, "ev_cons": r.ev_cons, "ev_on": bool(T.EV_TABLE), "dollar_vol": r.dollar_vol, **sim})
        # matched random controls for every book pick (same date, direction, volatility band, same stop/target in std units)
        pool = [t for t in P if t in DV and t in RV and len(px.get(t, [])) > 250 and at(DV[t], date) >= T.SCAN["min_dollar_vol"]
                and float(px[t]["Close"].iloc[-1]) >= 5]
        pool_rv = {t: at(RV[t], date) for t in pool}
        for r in df[(df.best_idea | df.next_up | df.best_v2 | df.next_v2)].itertuples():
            if pd.isna(r.rv) or not r.rv or pd.isna(r.risk_pct): continue
            band = T.vol_bucket(r.rv)
            cand = [t for t in pool if T.vol_bucket(pool_rv[t]) == band and t != r.ticker]
            if not cand: continue
            sd3 = r.rv * math.sqrt(63 / 252); zs = r.risk_pct / sd3; zt = (r.upside / sd3) if pd.notna(r.upside) else 2 * zs
            d = 1 if r.direction == "LONG" else -1
            for t in rng.choice(cand, size=min(RANDOM_REPS, len(cand)), replace=False):
                c0 = float(px[t]["Close"].iloc[-1]); s3 = pool_rv[t] * math.sqrt(63 / 252)
                st_, tg_ = c0 * (1 - d * zs * s3), c0 * (1 + d * zt * s3)
                sim = simulate2(P[t], date, d, "CONFIRMED", c0, st_, tg_, "Stocks" if t not in core_set else "Equities", at(DV[t], date))
                if sim.get("status") == "ok":
                    rnd.append({"date": asof, "of": r.ticker, "direction": r.direction, "best_v1": bool(r.best_idea), "next_v1": bool(r.next_up),
                                "best_v2": bool(r.best_v2), "next_v2": bool(r.next_v2), "net": sim["net"], "outcome": sim["outcome"]})
        meta.append({"date": asof, "regime": R["label"], "score": R["score"], "qualifying": int(df.qualifies.sum()),
                     "qualifying_v2": int(df.qualifies_v2.sum()), "best_v1": " ".join(df[df.best_idea].ticker), "best_v2": " ".join(b2),
                     "ev_table": bool(T.EV_TABLE)})
        if CHECKPOINT and n_d % 24 == 0:
            pd.DataFrame(trades).to_csv(CHECKPOINT, index=False)
        if n_d % 6 == 0 or n_d == len(dates):
            el = (time.time() - t0) / 60
            print(f"  {asof}: {n_d}/{len(dates)} months · {len(trades)} trades · regime {R['label']} · v1 best [{meta[-1]['best_v1']}] "
                  f"· v2 best [{meta[-1]['best_v2']}] · {el:.0f} min", flush=True)
    return pd.DataFrame(trades), pd.DataFrame(rnd), pd.DataFrame(meta)

# ------------------------------------------------------------------ statistics
def cluster_ci(x: pd.DataFrame, col="net", n=3000, seed=5):
    """Mean with a 95% interval that resamples whole months (trades in the same month are not independent)."""
    rng = np.random.default_rng(seed)
    cl = [g[col].dropna().to_numpy() for _, g in x.groupby("date")]
    cl = [c for c in cl if len(c)]
    if len(cl) < 5: return (float(x[col].mean()) if len(x) else np.nan, np.nan, np.nan, len(cl))
    est = np.array([np.concatenate([cl[i] for i in rng.integers(0, len(cl), len(cl))]).mean() for _ in range(n)])
    return float(x[col].mean()), float(np.quantile(est, .025)), float(np.quantile(est, .975)), len(cl)

def tstats(x: pd.DataFrame) -> dict:
    ok = x[x.status == "ok"] if "status" in x else x
    if ok.empty: return {"n": 0}
    m, lo, hi, nm = cluster_ci(ok)
    return {"n": int(len(ok)), "months": nm, "mean": m, "lo": lo, "hi": hi, "median": float(ok.net.median()),
            "hit": float((ok.net > 0).mean()), "target": float((ok.outcome == "target").mean()), "stop": float((ok.outcome == "stop").mean()),
            "top5_share": float(ok.net.nlargest(5).sum() / ok.net.sum()) if ok.net.sum() > 0 else None}

def monthly_ic(x: pd.DataFrame, col: str, min_n=10) -> dict:
    ics = []
    for _, g in x.groupby("date"):
        g = g[[col, "net"]].dropna()
        if len(g) >= min_n and g[col].nunique() > 1:
            ics.append(g[col].rank().corr(g.net.rank()))
    ics = np.array([i for i in ics if np.isfinite(i)])
    if len(ics) < 6: return {"months": int(len(ics))}
    return {"months": int(len(ics)), "mean_ic": float(ics.mean()), "t": float(ics.mean() / ics.std(ddof=1) * math.sqrt(len(ics))),
            "pos": float((ics > 0).mean())}

def book_portfolio(tr: pd.DataFrame, flag: str, v2: bool) -> pd.DataFrame:
    """Each pick risks 1% (v2: x regime multiplier) at its stop, notional capped (v2: also by the volatility budget);
    P&L booked in the month the trade closes; a ticker already open in the book is skipped."""
    x = tr[(tr[flag]) & (tr.status == "ok")].sort_values("date")
    open_until, rows = {}, []
    for r in x.itertuples():
        if open_until.get(r.ticker) and pd.Timestamp(r.date) < open_until[r.ticker]: continue
        open_until[r.ticker] = pd.Timestamp(r.exit_date)
        mult = T.REGIME_RISK.get(r.regime_fit, 1.0) if v2 else 1.0
        cap = T.TRADE["max_notional"]
        if v2 and r.rv and not pd.isna(r.rv): cap = min(cap, T.VOL_BUDGET / r.rv)
        notional = min(T.RISK_PER_IDEA * mult / max(r.risk_real, 1e-4), cap)
        rows.append({"month": pd.Timestamp(r.exit_date).to_period("M"), "pnl": notional * r.net, "ticker": r.ticker})
    if not rows: return pd.DataFrame(columns=["month", "pnl"])
    p = pd.DataFrame(rows).groupby("month").pnl.sum()
    full = pd.period_range(p.index.min(), p.index.max(), freq="M")
    return p.reindex(full, fill_value=0.0).rename("pnl").to_frame()

def port_stats(p: pd.DataFrame, start=None, end=None) -> dict:
    if p.empty: return {"months": 0}
    s = p.pnl
    if start: s = s[s.index >= pd.Period(start, "M")]
    if end: s = s[s.index < pd.Period(end, "M")]
    if len(s) < 6: return {"months": int(len(s))}
    cum = s.cumsum()
    return {"months": int(len(s)), "total": float(s.sum()), "per_year": float(s.mean() * 12), "vol": float(s.std() * math.sqrt(12)),
            "sharpe": float(s.mean() / s.std() * math.sqrt(12)) if s.std() > 0 else None,
            "max_dd": float((cum - cum.cummax()).min()), "pos_months": float((s > 0).mean())}

def sharpe_diff_ci(a: pd.DataFrame, b: pd.DataFrame, start=None, n=2000, block=6, seed=9):
    """Block bootstrap (6-month blocks) of the Sharpe difference a - b on the common months."""
    rng = np.random.default_rng(seed)
    j = pd.concat([a.pnl.rename("a"), b.pnl.rename("b")], axis=1).fillna(0.0)
    if start: j = j[j.index >= pd.Period(start, "M")]
    if len(j) < 24: return None
    A, B = j.a.to_numpy(), j.b.to_numpy(); N = len(j)
    sh = lambda v: v.mean() / v.std() * math.sqrt(12) if v.std() > 0 else 0.0
    out = []
    for _ in range(n):
        idx = np.concatenate([np.arange(s0, s0 + block) % N for s0 in rng.integers(0, N, N // block + 1)])[:N]
        out.append(sh(A[idx]) - sh(B[idx]))
    return {"diff": sh(A) - sh(B), "lo": float(np.quantile(out, .025)), "hi": float(np.quantile(out, .975))}

def liquidity_test(P_full: pd.DataFrame, P: dict) -> dict:
    """Does the regime's LEVEL or its 13-week CHANGE predict the next 3 months of SPY / QQQ? Monthly samples."""
    v = P_full["v2"].dropna()
    if v.empty: return {}
    ch = v - v.shift(13)
    out = {}
    for t in ("SPY", "QQQ"):
        if t not in P: continue
        c = P[t]["Close"].astype(float)
        rows = []
        for d in v.index:
            if d < pd.Timestamp("2006-01-01"): continue
            fut = c[c.index > d]
            if len(fut) < 64: continue
            rows.append({"date": d, "level": v.loc[d], "change": ch.loc[d], "fwd": float(fut.iloc[63] / fut.iloc[0] - 1)})
        x = pd.DataFrame(rows).dropna()
        x = x.groupby(x.date.dt.to_period("M")).last()                 # one observation a month
        res = {}
        for per, sub in (("all", x), ("2006-15", x[x.date < SPLIT]), ("2016+", x[x.date >= SPLIT])):
            res[per] = {k: float(sub[k].rank().corr(sub.fwd.rank())) for k in ("level", "change")} | {"n": int(len(sub))}
        q = pd.qcut(x.change, 5, labels=False, duplicates="drop")
        res["by_change_quintile"] = [float(v_) for v_ in x.groupby(q).fwd.mean().values]
        out[t] = res
    return out

# ------------------------------------------------------------------ report
def pct(x, d=1): return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:+.{d}%}"
def pc0(x): return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.0%}"
def num(x, d=2): return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:+.{d}f}"

def report2(tr, rnd, meta, liq, out_dir, data_dir, notes):
    os.makedirs(out_dir, exist_ok=True)
    tr.to_csv(os.path.join(out_dir, "trades.csv"), index=False); rnd.to_csv(os.path.join(out_dir, "random_controls.csv"), index=False)
    meta.to_csv(os.path.join(out_dir, "months.csv"), index=False)
    ok = tr[tr.status == "ok"].copy()
    ok["date"] = ok["date"].astype(str)
    oos = ok[ok.date >= SPLIT]
    groups = {"v1 best ideas": ok[ok.best_v1], "v2 best ideas": ok[ok.best_v2], "v1 next up (triggered)": ok[ok.next_v1],
              "v2 next up (triggered)": ok[ok.next_v2], "All qualifying (v1)": ok[ok.q1], "Qualifying, with the regime": ok[ok.q1 & (ok.regime_fit == "with")],
              "Qualifying, NEUTRAL regime": ok[ok.q1 & (ok.regime_fit == "neutral")], "Qualifying, against the regime": ok[ok.q1 & (ok.regime_fit == "against")]}
    rnd_g = {"Random, matched to v1 best": rnd[rnd.best_v1], "Random, matched to v2 best": rnd[rnd.best_v2]}
    S = {k: tstats(v) for k, v in groups.items()} | {k: tstats(v.assign(status="ok")) for k, v in rnd_g.items()}
    S_oos = {k: tstats(v[v.date >= SPLIT]) for k, v in groups.items()} | {k: tstats(v[v.date >= SPLIT].assign(status="ok")) for k, v in rnd_g.items()}
    by = lambda col, x=ok[ok.q1]: {str(k): tstats(v) for k, v in x.groupby(col)}
    ics = {"Conviction (v1)": monthly_ic(ok[ok.q1], "conviction"), "Conviction (v2, earnings capped)": monthly_ic(ok[ok.q2], "conviction_v2"),
           "Asymmetry (payoff ratio)": monthly_ic(ok[ok.q1], "payoff"),
           "Expected value (v2, walk-forward)": monthly_ic(ok[ok.q2 & ok.ev_on], "ev_cons"),
           "Volatility (lower = better?)": monthly_ic(ok[ok.q1].assign(negrv=-ok.rv), "negrv")}
    p1, p2 = book_portfolio(ok, "best_v1", False), book_portfolio(ok, "best_v2", True)
    P = {"v1 book": {"all": port_stats(p1), "2006-15": port_stats(p1, end=SPLIT), "2016+": port_stats(p1, start=SPLIT)},
         "v2 book": {"all": port_stats(p2), "2006-15": port_stats(p2, end=SPLIT), "2016+": port_stats(p2, start=SPLIT)}}
    sd = {"all": sharpe_diff_ci(p2, p1), "2016+": sharpe_diff_ci(p2, p1, start=SPLIT)}
    # verdict per the pre-registered rules (hypotheses.md)
    v2o, v1o = P["v2 book"]["2016+"], P["v1 book"]["2016+"]
    primary = bool(v2o.get("sharpe") is not None and v1o.get("sharpe") is not None and v2o["sharpe"] > v1o["sharpe"])
    b2, r2 = S_oos.get("v2 best ideas", {}), S_oos.get("Random, matched to v2 best", {})
    secondary = bool(b2.get("n") and r2.get("n") and b2["mean"] > r2["mean"] and (b2.get("lo") or -1) > 0)
    summary = {"computed": str(dt.date.today()), "overall": S, "out_of_sample_2016": S_oos, "by_regime_fit": by("regime_fit"),
               "by_state": by("state"), "by_direction": by("direction"), "by_class": by("asset_class"), "ic": ics, "portfolio": P,
               "sharpe_diff_v2_minus_v1": sd, "liquidity": liq, "verdict": {"H6_primary_v2_sharpe_gt_v1_2016plus": primary,
               "H6_secondary_v2_beats_matched_random_with_ci": secondary}, "notes": notes}
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=1, default=lambda o: None if o is None else float(o))
    # live outcome table, trained on everything that has finished
    done = ok[ok.outcome.isin(["target", "stop", "time"])]
    tbl = build_ev_table(done, pd.Timestamp(done.exit_date.max()) if len(done) else pd.Timestamp.today())
    if tbl:
        json.dump(tbl, open(os.path.join(data_dir, "ev_table.json"), "w"))
    # console
    print("\n================ MONTHLY BACKTEST SUMMARY (net of costs) ================")
    for k, s in S.items():
        if s.get("n"):
            print(f"{k:34s} n={s['n']:5d} mean {pct(s['mean'], 2)} [{pct(s['lo'], 2)}, {pct(s['hi'], 2)}] median {pct(s['median'])} hit {pc0(s['hit'])} target {pc0(s['target'])} stop {pc0(s['stop'])}")
    print("-- out of sample (2016+):")
    for k, s in S_oos.items():
        if s.get("n"): print(f"   {k:31s} n={s['n']:5d} mean {pct(s['mean'], 2)} [{pct(s['lo'], 2)}, {pct(s['hi'], 2)}]")
    print("-- monthly rank IC: " + " | ".join(f"{k}: {num(v.get('mean_ic'), 3)} t={num(v.get('t'), 1)} ({v['months']}m)" for k, v in ics.items()))
    for k, v in P.items():
        print(f"-- {k}: " + " | ".join(f"{per}: Sharpe {num(s.get('sharpe'))} {pct(s.get('per_year'))}/yr maxDD {pct(s.get('max_dd'))}" for per, s in v.items()))
    print(f"-- Sharpe v2 - v1: all {sd['all']} · 2016+ {sd['2016+']}")
    print(f"-- liquidity level vs change: {json.dumps({t: {p: v for p, v in r.items() if p != 'by_change_quintile'} for t, r in liq.items()})}")
    print(f"-- VERDICT primary (v2 Sharpe > v1, 2016+): {primary} · secondary (v2 beats matched random, CI > 0): {secondary}")
    # html
    def trow(k, s):
        if not s.get("n"): return f"<tr><td>{T.esc(k)}</td><td colspan='7' class='mut'>no trades</td></tr>"
        return (f"<tr><td>{T.esc(k)}</td><td class='n'>{s['n']}</td><td class='n'><b>{pct(s['mean'], 2)}</b></td>"
                f"<td class='n mut'>{pct(s['lo'], 1)} to {pct(s['hi'], 1)}</td><td class='n'>{pct(s['median'])}</td><td class='n'>{pc0(s['hit'])}</td>"
                f"<td class='n'>{pc0(s['target'])} / {pc0(s['stop'])}</td><td class='n'>{pc0(s.get('top5_share'))}</td></tr>")
    head = ("<tr class='hd'><th></th><th class='n'>Trades</th><th class='n'>Avg net</th><th class='n'>95% range (by month)</th><th class='n'>Median</th>"
            "<th class='n'>Hit</th><th class='n'>Target / stop</th><th class='n'>Top-5 share</th></tr>")
    tbl_ = lambda d_: "<table class='mon'>" + head + "".join(trow(k, v) for k, v in d_.items()) + "</table>"
    prow = lambda k, s: (f"<tr><td>{k}</td><td class='n'>{s.get('months', 0)}</td><td class='n'><b>{num(s.get('sharpe'))}</b></td><td class='n'>{pct(s.get('per_year'))}</td>"
                         f"<td class='n'>{pct(s.get('vol'))}</td><td class='n'>{pct(s.get('max_dd'))}</td><td class='n'>{pc0(s.get('pos_months'))}</td></tr>")
    port_html = ("<table class='mon'><tr class='hd'><th></th><th class='n'>Months</th><th class='n'>Sharpe</th><th class='n'>Return / yr</th><th class='n'>Vol</th>"
                 "<th class='n'>Max drawdown</th><th class='n'>Up months</th></tr>"
                 + "".join(prow(f"{b} · {per}", s) for b, v in P.items() for per, s in v.items()) + "</table>")
    ic_html = ("<table class='mon'><tr class='hd'><th>Signal</th><th class='n'>Months</th><th class='n'>Avg rank IC</th><th class='n'>t-stat</th><th class='n'>Positive months</th></tr>"
               + "".join(f"<tr><td>{T.esc(k)}</td><td class='n'>{v['months']}</td><td class='n'><b>{num(v.get('mean_ic'), 3)}</b></td><td class='n'>{num(v.get('t'), 1)}</td>"
                         f"<td class='n'>{pc0(v.get('pos'))}</td></tr>" for k, v in ics.items()) + "</table>")
    liq_html = "".join(f"<p><b>{t}</b>: " + " · ".join(f"{p} level {num(r[p]['level'], 2)} vs change {num(r[p]['change'], 2)} ({r[p]['n']} months)"
                                                     for p in ("all", "2006-15", "2016+") if p in r)
                       + f"<br><span class='mut'>3-month {t} return by 13-week-change quintile (most deteriorating → most improving): "
                       + " · ".join(pct(v_) for v_ in r.get("by_change_quintile", [])) + "</span></p>" for t, r in liq.items())
    sdtxt = " · ".join(f"{per}: {num(v['diff'])} (95% range {num(v['lo'])} to {num(v['hi'])})" for per, v in sd.items() if v)
    verdict = (f"<div class='card' style='border-left:3px solid {'#3ecf8e' if primary and secondary else '#f5c451' if primary else '#ff6b6b'}'>"
               f"<p style='margin:0'><b>Pre-registered verdict.</b> Primary test, v2 book Sharpe above v1 in 2016+: <b>{'PASS' if primary else 'FAIL'}</b>. "
               f"Secondary test, v2 best ideas beat matched random picks with the 95% range above zero (2016+): <b>{'PASS' if secondary else 'FAIL'}</b>.</p></div>")
    page = (f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>Trade Ideas · monthly backtest</title><style>{T.CSS}</style></head><body><div class='wrap'>"
            f"<h1>Monthly backtest · v1 vs v2 rules</h1><p class='mut'>Ideas rebuilt at every month-end since 2006 with only the data available that day. "
            f"Entry at the next open; stops and targets on daily highs/lows (gaps fill at the open, same-day stop+target counts as stop); costs and short borrow "
            f"deducted. Computed {dt.date.today()}. Rules for judging were written down before the run: <a href='hypotheses.md'>hypotheses.md</a>. "
            f"The old year-end test: <a href='yearend/'>here</a>.</p>{verdict}"
            f"<h2>Book performance (each pick risks 1% at its stop)</h2>{port_html}<p class='mut'>Sharpe difference v2 − v1: {sdtxt}. "
            "P&amp;L is booked in the month a trade closes (an approximation; no daily mark-to-market).</p>"
            f"<h2>Trades, whole period</h2>{tbl_(S)}<h2>Trades, 2016 onward (the out-of-sample era for the outcome table)</h2>{tbl_(S_oos)}"
            "<p class='mut'>95% range resamples whole months, because trades opened in the same month are not independent. "
            "Random controls: same date, direction and volatility band, same stop and target distance in standard deviations.</p>"
            f"<h2>Does each signal rank trades? (monthly rank correlation with net return)</h2>{ic_html}"
            "<p class='mut'>A real signal should show a positive average and a t-stat above about 2.</p>"
            f"<h2>By regime fit</h2>{tbl_(summary['by_regime_fit'])}<h2>By timing state</h2>{tbl_(summary['by_state'])}"
            f"<h2>Long vs short</h2>{tbl_(summary['by_direction'])}<h2>By asset class</h2>{tbl_(summary['by_class'])}"
            f"<h2>Liquidity: level or direction of travel?</h2>{liq_html}<p class='mut'>Rank correlation of the v2 score (level) and its 13-week change "
            "with the next 3 months' return, one reading a month.</p>"
            "<h2>Read before trusting this</h2><ul class='pl'>" + "".join(f"<li>{T.esc(n_)}</li>" for n_ in notes) + "</ul>"
            "<p class='mut'>Files: trades.csv, random_controls.csv, months.csv, summary.json; the live outcome table is docs/data/ev_table.json.</p></div></body></html>")
    open(os.path.join(out_dir, "index.html"), "w").write(page)
    print(f"Report: {os.path.join(out_dir, 'index.html')}")

NOTES2 = [
    "Point-in-time: prices to the signal day; FRED shifted by its publication lag (final revised values, not first releases); SEC filings filed by then; CFTC reports released by then.",
    "Left out (can't be rebuilt honestly): analyst revisions and targets, forward P/E (so peer valuation), short interest, Finnhub ratings, insider buying.",
    "Universe = today's listings plus the core list: delisted companies are missing (survivorship bias, flatters longs). Today's sector labels.",
    "Execution: next open; daily-bar stops and targets (gap = open price; stop assumed first if both touched); costs 0.1-0.6% round trip by liquidity, 0.06% for ETFs/futures/FX, 1%/yr borrow on stock shorts.",
    "The v2 outcome table only uses trades that had finished before each date (walk-forward), and switches on after 300 finished trades.",
    "Rules were frozen before this run (branch v1-frozen; v2 as written in hypotheses.md). Nothing was tuned on these results.",
    "Book P&L is booked when trades close; overlapping positions in the same ticker are skipped.",
    "Regime model v2 every month (chosen with the full-history regime backtest: mild hindsight).",
]

HYPOTHESES = """# Pre-registered hypotheses (written before the monthly backtest ran)

Frozen code: branch `v1-frozen` (v1 rules). v2 rules as implemented in trade_ideas.py (RULES=v2), described on the
report's Rules tab (7b). Out-of-sample era for anything that learns from past trades: 2016-01 onward. Nothing below
is changed after seeing results.

H1  Regime fit: qualifying trades WITH the regime beat those AGAINST it (net, month-clustered 95% range of the
    difference excludes zero), and the sign holds in 2016+.
H2  Liquidity direction of travel: the 13-week change of the v2 score has a higher rank correlation with the next
    3 months of SPY and QQQ than the level, in the full period and in 2016+.
H3  Timing: CONFIRMED beats FRESH (net mean), in the full period and in 2016+.
H4  Conviction: average monthly rank IC of conviction with net trade return > 0 with t > 2.
H5  Expected value: average monthly rank IC of the walk-forward EV (after safety margin) > 0 with t > 2 (2016+).
H6  Books (PRIMARY): v2 book Sharpe > v1 book Sharpe in 2016+.
    SECONDARY: v2 best ideas beat random picks matched on date, direction and volatility band, and the
    month-clustered 95% range of the v2 best-idea mean is above zero (2016+).
Decision: adopt v2 for the live report only if H6 primary passes. Keep the "not validated" banner unless H6
secondary passes too. Report every hypothesis, pass or fail.
"""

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
    ap.add_argument("--out", default="docs"); ap.add_argument("--start", default="2006-01-01")
    ap.add_argument("--demo", action="store_true"); ap.add_argument("--no-scan", action="store_true")
    ap.add_argument("--cache", default=".bt_cache", help="folder for the SEC / profile caches (kept between GitHub runs)")
    ap.add_argument("--max-months", type=int, default=0, help="for testing: only the last N months")
    a = ap.parse_args()
    out_dir = os.path.join(a.out, "backtest"); os.makedirs(out_dir, exist_ok=True)
    data_dir = os.path.dirname(T.dpath(a.out, "x"))
    cache = a.cache; os.makedirs(cache, exist_ok=True)
    open(os.path.join(out_dir, "hypotheses.md"), "w").write(HYPOTHESES)
    global CHECKPOINT
    CHECKPOINT = os.path.join(out_dir, "partial_trades.csv")
    T.raise_open_file_limit()
    sec_fetch = prof_fetch = None
    if a.demo:
        P, M, SEC, PROF, names = demo_data(); COT = pd.DataFrame()
        for t, d in P.items():                       # demo: give the bars some intraday range
            P[t] = d.assign(High=d.Close * 1.01, Low=d.Close * 0.99, Open=d.Close.shift(1).fillna(d.Close))
        dates = month_ends(P, str((P["SPY"].index[0] + pd.Timedelta(days=400)).date()))
    else:
        core = sorted({u[0] for u in T.UNIVERSE} | set(T.BENCHMARKS) | set(T.PROXY_TICKERS) | set(T.sector_tickers()) | {"DX-Y.NYB"})
        print("FRED macro history ...", flush=True)
        M = T.load_macro_live("1999-01-01")
        print(f"Prices since {START_DATA} for the core list ({len(core)}) ...", flush=True)
        P = download_max(core, cache, batch=20)
        names = {}
        if not a.no_scan:
            names = T.load_us_listings(a.out)
            todo = [t for t in names if t not in P]
            print(f"Prices since {START_DATA} for {len(todo)} listed stocks ...", flush=True)
            P.update(download_max(todo, cache, batch=40))
        dates = month_ends(P, a.start)
        sec_path = os.path.join(cache, "sec_compact.json.gz")
        SEC = sec_compact([u[0] for u in T.UNIVERSE if u[3] == "stock" and T.is_us_stock(u[0])], sec_path)
        prof_path = os.path.join(cache, "bt_profiles.json")
        PROF = load_profiles([u[0] for u in T.UNIVERSE if u[3] == "stock"], prof_path)
        tried = set()
        def sec_fetch(ts):
            ts = [t for t in ts if t not in tried and T.is_us_stock(t)]
            if not ts: return
            tried.update(ts); SEC.update(_sec_more(ts))
        def _sec_more(ts):
            got = sec_compact(ts, None)
            allc = dict(SEC); allc.update(got); _save_gz(allc, sec_path)
            return got
        def prof_fetch(ts):
            ts = [t for t in ts if t not in PROF]
            if ts: PROF.update(load_profiles(sorted(set(ts) | set(PROF)), prof_path))
        print("CFTC positioning history ...", flush=True)
        COT = load_cot_history(int(a.start[:4]) - 3)
    if a.max_months: dates = dates[-a.max_months:]
    MACRO_L = {k: lagged(v, k) for k, v in M.items() if isinstance(v, pd.Series)}
    Mw = dict(M)
    if "DX-Y.NYB" in P: Mw["dxy"] = P["DX-Y.NYB"]["Close"].astype(float)
    P_full = T.regime_panel(Mw)
    print("Volume / volatility series ...", flush=True)
    DV, RV = precompute(P)
    print(f"{len(dates)} month-ends: {dates[0].date()} to {dates[-1].date()}", flush=True)
    tr, rnd, meta = run2(P, MACRO_L, P_full, SEC, PROF, COT, names, dates, DV, RV, sec_fetch, prof_fetch, scan=not a.no_scan)
    if tr.empty:
        sys.exit("No qualifying ideas in any month - nothing to report.")
    liq = liquidity_test(P_full, P)
    report2(tr, rnd, meta, liq, out_dir, data_dir, NOTES2)

if __name__ == "__main__":
    main()
