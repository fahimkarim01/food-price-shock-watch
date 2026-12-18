"""Is the 'catch-up' (mean reversion) signal just transient price noise at month t?
Re-score the baselines against a target that EXCLUDES month t: log p(t+3) - log p(t+1)."""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
from fpsw.data import load_rtfp, market_table
from fpsw.validate_raw import load_raw, match_markets, raw_panel
from fpsw.when_where import where_panel

markets, _ = load_rtfp(); mt = market_table(markets)
panel = pd.read_pickle(ROOT / "results" / "panel.pkl")
w = where_panel(panel, mt)
g = w.sort_values(["commodity", "market_id", "date"]).groupby(["commodity", "market_id"])
w["gap_fwd"] = w["fwd"] - g["r1"].shift(-1)             # log p(t+3) - log p(t+1)
w["gap_rel"] = w["gap_fwd"] - w.groupby(["commodity", "date"])["gap_fwd"].transform("mean")
w = w.dropna(subset=["gap_rel"])
def mean_sp(df, score, target):
    s = df.groupby(["commodity", "date"]).apply(lambda x: x[target].rank().corr(x[score].rank()), include_groups=False)
    m = s.groupby(level="date").mean(); return float(m.mean()), int(len(m))
w["neg_rr3"] = -w["rr3"]
w["neg_rr1"] = -w["rr1"]
w["neg_rdev12"] = -w["rdev12"]
out = {}
for t in ["rel_fwd", "gap_rel"]:
    out[t] = {k: mean_sp(w, k, t)[0] for k in ["neg_rr3", "neg_rr1", "neg_rdev12"]}
print("RTFP full panel, mean within-month Spearman of catch-up score vs target"); print(pd.DataFrame(out).round(3))

# raw observed-only version: need raw obs at t, t+1, t+3
raw = load_raw(); mm = match_markets(raw, mt); rp = raw_panel(raw, mm); o = rp[rp.observed]
def shifted(k):
    x = o.rename(columns={"raw_price": f"p{k}"})[["market_id", "commodity", "date", f"p{k}"]].copy()
    x["date"] = x["date"] - pd.DateOffset(months=k); return x
f = o.rename(columns={"raw_price": "p0"})[["market_id", "commodity", "date", "p0"]].merge(shifted(1), on=["market_id", "commodity", "date"]).merge(shifted(3), on=["market_id", "commodity", "date"])
f["raw_gap"] = np.log(f.p3 / f.p1); f["raw_full"] = np.log(f.p3 / f.p0)
for c in ["raw_gap", "raw_full"]:
    f[c + "_rel"] = f[c] - f.groupby(["commodity", "date"])[c].transform("mean")
f["n"] = f.groupby(["commodity", "date"])["raw_gap"].transform("size"); f = f[f.n >= 12]
m = f.merge(w[["market_id", "commodity", "date", "neg_rr3"]], on=["market_id", "commodity", "date"])
res = {}
for t in ["raw_full_rel", "raw_gap_rel"]:
    s = m.groupby(["commodity", "date"]).apply(lambda x: x[t].rank().corr(x["neg_rr3"].rank()), include_groups=False)
    mm_ = s.groupby(level="date").mean(); res[t] = (round(float(mm_.mean()), 3), int(len(mm_)), int(len(m)))
print("\nRaw observed-only, catch-up score (-rr3) vs target (mean Spearman, months, rows):", res)
json.dump(dict(rtfp=out, raw=res), open(ROOT / "results" / "noise_check.json", "w"), indent=1)
