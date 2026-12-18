import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc
from fpsw.data import load_rtfp, load_external, market_table
from fpsw.when_where import *

markets, _ = load_rtfp(); ext = load_external(); mt = market_table(markets)
panel = pd.read_pickle(ROOT / "results" / "panel.pkl")

nat = national_panel(markets, ext)
print("WHEN national panel", nat.shape, "labelled", nat.y.notna().sum(), "base rate", nat.y.mean().round(3), "by commodity", nat.groupby("commodity").y.mean().round(3).to_dict())
oof = run_when(nat)
oof.to_pickle(ROOT / "results" / "when_oof.pkl")
y = oof.y.to_numpy(); rows = []
for s in [c for c in oof if c.startswith("s_")]:
    rows.append(dict(model=s[2:], ap=ap(y, oof[s]), auc=auc(y, oof[s]), lift=ap(y, oof[s]) / y.mean()))
when = pd.DataFrame(rows); print("n", len(oof), "base", y.mean().round(3)); print(when.round(3).to_string(index=False))
cmp = [boot_ap_diff(oof, "s_" + a, "s_" + b) for a, b in [("momentum+fx","momentum"),("momentum+global","momentum"),("momentum+fx+global","momentum"),("all","momentum"),("momentum","persistence")]]
print(pd.DataFrame(cmp).round(3).to_string(index=False))
json.dump(dict(table=when.to_dict("records"), compare=cmp, n=len(oof), base_rate=float(y.mean())), open(ROOT / "results" / "when.json", "w"), indent=1)

w = where_panel(panel, mt)
woof, per_month = run_where(w)
per_month.to_pickle(ROOT / "results" / "where_per_month.pkl")
print("\nWHERE rows", len(woof), "months", per_month.index.get_level_values("date").nunique())
tab = per_month.groupby(level="date").mean().agg(["mean", "std", "count"]).T
print(tab.round(3))
cmpw = [boot_mean_diff(per_month, a, b) for a, b in [("lgbm_own","mean_reversion"),("lgbm_own+neighbours","lgbm_own"),("lgbm_geo","lgbm_own+neighbours"),("neighbours","momentum")]]
print(pd.DataFrame(cmpw).round(3).to_string(index=False))
json.dump(dict(table=tab.reset_index().rename(columns={"index":"model"}).to_dict("records"), compare=cmpw), open(ROOT / "results" / "where.json", "w"), indent=1)
