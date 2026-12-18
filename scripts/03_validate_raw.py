import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
from fpsw.data import load_rtfp, market_table
from fpsw.validate_raw import *
from fpsw.when_where import where_panel, run_where, boot_mean_diff

markets, _ = load_rtfp(); mt = market_table(markets)
raw = load_raw(); mm = match_markets(raw, mt)
print("raw markets", raw.market.nunique(), "matched to RTFP markets within 5km:", len(mm), "median km", mm.km.median().round(2))
rp = raw_panel(raw, mm)
print("raw market-commodity-months", len(rp), "observed (actual):", int(rp.observed.sum()), "| aggregate-flag:", int((~rp.observed).sum()))
cons = consistency(markets, rp); print(cons.round(3).to_string(index=False))

panel = pd.read_pickle(ROOT / "results" / "panel.pkl")
w = where_panel(panel, mt); woof, _ = run_where(w)
res = observed_only_where(woof, rp)
pm, n = res
print("\nobserved-only 'where' check: matched rows", n, "| months", pm.index.get_level_values('date').nunique(), "| first/last", pm.index.get_level_values('date').min().date(), pm.index.get_level_values('date').max().date())
tab = pm.groupby(level="date").mean().agg(["mean", "std", "count"]).T; print(tab.round(3))
cmp = [boot_mean_diff(pm, a, b, block=2) for a, b in [("lgbm_own","mean_reversion"),("lgbm_own+neighbours","lgbm_own"),("mean_reversion","neighbours")]]
print(pd.DataFrame(cmp).round(3).to_string(index=False))
json.dump(dict(consistency=cons.to_dict("records"), n_rows=int(n), months=int(pm.index.get_level_values('date').nunique()),
               table=tab.reset_index().rename(columns={"index": "model"}).to_dict("records"), compare=cmp),
          open(ROOT / "results" / "raw_check.json", "w"), indent=1)
