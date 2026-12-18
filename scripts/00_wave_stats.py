"""How much of 'which series spike' is simply 'which month is it' (a national wave)?"""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import pandas as pd
p = pd.read_pickle(ROOT / "results" / "panel.pkl"); p = p[p.y.notna() & (p.date >= "2014-01-01")]
f = p.groupby(["commodity", "date"]).y.mean().rename("frac").reset_index()
q = p.merge(f, on=["commodity", "date"]); spk = q[q.y == 1]
out = {
    "spike_obs_in_waves_ge50": round(float((spk.frac >= 0.5).mean()), 3),
    "spike_obs_in_waves_ge80": round(float((spk.frac >= 0.8).mean()), 3),
    "variance_explained_by_commodity_month": round(float(1 - (q.y - q.frac).var() / q.y.var()), 3),
    "commodity_months": int(len(f)),
}
json.dump(out, open(ROOT / "results" / "wave_stats.json", "w"), indent=1); print(out)
