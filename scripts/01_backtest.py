import sys, json, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import pandas as pd
from fpsw.data import load_rtfp, load_external
from fpsw.features import build_panel
from fpsw.backtest import run_backtest, summarize, block_bootstrap_ap_diff, MODEL_ORDER

t0 = time.time()
markets, national = load_rtfp()
panel = build_panel(markets, ext=load_external())
panel.to_pickle(ROOT / "results" / "panel.pkl")
print("panel", panel.shape, "labelled", panel.y.notna().sum(), "base rate", round(panel.y.mean(), 3), f"{time.time()-t0:.0f}s")
oof = run_backtest(panel)
oof.to_pickle(ROOT / "results" / "oof.pkl")
print("oof", oof.shape, oof.date.min().date(), oof.date.max().date(), f"{time.time()-t0:.0f}s")
s = summarize(oof); print(s.round(3).to_string(index=False))
s.to_csv(ROOT / "results" / "backtest_summary.csv", index=False)
