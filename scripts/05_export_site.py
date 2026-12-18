"""Train final models on all labelled data, score the latest month, and write site/data/data.json."""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
from lightgbm import LGBMRegressor
from fpsw.data import COMMODITIES, LABELS, UNITS, load_rtfp, load_external, market_table, pivot_prices, RAW
from fpsw.when_where import national_panel, WHEN_SETS, _logit, where_panel
from fpsw.validate_raw import load_raw, match_markets, raw_panel
from fpsw.backtest import calibration_table

markets, nat_rows = load_rtfp(); ext = load_external(); mt = market_table(markets)
panel = pd.read_pickle(ROOT / "results" / "panel.pkl")
last = markets["date"].max()
print("last RTFP month", last.date())

# ---------------- WHEN: national probability now + history
nat = national_panel(markets, ext)
lab = nat[nat.y.notna()]
cols = WHEN_SETS["momentum"]
now_rows = nat[nat.date == last]
p_now = {}
for com in COMMODITIES:
    te = now_rows[now_rows.commodity == com]
    p_now[com] = float(_logit(lab, te, cols)[0])
oof = pd.read_pickle(ROOT / "results" / "when_oof.pkl")
cal = calibration_table(oof.y.to_numpy(), oof["s_momentum"].to_numpy(), bins=5)
history = {}
for com in COMMODITIES:
    price = np.exp(np.log(pivot_prices(markets, com)).mean(axis=1))       # geometric mean across markets
    o = oof[oof.commodity == com].set_index("date")
    history[com] = dict(
        dates=[d.strftime("%Y-%m") for d in price.index],
        price=[round(float(v), 2) for v in price.values],
        risk=[None if d not in o.index else round(float(o.loc[d, "s_momentum"]), 3) for d in price.index],
        spike=[None if d not in o.index else int(o.loc[d, "y"]) for d in price.index],
    )

# ---------------- WHERE: market scores now
w_tr = where_panel(panel, mt)
w_now = where_panel(panel, mt, require_fwd=False)
w_now = w_now[w_now.date == last].copy()
feats = ["rr1", "rr3", "rr6", "rdev12", "vol6", "m_sin", "m_cos"]
X = lambda d: pd.concat([d[feats], pd.get_dummies(d["commodity"]).reindex(columns=COMMODITIES, fill_value=0).astype(float)], axis=1)
m = LGBMRegressor(n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=200, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8, reg_lambda=10, random_state=7, n_jobs=4, verbose=-1).fit(X(w_tr), w_tr["rel_fwd"])
w_now["score"] = m.predict(X(w_now))
latest_price = markets[markets.date == last].set_index(["market_id", "commodity"])["price"]
mk = []
for _, r in mt.iterrows():
    d = dict(id=int(r.market_id), name=r.market, adm1=r.adm1, lat=round(float(r.lat), 3), lon=round(float(r.lon), 3), score={}, price={})
    for com in COMMODITIES:
        row = w_now[(w_now.market_id == r.market_id) & (w_now.commodity == com)]
        if len(row):
            d["score"][com] = round(float(row["score"].iloc[0]) * 100, 2)         # log-points (~%) vs national, next 3 months
        if (r.market_id, com) in latest_price.index:
            d["price"][com] = round(float(latest_price[(r.market_id, com)]), 1)
    mk.append(d)

# ---------------- live check vs raw WFP after the RTFP cut-off
raw = load_raw(); mm = match_markets(raw, mt); rp = raw_panel(raw, mm); o = rp[rp.observed]
t0, t1 = last, last + pd.DateOffset(months=3)
a = o[o.date == t0].rename(columns={"raw_price": "p0"})[["market_id", "commodity", "p0"]]
b = o[o.date == t1].rename(columns={"raw_price": "p1"})[["market_id", "commodity", "p1"]]
lc = a.merge(b, on=["market_id", "commodity"])
lc["fwd"] = np.log(lc.p1 / lc.p0)
live = dict(origin=t0.strftime("%Y-%m"), target=t1.strftime("%Y-%m"), per_commodity={})
sc = w_now[["market_id", "commodity", "score"]]
lc = lc.merge(sc, on=["market_id", "commodity"])
for com in COMMODITIES:
    g = lc[lc.commodity == com]
    if len(g) >= 5:
        rel = g.fwd - g.fwd.mean()
        live["per_commodity"][com] = dict(n=int(len(g)), national_change_pct=round(float(np.expm1(g.fwd.mean()) * 100), 1),
                                          spearman=round(float(rel.rank().corr(g.score.rank())), 3))
    else:
        live["per_commodity"][com] = dict(n=int(len(g)))
print("live check", live)

# ---------------- evaluation tables for the site
def load(name): return json.load(open(ROOT / "results" / name))
summary = pd.read_csv(ROOT / "results" / "backtest_summary.csv").round(4).to_dict("records")
gj = json.load(open(RAW / "bgd_adm1.geojson"))
def rings(f):
    polys = [f["geometry"]["coordinates"]] if f["geometry"]["type"] == "Polygon" else f["geometry"]["coordinates"]
    return [[[round(x, 3), round(y, 3)] for x, y in poly[0]] for poly in polys]
outline = [dict(name=f["properties"]["shapeName"], polys=rings(f)) for f in gj["features"]]

out = dict(
    meta=dict(data_through=last.strftime("%Y-%m"), horizon_months=3, threshold_pct=10,
              built=pd.Timestamp.today().strftime("%Y-%m-%d"), n_markets=int(mt.shape[0]),
              commodities={c: dict(label=LABELS[c], unit=UNITS[c]) for c in COMMODITIES}),
    national=dict(prob_now=p_now, calibration=cal.round(3).to_dict("records"), history=history),
    markets=mk, live_check=live,
    eval=dict(when=load("when.json"), where=load("where.json"), raw_check=load("raw_check.json"),
              noise=load("noise_check.json"), pooled=summary, waves=load("wave_stats.json")),
    outline=outline,
)
(ROOT / "docs" / "data").mkdir(parents=True, exist_ok=True)
txt = json.dumps(out, separators=(",", ":"))
(ROOT / "docs" / "data" / "data.json").write_text(txt, encoding="utf8")
(ROOT / "docs" / "data" / "data.js").write_text("window.FPSW=" + txt + ";", encoding="utf8")  # works from file:// too
print("wrote", (ROOT / "docs" / "data" / "data.json").stat().st_size // 1024, "KB; national prob now:", {k: round(v, 3) for k, v in p_now.items()})
