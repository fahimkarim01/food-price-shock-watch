"""Two separable questions.

WHEN  - will the *national* price of a staple rise >= 10% within 3 months?  (macro; global prices & FX are the drivers)
WHERE - given the month, which markets will deviate up/down from the national change? (cross-sectional)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import COMMODITIES, pivot_prices
from .features import HORIZON, THRESH, external_features

MAP_GLOBAL = {"rice": "g_rice", "wheat_flour": "g_wheat", "oil": "g_palm", "lentils": None}


# ----------------------------------------------------------------------------- WHEN
def national_panel(markets: pd.DataFrame, ext: pd.DataFrame) -> pd.DataFrame:
    ef = external_features(ext)
    frames = {}
    for com in COMMODITIES:
        L = np.log(pivot_prices(markets, com)).mean(axis=1)  # national log index
        frames[com] = L
    rows = []
    r3_all = pd.DataFrame({c: frames[c].diff(3) for c in COMMODITIES})
    for com in COMMODITIES:
        L = frames[com]
        d = pd.DataFrame({
            "m1": L.diff(1), "m3": L.diff(3), "m6": L.diff(6), "m12": L.diff(12),
            "dev12": L - L.rolling(12).mean(),
            "x3": r3_all.drop(columns=com).mean(axis=1),
            "fwd": L.shift(-HORIZON) - L,
        })
        g = MAP_GLOBAL[com]
        d["gm3"] = ef[f"{g}3"] if g and f"{g}3" in ef else (ef["g_palm3"] if g == "g_palm" else np.nan)
        d["gm6"] = ef["g_palm6"] if g == "g_palm" else (ef["g_wheat6"] if g == "g_wheat" else np.nan)
        d["gm_missing"] = d["gm3"].isna().astype(float)
        d["gm3"] = d["gm3"].fillna(0.0)
        d["gm6"] = d["gm6"].fillna(0.0)
        d["fx3"], d["fx6"] = ef["fx3"], ef["fx6"]
        d["commodity"] = com
        d["y"] = np.where(d["fwd"].notna(), (d["fwd"] >= np.log1p(THRESH)).astype(float), np.nan)
        d["label_end"] = d.index + pd.DateOffset(months=HORIZON)
        rows.append(d.reset_index(names="date"))
    out = pd.concat(rows, ignore_index=True)
    return out.dropna(subset=["m12", "dev12", "x3", "fx6"])


WHEN_SETS = {
    "momentum": ["m1", "m3", "m6"],
    "momentum+fx": ["m1", "m3", "m6", "fx3", "fx6"],
    "momentum+global": ["m1", "m3", "m6", "gm3", "gm6", "gm_missing"],
    "momentum+fx+global": ["m1", "m3", "m6", "fx3", "fx6", "gm3", "gm6", "gm_missing"],
    "all": ["m1", "m3", "m6", "m12", "dev12", "x3", "fx3", "fx6", "gm3", "gm6", "gm_missing"],
}


def _logit(train, test, cols):
    def X(df):
        x = df[cols].copy()
        for c in COMMODITIES:
            x[f"is_{c}"] = (df["commodity"] == c).astype(float)
        return x
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))
    m.fit(X(train), train["y"].astype(int))
    return m.predict_proba(X(test))[:, 1]


def run_when(nat: pd.DataFrame, first=2014, last=2026) -> pd.DataFrame:
    lab = nat[nat["y"].notna()]
    out = []
    for yr in range(first, last + 1):
        tr = lab[lab["label_end"] <= pd.Timestamp(yr, 1, 1)]
        te = lab[lab["date"].dt.year == yr]
        if len(te) == 0 or tr["y"].sum() < 15:
            continue
        r = te[["date", "commodity", "y", "m3"]].copy()
        r["year"] = yr
        r["s_persistence"] = te["m3"].to_numpy()
        for name, cols in WHEN_SETS.items():
            r[f"s_{name}"] = _logit(tr, te, cols)
        out.append(r)
    return pd.concat(out, ignore_index=True)


def boot_ap_diff(oof: pd.DataFrame, a: str, b: str, n_boot=1000, seed=3, block: int = 3) -> dict:
    """Paired moving-block bootstrap over months (block of `block` consecutive months)."""
    rng = np.random.default_rng(seed)
    dates = np.array(sorted(oof["date"].unique()))
    idx = {d: oof.index[oof["date"] == d].to_numpy() for d in dates}
    y, sa, sb = oof["y"].to_numpy(), oof[a].to_numpy(), oof[b].to_numpy()
    n = len(dates)
    diffs = []
    for _ in range(n_boot):
        starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
        pick = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        ii = np.concatenate([idx[dates[j]] for j in pick])
        if y[ii].sum() == 0:
            continue
        diffs.append(average_precision_score(y[ii], sa[ii]) - average_precision_score(y[ii], sb[ii]))
    d = np.array(diffs)
    return dict(a=a[2:], b=b[2:], diff=float(average_precision_score(y, sa) - average_precision_score(y, sb)),
                lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)), p_better=float((d > 0).mean()))


# ----------------------------------------------------------------------------- WHERE
WHERE_FEATS = ["rr1", "rr3", "rr6", "rdev12", "rb3", "rel3", "vol6", "dist_dhaka", "lat", "lon", "m_sin", "m_cos"]


def where_panel(panel: pd.DataFrame, mt: pd.DataFrame, require_fwd: bool = True) -> pd.DataFrame:
    df = panel.dropna(subset=["r12", "b3", "n6"] + (["fwd"] if require_fwd else [])).copy()
    key = ["commodity", "date"]
    df["rel_fwd"] = df["fwd"] - df.groupby(key)["fwd"].transform("mean")
    df["rr1"], df["rr3"], df["rr6"] = df["r1"] - df["n1"], df["r3"] - df["n3"], df["r6"] - df["n6"]
    df["rdev12"] = df["dev12"] - df.groupby(key)["dev12"].transform("mean")
    df["rb3"] = df["b3"] - df["n3"]
    dh = mt.loc[mt["market"].str.contains("Dhaka", case=False)].iloc[0]
    from .data import haversine_km
    mt = mt.assign(dist_dhaka=haversine_km(mt["lat"], mt["lon"], dh["lat"], dh["lon"]))
    df = df.merge(mt[["market_id", "lat", "lon", "dist_dhaka"]], on="market_id", how="left")
    df["label_end"] = df["date"] + pd.DateOffset(months=HORIZON)
    return df


def _month_spearman(df: pd.DataFrame, score: str) -> pd.Series:
    def f(g):
        return g["rel_fwd"].rank().corr(g[score].rank()) if g[score].nunique() > 1 else np.nan
    return df.groupby(["commodity", "date"]).apply(f, include_groups=False)


def run_where(w: pd.DataFrame, first=2014, last=2026) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = []
    for yr in range(first, last + 1):
        tr = w[w["label_end"] <= pd.Timestamp(yr, 1, 1)]
        te = w[w["date"].dt.year == yr].copy()
        if len(te) == 0 or len(tr) < 2000:
            continue
        x = lambda d, cols: pd.concat([d[cols], pd.get_dummies(d["commodity"]).reindex(columns=COMMODITIES, fill_value=0).astype(float)], axis=1)
        te["s_momentum"] = te["rr3"]
        te["s_mean_reversion"] = -te["rr3"]
        te["s_neighbours"] = te["rb3"]
        for name, cols in {"lgbm_own": ["rr1", "rr3", "rr6", "rdev12", "vol6", "m_sin", "m_cos"],
                           "lgbm_own+neighbours": ["rr1", "rr3", "rr6", "rdev12", "vol6", "m_sin", "m_cos", "rb3", "rel3"],
                           "lgbm_geo": WHERE_FEATS}.items():
            m = LGBMRegressor(n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=200, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.8, reg_lambda=10, random_state=7, n_jobs=4, verbose=-1)
            m.fit(x(tr, cols), tr["rel_fwd"])
            te[f"s_{name}"] = m.predict(x(te, cols))
        out.append(te[["date", "market_id", "commodity", "rel_fwd"] + [c for c in te if c.startswith("s_")]])
    oof = pd.concat(out, ignore_index=True)
    scores = [c for c in oof if c.startswith("s_")]
    per_month = pd.DataFrame({s[2:]: _month_spearman(oof, s) for s in scores})
    return oof, per_month


def boot_mean_diff(per_month: pd.DataFrame, a: str, b: str, n_boot=2000, seed=5, block=3) -> dict:
    rng = np.random.default_rng(seed)
    pm = per_month.groupby(level="date").mean()  # average over commodities within a month
    d = (pm[a] - pm[b]).dropna().to_numpy()
    n = len(d)
    boots = []
    for _ in range(n_boot):
        starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
        pick = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        boots.append(d[pick].mean())
    boots = np.array(boots)
    return dict(a=a, b=b, diff=float(d.mean()), lo=float(np.percentile(boots, 2.5)), hi=float(np.percentile(boots, 97.5)))
