"""Rolling-origin backtest.

For each test year Y the model is trained only on rows whose label was already
observable on 1 Jan Y (label_end <= Y-01-01) -- this purge removes the overlap
between a training label window and the test period. No random splits anywhere.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import COMMODITIES
from .features import CORE, FEATURE_SETS

LGB_PARAMS = dict(
    n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=100,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
    random_state=7, n_jobs=4, verbose=-1,
)


def _with_commodity(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    x = df[cols].copy()
    for c in COMMODITIES:
        x[f"is_{c}"] = (df["commodity"] == c).astype(float)
    return x


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, cols: list[str], kind: str = "lgbm") -> np.ndarray:
    xtr, xte = _with_commodity(train, cols), _with_commodity(test, cols)
    if kind == "lgbm":
        m = LGBMClassifier(**LGB_PARAMS)
        m.fit(xtr, train["y"].astype(int))
    else:
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000))
        m.fit(xtr, train["y"].astype(int))
    return m.predict_proba(xte)[:, 1]


def run_backtest(panel: pd.DataFrame, first_test_year: int = 2014, last_test_year: int = 2026) -> pd.DataFrame:
    df = panel.dropna(subset=CORE).copy()  # global features may be NaN; LightGBM handles that natively
    labelled = df[df["y"].notna()]
    out = []
    for year in range(first_test_year, last_test_year + 1):
        origin = pd.Timestamp(year, 1, 1)
        train = labelled[labelled["label_end"] <= origin]
        test = labelled[labelled["date"].dt.year == year]
        if len(test) == 0 or train["y"].sum() < 50:
            continue
        res = test[["date", "market_id", "commodity", "y", "r3", "n3"]].copy()
        res["year"] = year
        # --- score baselines (no fitting) ---
        res["s_prior"] = float(train["y"].mean())
        month_rate = train.groupby(train["date"].dt.month)["y"].mean()
        res["s_seasonal"] = test["date"].dt.month.map(month_rate).to_numpy()
        res["s_momentum"] = test["r3"].to_numpy()
        res["s_national_momentum"] = test["n3"].to_numpy()
        # --- fitted models ---
        for name, cols in FEATURE_SETS.items():
            res[f"s_lgbm_{name}"] = fit_predict(train, test, cols, "lgbm")
        res["s_logit"] = fit_predict(train, test, FEATURE_SETS["own+national+neighbours"], "logit")
        out.append(res)
    return pd.concat(out, ignore_index=True)


MODEL_ORDER = [
    "s_prior", "s_seasonal", "s_momentum", "s_national_momentum", "s_logit",
    "s_lgbm_own", "s_lgbm_own+national", "s_lgbm_own+national+neighbours", "s_lgbm_own+national+global", "s_lgbm_full",
]


def recall_at_budget(y: np.ndarray, s: np.ndarray, budget: float = 0.2) -> float:
    k = max(int(len(y) * budget), 1)
    top = np.argpartition(-s, k - 1)[:k] if k < len(s) else np.arange(len(s))
    return float(y[top].sum() / max(y.sum(), 1))


def summarize(oof: pd.DataFrame, models: list[str] | None = None) -> pd.DataFrame:
    models = models or [m for m in MODEL_ORDER if m in oof]
    y = oof["y"].to_numpy()
    rows = []
    for m in models:
        s = oof[m].to_numpy()
        # ties (constant scores) -> AP equals base rate, ROC 0.5, which is the expected result
        rows.append(dict(
            model=m[2:], average_precision=average_precision_score(y, s), roc_auc=roc_auc_score(y, s),
            recall_at_20pct=recall_at_budget(y, s, 0.2),
        ))
    out = pd.DataFrame(rows)
    out["base_rate"] = y.mean()
    out["ap_lift"] = out["average_precision"] / out["base_rate"]
    return out


def block_bootstrap_ap_diff(oof: pd.DataFrame, a: str, b: str, n_boot: int = 300, seed: int = 11) -> dict:
    """Paired block bootstrap over calendar months: AP(a) - AP(b) with a 95% interval."""
    rng = np.random.default_rng(seed)
    groups = {d: g.index.to_numpy() for d, g in oof.groupby("date")}
    dates = np.array(list(groups))
    y, sa, sb = oof["y"].to_numpy(), oof[a].to_numpy(), oof[b].to_numpy()
    diffs = []
    for _ in range(n_boot):
        pick = rng.choice(dates, size=len(dates), replace=True)
        idx = np.concatenate([groups[d] for d in pick])
        if y[idx].sum() == 0:
            continue
        diffs.append(average_precision_score(y[idx], sa[idx]) - average_precision_score(y[idx], sb[idx]))
    diffs = np.array(diffs)
    return dict(a=a[2:], b=b[2:], mean=float(diffs.mean()), lo=float(np.percentile(diffs, 2.5)),
                hi=float(np.percentile(diffs, 97.5)), p_a_better=float((diffs > 0).mean()))


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    q = pd.qcut(p, q=bins, duplicates="drop")
    t = pd.DataFrame({"y": y, "p": p, "bin": q}).groupby("bin", observed=True).agg(
        predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size")).reset_index(drop=True)
    return t


def brier(y, p):
    return float(brier_score_loss(y, p))
