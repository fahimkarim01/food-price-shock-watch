"""Leakage tests: features at month t must not change if future prices change."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fpsw.data import COMMODITIES  # noqa: E402
from fpsw.features import FEATURE_SETS, HORIZON, THRESH, build_panel  # noqa: E402

ALL = sorted({c for cols in FEATURE_SETS.values() for c in cols})


def synth_ext(n_months=60, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2015-01-01", periods=n_months, freq="MS")
    return pd.DataFrame({k: 100 * np.exp(np.cumsum(rng.normal(0, 0.03, n_months))) for k in ["g_palm", "g_wheat", "g_rice", "g_brent", "g_sugar", "fx"]}, index=pd.Index(idx, name="date"))


def synthetic(n_markets=6, n_months=60, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-01-01", periods=n_months, freq="MS")
    rows = []
    for m in range(n_markets):
        for com in COMMODITIES:
            price = 50 * np.exp(np.cumsum(rng.normal(0.005, 0.03, n_months)))
            for d, p in zip(dates, price):
                rows.append(dict(geo_id=f"g{m}", market=f"M{m}", adm1="A", adm2="B", lat=23 + 0.3 * m,
                                 lon=90 + 0.2 * m, date=d, commodity=com, price=p, trust=8.0, market_id=m))
    return pd.DataFrame(rows)


def test_features_do_not_use_the_future():
    base = synthetic()
    cut = pd.Timestamp("2018-06-01")
    ext = synth_ext()
    a = build_panel(base, ext=ext)
    pert = base.copy()
    pert.loc[pert["date"] > cut, "price"] *= 3.0  # shock everything after the cut
    ext2 = ext.copy()
    ext2.loc[ext2.index >= cut, :] *= 2.5  # global prices/FX at or after cut month: month t+1 uses t, so cut month itself must not leak into t<=cut
    b = build_panel(pert, ext=ext2)
    ka = a[a["date"] <= cut].set_index(["commodity", "market_id", "date"])[ALL].sort_index()
    kb = b[b["date"] <= cut].set_index(["commodity", "market_id", "date"])[ALL].sort_index()
    pd.testing.assert_frame_equal(ka, kb)


def test_label_matches_definition():
    base = synthetic()
    df = build_panel(base)
    one = df[(df.commodity == "rice") & (df.market_id == 2)].sort_values("date").reset_index(drop=True)
    p = base[(base.commodity == "rice") & (base.market_id == 2)].sort_values("date")["price"].to_numpy()
    expect = (p[HORIZON:] / p[:-HORIZON] - 1) >= THRESH
    got = one["y"].iloc[:-HORIZON].to_numpy().astype(bool)
    assert (expect == got).all()
    assert one["y"].iloc[-HORIZON:].isna().all()  # last h months have no label


def test_neighbour_feature_excludes_self():
    base = synthetic()
    df = build_panel(base)
    # make market 0's price jump at one date; its own neighbour feature must not see it at that date
    base2 = base.copy()
    mask = (base2.market_id == 0) & (base2.commodity == "rice") & (base2.date >= "2017-01-01")
    base2.loc[mask, "price"] *= 2
    df2 = build_panel(base2)
    k = ["commodity", "market_id", "date"]
    a = df[(df.commodity == "rice") & (df.market_id == 0)].set_index(k)["b3"].sort_index()
    b = df2[(df2.commodity == "rice") & (df2.market_id == 0)].set_index(k)["b3"].sort_index()
    pd.testing.assert_series_equal(a, b)


def test_national_feature_is_the_cross_market_mean():
    base = synthetic()
    df = build_panel(base)
    r = df[df.commodity == "rice"].pivot(index="date", columns="market_id", values="r3")
    n = df[df.commodity == "rice"].pivot(index="date", columns="market_id", values="n3")
    np.testing.assert_allclose(n.to_numpy(), r.mean(axis=1).to_numpy()[:, None] * np.ones((1, r.shape[1])), equal_nan=True)
