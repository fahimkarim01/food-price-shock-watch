"""Leak-free features and the spike label.

Convention: a row is (market, commodity, month t). Every feature uses prices
observed at or before t. The label looks h months ahead:

    y = 1  if  price[t+h] / price[t] - 1 >= THRESH

so a row is only usable for *training* once t+h has been observed, which the
backtest enforces with a purge gap (see backtest.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import COMMODITIES, neighbour_weights, pivot_prices, distance_matrix, market_table

HORIZON = 3
THRESH = 0.10

OWN = ["r1", "r3", "r6", "r12", "dev12", "vol6", "accel", "m_sin", "m_cos"]
NAT = ["n1", "n3", "n6"]
NBR = ["b1", "b3", "rel3"]
XCOM = ["x3"]
# global drivers, lagged one month (publication lag) -> may be NaN before a series starts
EXT = ["g_palm3", "g_palm6", "g_wheat3", "g_wheat6", "g_rice3", "g_brent3", "g_sugar3", "fx3", "fx6"]
CORE = OWN + NAT + NBR + XCOM  # rows must have all of these
FEATURE_SETS = {
    "own": OWN,
    "own+national": OWN + NAT,
    "own+national+neighbours": OWN + NAT + NBR,
    "own+national+global": OWN + NAT + EXT,
    "full": OWN + NAT + NBR + XCOM + EXT,
}


def _cs_mean(ret: pd.DataFrame) -> pd.DataFrame:
    """Cross-market mean (all markets, same value for every market in a month)."""
    m = ret.mean(axis=1, skipna=True).to_numpy()[:, None] * np.ones((1, ret.shape[1]))
    return pd.DataFrame(m, index=ret.index, columns=ret.columns)


def external_features(ext: pd.DataFrame) -> pd.DataFrame:
    """Month-t features from global prices / FX, lagged one month (value known at t-1)."""
    L = np.log(ext)
    lag = L.shift(1)
    out = pd.DataFrame(index=ext.index)
    for n in ("palm", "wheat"):
        out[f"g_{n}3"] = lag[f"g_{n}"] - lag[f"g_{n}"].shift(3)
        out[f"g_{n}6"] = lag[f"g_{n}"] - lag[f"g_{n}"].shift(6)
    for n in ("rice", "brent", "sugar"):
        out[f"g_{n}3"] = lag[f"g_{n}"] - lag[f"g_{n}"].shift(3)
    out["fx3"] = lag["fx"] - lag["fx"].shift(3)
    out["fx6"] = lag["fx"] - lag["fx"].shift(6)
    return out[EXT]


def build_panel(markets: pd.DataFrame, horizon: int = HORIZON, thresh: float = THRESH, k: int = 5,
                ext: pd.DataFrame | None = None) -> pd.DataFrame:
    mt = market_table(markets)
    w = neighbour_weights(distance_matrix(mt), k=k)
    cols = mt["market_id"].to_numpy()
    frames = []
    r3_by_com = {}
    for com in COMMODITIES:
        p = pivot_prices(markets, com).reindex(columns=cols)
        L = np.log(p)
        r = {h: L.diff(h) for h in (1, 3, 6, 12)}
        dev12 = L - L.rolling(12).mean()
        vol6 = r[1].rolling(6).std()
        accel = r[3] - (r[6] - r[3])
        nat = {h: _cs_mean(r[h]) for h in (1, 3, 6)}
        nbr = {h: pd.DataFrame(r[h].to_numpy() @ w.T, index=L.index, columns=cols) for h in (1, 3)}
        fwd = L.shift(-horizon) - L
        month = L.index.month.to_numpy()[:, None] * np.ones((1, len(cols)))
        feat = {
            "r1": r[1], "r3": r[3], "r6": r[6], "r12": r[12], "dev12": dev12, "vol6": vol6, "accel": accel,
            "m_sin": pd.DataFrame(np.sin(2 * np.pi * month / 12), index=L.index, columns=cols),
            "m_cos": pd.DataFrame(np.cos(2 * np.pi * month / 12), index=L.index, columns=cols),
            "n1": nat[1], "n3": nat[3], "n6": nat[6],
            "b1": nbr[1], "b3": nbr[3], "rel3": r[3] - nbr[3],
            "fwd": fwd,
        }
        r3_by_com[com] = r[3]
        long = pd.concat({k_: v.stack(future_stack=True) for k_, v in feat.items()}, axis=1)
        long.index.names = ["date", "market_id"]
        long = long.reset_index()
        long["commodity"] = com
        frames.append(long)
    df = pd.concat(frames, ignore_index=True)

    # cross-commodity pressure: mean 3m change of the *other* commodities, same market & month
    x = pd.concat({c: v.stack(future_stack=True) for c, v in r3_by_com.items()}, axis=1)
    x.index.names = ["date", "market_id"]
    tot = x.sum(axis=1, skipna=True)
    cnt = x.notna().sum(axis=1)
    rows = []
    for com in COMMODITIES:
        others = (tot - x[com].fillna(0)) / (cnt - x[com].notna().astype(int)).clip(lower=1)
        o = others.rename("x3").reset_index()
        o["commodity"] = com
        rows.append(o)
    df = df.merge(pd.concat(rows), on=["date", "market_id", "commodity"], how="left")

    if ext is not None:
        ef = external_features(ext).reset_index()
        df = df.merge(ef, on="date", how="left")
    else:
        for c in EXT:
            df[c] = np.nan
    df["y"] = np.where(df["fwd"].notna(), (df["fwd"] >= np.log1p(thresh)).astype(float), np.nan)
    df["label_end"] = df["date"] + pd.DateOffset(months=horizon)
    df = df.sort_values(["commodity", "market_id", "date"]).reset_index(drop=True)
    return df


def usable(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return df.dropna(subset=cols)
