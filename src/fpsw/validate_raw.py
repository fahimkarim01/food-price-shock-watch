"""Check the gap-filled (RTFP) series against raw WFP observations.

Caveat we keep in the write-up: RTFP was fitted on these same WFP observations,
so agreement on observed months is an *alignment / sanity* check, not an
out-of-sample accuracy estimate. The informative test is `observed_only_where`,
which scores the 'where' models only on market-months with real data at both ends.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import RAW, haversine_km

RAW_NAMES = {"Rice (coarse)": "rice", "Wheat flour": "wheat_flour", "Lentils (masur)": "lentils", "Oil (palm)": "oil"}


def load_raw() -> pd.DataFrame:
    d = pd.read_csv(RAW / "wfp_food_prices_bgd.csv", skiprows=[1], parse_dates=["date"])
    d = d[(d["pricetype"] == "Retail") & d["commodity"].isin(RAW_NAMES)].copy()
    d["commodity"] = d["commodity"].map(RAW_NAMES)
    d["date"] = d["date"].dt.to_period("M").dt.to_timestamp()
    d["observed"] = d["priceflag"].str.contains("actual")  # 'aggregate' = derived by WFP from other markets
    return d[["market", "latitude", "longitude", "date", "commodity", "price", "observed", "unit"]]


def match_markets(raw: pd.DataFrame, mt: pd.DataFrame, max_km: float = 5.0) -> pd.DataFrame:
    rm = raw.drop_duplicates("market")[["market", "latitude", "longitude"]].reset_index(drop=True)
    d = haversine_km(rm["latitude"].to_numpy()[:, None], rm["longitude"].to_numpy()[:, None],
                     mt["lat"].to_numpy()[None, :], mt["lon"].to_numpy()[None, :])
    j, dist = d.argmin(axis=1), d.min(axis=1)
    rm["market_id"] = mt["market_id"].to_numpy()[j]
    rm["km"] = dist
    rm = rm[rm["km"] <= max_km]
    # one raw market per RTFP market (closest)
    rm = rm.sort_values("km").drop_duplicates("market_id")
    return rm[["market", "market_id", "km"]]


def raw_panel(raw: pd.DataFrame, mm: pd.DataFrame) -> pd.DataFrame:
    r = raw.merge(mm[["market", "market_id"]], on="market", how="inner")
    r = r.groupby(["market_id", "commodity", "date"], as_index=False).agg(raw_price=("price", "mean"), observed=("observed", "max"))
    return r


def consistency(rt_long: pd.DataFrame, rp: pd.DataFrame) -> pd.DataFrame:
    m = rt_long.merge(rp[rp["observed"]], on=["market_id", "commodity", "date"], how="inner")
    m["abs_pct"] = (m["price"] / m["raw_price"] - 1).abs()
    m["log_ratio"] = np.log(m["price"] / m["raw_price"])
    return m.groupby("commodity").agg(n=("abs_pct", "size"), median_abs_pct_diff=("abs_pct", "median"),
                                      p90_abs_pct_diff=("abs_pct", lambda s: s.quantile(.9)),
                                      median_log_ratio=("log_ratio", "median")).reset_index()


def observed_only_where(woof: pd.DataFrame, rp: pd.DataFrame, horizon: int = 3, min_markets: int = 12) -> pd.DataFrame:
    """Per-month Spearman of 'where' scores against the *raw observed* relative forward change."""
    o = rp[rp["observed"]].copy()
    a = o.rename(columns={"raw_price": "p0"})[["market_id", "commodity", "date", "p0"]]
    b = o.rename(columns={"raw_price": "p1"})[["market_id", "commodity", "date", "p1"]]
    b["date"] = b["date"] - pd.DateOffset(months=horizon)
    f = a.merge(b, on=["market_id", "commodity", "date"])
    f["raw_fwd"] = np.log(f["p1"] / f["p0"])
    f["raw_rel"] = f["raw_fwd"] - f.groupby(["commodity", "date"])["raw_fwd"].transform("mean")
    f["n_obs"] = f.groupby(["commodity", "date"])["raw_fwd"].transform("size")
    f = f[f["n_obs"] >= min_markets]
    m = woof.merge(f[["market_id", "commodity", "date", "raw_rel"]], on=["market_id", "commodity", "date"], how="inner")
    scores = [c for c in m if c.startswith("s_")]
    out = {}
    for s in scores:
        out[s[2:]] = m.groupby(["commodity", "date"]).apply(
            lambda g: g["raw_rel"].rank().corr(g[s].rank()) if g[s].nunique() > 1 else np.nan, include_groups=False)
    return pd.DataFrame(out), len(m)
