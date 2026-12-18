"""Load the World Bank Real Time Food Prices (RTFP) panel for Bangladesh.

RTFP prices are *estimates*: WFP/FAO observations plus machine-learning
imputation for market-months without a survey. We keep that in mind everywhere
(see validate_raw.py for the consistency check against raw WFP observations).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

COMMODITIES = ["rice", "wheat_flour", "lentils", "oil"]
LABELS = {
    "rice": "Rice (coarse)",
    "wheat_flour": "Wheat flour",
    "lentils": "Lentils (masur)",
    "oil": "Palm oil",
}
UNITS = {"rice": "BDT/kg", "wheat_flour": "BDT/kg", "lentils": "BDT/kg", "oil": "BDT/L"}

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"


def load_rtfp(path: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (markets, national).

    markets: long frame [market_id, market, adm1, lat, lon, date, commodity, price, trust]
    national: the dataset's own 'Market Average' rows, long [date, commodity, price]
    """
    path = path or RAW / "rtfp_bgd.csv"
    use = ["geo_id", "mkt_name", "adm1_name", "adm2_name", "lat", "lon", "DATES"]
    use += [f"c_{c}" for c in COMMODITIES] + [f"trust_{c}" for c in COMMODITIES]
    df = pd.read_csv(path, usecols=use, parse_dates=["DATES"])
    df = df.rename(columns={"DATES": "date", "mkt_name": "market", "adm1_name": "adm1", "adm2_name": "adm2"})

    nat = df[df["market"] == "Market Average"]
    mk = df[df["market"] != "Market Average"]

    def melt(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
        parts = []
        for c in COMMODITIES:
            p = frame[keys + [f"c_{c}", f"trust_{c}"]].rename(columns={f"c_{c}": "price", f"trust_{c}": "trust"})
            p["commodity"] = c
            parts.append(p)
        out = pd.concat(parts, ignore_index=True)
        return out.dropna(subset=["price"])

    markets = melt(mk, ["geo_id", "market", "adm1", "adm2", "lat", "lon", "date"])
    # integer market id is stable across runs: sorted geo_id order
    ids = {g: i for i, g in enumerate(sorted(markets["geo_id"].unique()))}
    markets["market_id"] = markets["geo_id"].map(ids)
    national = melt(nat, ["date"]).drop(columns="trust")
    return markets, national


def market_table(markets: pd.DataFrame) -> pd.DataFrame:
    t = (
        markets.groupby("market_id")
        .agg(market=("market", "first"), adm1=("adm1", "first"), adm2=("adm2", "first"),
             lat=("lat", "first"), lon=("lon", "first"))
        .reset_index()
        .sort_values("market_id")
        .reset_index(drop=True)
    )
    return t


def pivot_prices(markets: pd.DataFrame, commodity: str) -> pd.DataFrame:
    """Wide price matrix: index = month start, columns = market_id."""
    p = markets[markets["commodity"] == commodity].pivot(index="date", columns="market_id", values="price")
    return p.sort_index()


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0088
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dl = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def distance_matrix(mt: pd.DataFrame) -> np.ndarray:
    lat = mt["lat"].to_numpy()[:, None]
    lon = mt["lon"].to_numpy()[:, None]
    return haversine_km(lat, lon, lat.T, lon.T)


def neighbour_weights(dist: np.ndarray, k: int = 5) -> np.ndarray:
    """Row-stochastic k-nearest-neighbour matrix (self excluded)."""
    n = dist.shape[0]
    w = np.zeros_like(dist)
    for i in range(n):
        order = np.argsort(dist[i])
        order = order[order != i][:k]
        w[i, order] = 1.0 / len(order)
    return w


GLOBAL_SERIES = {  # FRED mirrors of IMF primary commodity prices, USD
    "g_palm": "PPOILUSDM",
    "g_wheat": "PWHEAMTUSDM",
    "g_rice": "PRICENPQUSDM",
    "g_brent": "POILBREUSDM",
    "g_sugar": "PSUGAISAUSDM",
}


def load_external() -> pd.DataFrame:
    """Monthly global commodity prices (USD) and the BDT/USD rate, indexed by month start."""
    cols = {}
    for name, fred in GLOBAL_SERIES.items():
        s = pd.read_csv(RAW / f"fred_{fred}.csv", parse_dates=["observation_date"]).set_index("observation_date")[fred]
        cols[name] = pd.to_numeric(s, errors="coerce")
    fx = pd.read_csv(RAW / "rtfx_bgd.csv", usecols=["mkt_name", "DATES", "c_exchange_rate_unofficial"], parse_dates=["DATES"])
    fx = fx[fx["mkt_name"] == "Market Average"].set_index("DATES")["c_exchange_rate_unofficial"]
    cols["fx"] = fx
    out = pd.DataFrame(cols).sort_index()
    out.index.name = "date"
    return out
