"""Download every raw input (all open data). Safe to re-run; existing files are kept unless --force."""
import sys, urllib.request
from pathlib import Path
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"; RAW.mkdir(parents=True, exist_ok=True)
HDX = "https://data.humdata.org/dataset/{ds}/resource/{rs}/download/{name}"
FILES = {
    "rtfp_bgd.csv": HDX.format(ds="7f4d63ee-0819-48e5-abd8-82032e7bf670", rs="e9d036b3-62ba-44d2-8116-81f7cfce149b", name="real-time-food-prices-for-bangladesh.csv"),
    "rtfx_bgd.csv": HDX.format(ds="7f4d63ee-0819-48e5-abd8-82032e7bf670", rs="eab1f10c-3cfe-410f-8abd-0fa27d3ef860", name="real-time-currency-prices-for-bangladesh.csv"),
    "wfp_food_prices_bgd.csv": HDX.format(ds="c76eabb7-fdb5-43b7-a5c4-09091bb8acde", rs="966ab7ac-56d6-4dac-8eba-dfe815d59a52", name="wfp_food_prices_bgd.csv"),
    "bgd_adm1.geojson": "https://www.geoboundaries.org/data/snapshots/1c423398df24ddf6e730b116567d2181c9782778d0459c3f3b76ca2f9f12b6bc/gbOpen/BGD/ADM1/geoBoundaries-BGD-ADM1_simplified.geojson",
}
for fred in ["PPOILUSDM", "PWHEAMTUSDM", "PRICENPQUSDM", "POILBREUSDM", "PSUGAISAUSDM"]:
    FILES[f"fred_{fred}.csv"] = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={fred}"
force = "--force" in sys.argv
for name, url in FILES.items():
    dest = RAW / name
    if dest.exists() and not force:
        print("have", name); continue
    print("get ", name); urllib.request.urlretrieve(url, dest)
