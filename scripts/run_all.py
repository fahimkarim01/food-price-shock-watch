"""Reproduce everything: download -> backtest -> analyses -> site data."""
import subprocess, sys
from pathlib import Path
here = Path(__file__).parent
for s in ["download_data.py", "01_backtest.py", "00_wave_stats.py", "02_when_where.py", "03_validate_raw.py", "04_noise_check.py", "05_export_site.py"]:
    print(f"\n=== {s} ===", flush=True)
    subprocess.run([sys.executable, str(here / s)], check=True)
print("\nDone. Open site/index.html")
