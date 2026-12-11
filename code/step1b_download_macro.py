"""Step 1b: download five public macroeconomic series from FRED (Federal Reserve
Bank of St. Louis) for the comparison asked for in the instructor's feedback, point 8.
  UNRATE   unemployment rate, monthly, percent
  GDPC1    real GDP, quarterly, billions of chained 2017 dollars
  FEDFUNDS effective federal funds rate, monthly, percent
  T10Y2Y   10-year minus 2-year Treasury yield, daily, percentage points
  BAA10Y   Moody's Baa corporate yield minus 10-year Treasury yield, daily, percentage points
Only 2020-01-01 to 2026-09-30 is requested. Each file is saved unchanged in data/macro_raw/.
Run:  python step1b_download_macro.py <project folder>
"""
import os
import sys

import requests

project = sys.argv[1]
out_dir = os.path.join(project, "data", "macro_raw")
os.makedirs(out_dir, exist_ok=True)
SERIES = ["UNRATE", "GDPC1", "FEDFUNDS", "T10Y2Y", "BAA10Y"]
URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"

for sid in SERIES:
    # requests' own User-Agent; FRED's server drops requests with a short browser-style one
    r = requests.get(URL, params={"id": sid, "cosd": "2020-01-01", "coed": "2026-09-30"}, timeout=60)
    r.raise_for_status()
    if not r.text.startswith("observation_date") or len(r.content) > 200_000:
        raise ValueError(f"{sid}: unexpected response ({len(r.content)} bytes)")
    with open(os.path.join(out_dir, f"{sid}.csv"), "w", encoding="utf-8") as fh:
        fh.write(r.text)
    print(sid, len(r.content), "bytes,", r.text.count("\n") - 1, "rows")
