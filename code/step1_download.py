"""Step 1: download the two public datasets.
Run from anywhere:  python step1_download.py <project folder>
"""
import os
import sys
from datetime import date

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
from bank_text_tools import download_fdic_quarter, download_minutes

project = sys.argv[1]
fdic_dir = os.path.join(project, "data", "fdic_raw")
minutes_dir = os.path.join(project, "data", "minutes_raw")

# ---------------------------------------------------------------- FDIC panel
FIELDS = ["CERT", "REPDTE", "NAME", "STALP", "BKCLASS", "SPECGRP", "SPECGRPDESC", "CB",
          "ASSET", "DEP", "LNLSGR", "LNLSGRJ", "NCLNLS", "NCLNLSR", "P9LNLS", "NALNLS",
          "EQ", "ROA", "ROE", "NETINC", "NTLNLSR"]
quarters = [f"{y}{md}" for y in range(2021, 2027) for md in ("0331", "0630", "0930", "1231")]
quarters = [q for q in quarters if q <= "20260930"]   # 2021Q1 to 2026Q3

frames = []
for q in quarters:
    df = download_fdic_quarter(q, FIELDS)
    print(q, len(df), "rows")
    frames.append(df)
panel = pd.concat(frames, ignore_index=True)
assert not panel.duplicated(["CERT", "REPDTE"]).any(), "duplicate bank-quarter keys"
panel.to_csv(os.path.join(fdic_dir, "fdic_panel_2021Q1_2026Q3.csv"), index=False)
print("FDIC total rows:", len(panel), "| retrieved", date.today())

# ---------------------------------------------------------------- FOMC minutes
# meeting end date -> release date, from the Federal Reserve meeting calendar
# (fomccalendars.htm) and the 2020 historical page, read on 2026-12-05
MINUTES = [
    ("2020-12-16", "2021-01-06"), ("2021-01-27", "2021-02-17"), ("2021-03-17", "2021-04-07"),
    ("2021-04-28", "2021-05-19"), ("2021-06-16", "2021-07-07"), ("2021-07-28", "2021-08-18"),
    ("2021-09-22", "2021-10-13"), ("2021-11-03", "2021-11-24"), ("2021-12-15", "2022-01-05"),
    ("2022-01-26", "2022-02-16"), ("2022-03-16", "2022-04-06"), ("2022-05-04", "2022-05-25"),
    ("2022-06-15", "2022-07-06"), ("2022-07-27", "2022-08-17"), ("2022-09-21", "2022-10-12"),
    ("2022-11-02", "2022-11-23"), ("2022-12-14", "2023-01-04"), ("2023-02-01", "2023-02-22"),
    ("2023-03-22", "2023-04-12"), ("2023-05-03", "2023-05-24"), ("2023-06-14", "2023-07-05"),
    ("2023-07-26", "2023-08-16"), ("2023-09-20", "2023-10-11"), ("2023-11-01", "2023-11-21"),
    ("2023-12-13", "2024-01-03"), ("2024-01-31", "2024-02-21"), ("2024-03-20", "2024-04-10"),
    ("2024-05-01", "2024-05-22"), ("2024-06-12", "2024-07-03"), ("2024-07-31", "2024-08-21"),
    ("2024-09-18", "2024-10-09"), ("2024-11-07", "2024-11-26"), ("2024-12-18", "2025-01-08"),
    ("2025-01-29", "2025-02-19"), ("2025-03-19", "2025-04-09"), ("2025-05-07", "2025-05-28"),
    ("2025-06-18", "2025-07-09"), ("2025-07-30", "2025-08-20"), ("2025-09-17", "2025-10-08"),
    ("2025-10-29", "2025-11-19"), ("2025-12-10", "2025-12-30"), ("2026-01-28", "2026-02-18"),
    ("2026-03-18", "2026-04-08"), ("2026-04-29", "2026-05-20"),
]
records = []
for meeting_end, release in MINUTES:
    stamp = meeting_end.replace("-", "")
    url = f"https://www.federalreserve.gov/monetarypolicy/fomcminutes{stamp}.htm"
    path = os.path.join(minutes_dir, f"fomcminutes{stamp}.htm")
    checksum = download_minutes(url, path)
    records.append({"meeting_end": meeting_end, "release_date": release, "url": url,
                    "file": os.path.basename(path), "bytes": os.path.getsize(path),
                    "sha256": checksum})
manifest = pd.DataFrame(records)
manifest.to_csv(os.path.join(project, "data", "processed", "minutes_manifest.csv"), index=False)
print("minutes downloaded:", len(manifest), "| total MB:", round(manifest["bytes"].sum() / 1e6, 2))
