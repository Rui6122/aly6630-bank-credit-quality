"""Step 4: clean the FDIC panel and run the bank-level exploratory analysis.
Run:  python step4_fdic_eda.py <project folder>
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from bank_text_tools import size_group, quarter_number, add_bank_features, sector_ratio

project = sys.argv[1]
raw = pd.read_csv(os.path.join(project, "data", "fdic_raw", "fdic_panel_2021Q1_2026Q3.csv"))
out_dir = os.path.join(project, "data", "processed")
results = {}

# ------------------------------------------------------------------ cleaning
panel = raw.rename(columns={"NCLNLSR": "ncl_ratio"})                    # readable target name
panel["REPDTE"] = pd.to_datetime(panel["REPDTE"].astype(str), format="%Y%m%d")  # text -> date
panel["qnum"] = quarter_number(panel["REPDTE"])
panel["quarter"] = panel["REPDTE"].dt.to_period("Q").astype(str)
panel["size_group"] = size_group(panel["ASSET"])
panel["CB"] = pd.to_numeric(panel["CB"], errors="coerce")
main = panel[panel["REPDTE"] <= "2026-06-30"].copy()        # same window as our earlier report
results["records_main"] = len(main)
results["records_2026q3"] = int((panel["REPDTE"] == "2026-09-30").sum())
results["institutions_main"] = int(main["CERT"].nunique())

# ------------------------------------------------------- data-quality flags
main["zero_den"] = main["LNLSGRJ"] == 0
main["neg_equity"] = main["EQ"] < 0
main["miss_equity"] = main["EQ"].isna()
main["miss_roe"] = main["ROE"].isna()
main["neg_roa"] = main["ROA"] < 0
flags = ["zero_den", "neg_equity", "miss_equity", "miss_roe", "neg_roa"]
dq = {}
for f in flags:
    rows = main[main[f]]
    per_bank = main.groupby("CERT")[f].agg(["sum", "size"])
    flagged = per_bank[per_bank["sum"] > 0]
    dq[f] = {"records": int(main[f].sum()), "banks": int(len(flagged)),
             "banks_flagged_every_quarter": int((flagged["sum"] == flagged["size"]).sum()),
             "share_records_from_top10_banks": float(rows["CERT"].value_counts().head(10).sum() / max(len(rows), 1)),
             "by_size": rows["size_group"].value_counts().reindex(main["size_group"].cat.categories).fillna(0).astype(int).to_dict(),
             "rate_by_size_pct": (main.groupby("size_group", observed=False)[f].mean() * 100).round(2).to_dict(),
             "by_specgrp": rows["SPECGRPDESC"].value_counts().head(6).to_dict(),
             "by_quarter_min_max": [int(rows.groupby("quarter").size().reindex(main["quarter"].unique()).fillna(0).min()),
                                    int(rows.groupby("quarter").size().reindex(main["quarter"].unique()).fillna(0).max())]}
# overlap between missing ROE and other flags
mr = main[main["miss_roe"]]
dq["miss_roe"]["also_neg_equity"] = int(mr["neg_equity"].sum())
dq["miss_roe"]["also_miss_equity"] = int(mr["miss_equity"].sum())
dq["miss_roe"]["also_neg_roa"] = int(mr["neg_roa"].sum())
dq["miss_roe"]["also_zero_den"] = int(mr["zero_den"].sum())
dq["zero_den"]["ncl_ratio_values"] = main.loc[main["zero_den"], "ncl_ratio"].describe().round(3).to_dict()
dq["zero_den"]["median_assets_k"] = float(main.loc[main["zero_den"], "ASSET"].median())
results["data_quality"] = dq
main.groupby("quarter")[flags].sum().to_csv(os.path.join(out_dir, "data_quality_by_quarter.csv"))
main.groupby("size_group", observed=False)[flags].mean().mul(100).round(3).to_csv(
    os.path.join(out_dir, "data_quality_rate_by_size.csv"))

# ------------------------------------------------------- target distribution
valid = main[main["LNLSGRJ"] > 0].copy()
check = (valid["NCLNLS"] / valid["LNLSGRJ"] * 100 - valid["ncl_ratio"]).abs()
results["ratio_recompute_max_abs_diff"] = float(check.max())
r = valid["ncl_ratio"]
results["target_level"] = {
    "n": int(r.notna().sum()), "zero_share_pct": float((r == 0).mean() * 100),
    "mean": float(r.mean()), "median": float(r.median()), "p90": float(r.quantile(0.9)),
    "p99": float(r.quantile(0.99)), "max": float(r.max()), "skewness": float(r.skew()),
    "above_5pct": int((r > 5).sum()), "above_10pct": int((r > 10).sum())}
by_size = valid.groupby("size_group", observed=False)["ncl_ratio"].agg(
    banks_quarters="size", zero_share=lambda s: (s == 0).mean() * 100, mean="mean",
    median="median", p90=lambda s: s.quantile(0.9), skew="skew")
by_size.round(3).to_csv(os.path.join(out_dir, "target_by_size.csv"))
results["target_by_size"] = by_size.round(3).to_dict(orient="index")

# ------------------------------------------------------- features + outcome pairs
# The ratio is undefined when the loan denominator is zero (FDIC still shows 0),
# so set it to missing before building any change or volatility feature.
panel.loc[~(panel["LNLSGRJ"] > 0), "ncl_ratio"] = np.nan
feat = add_bank_features(panel)                              # uses 2026Q3 only as an outcome
feat.loc[feat["REPDTE"] <= "2026-06-30", ["CERT", "quarter", "size_group", "ncl_change"]].to_csv(
    os.path.join(out_dir, "ncl_change_all_quarters.csv"), index=False)
feat["outcome_q"] = (feat["REPDTE"] + pd.offsets.QuarterEnd(1)).dt.to_period("Q").astype(str)
pairs = feat[feat["next_ratio"].notna()].copy()


def split_of(q):
    if q <= "2024Q4":
        return "train"
    if q <= "2025Q4":
        return "validation"
    if q <= "2026Q2":
        return "test"
    return "extra_2026Q3"


pairs["split"] = pairs["outcome_q"].map(split_of)
results["pairs_by_split"] = pairs["split"].value_counts().to_dict()
pairs.to_csv(os.path.join(out_dir, "bank_pairs_with_features.csv"), index=False)

chg = feat.loc[feat["REPDTE"] <= "2026-06-30", "ncl_change"].dropna()
results["target_change"] = {
    "n": int(len(chg)), "zero_change_share_pct": float((chg == 0).mean() * 100),
    "mean": float(chg.mean()), "median": float(chg.median()), "sd": float(chg.std()),
    "p1": float(chg.quantile(0.01)), "p99": float(chg.quantile(0.99)),
    "skewness": float(chg.skew()), "up_share_pct": float((chg > 0).mean() * 100),
    "down_share_pct": float((chg < 0).mean() * 100), "abs_above_2pp": int((chg.abs() > 2).sum())}
chg_size = feat.loc[feat["REPDTE"] <= "2026-06-30"].groupby("size_group", observed=False)["ncl_change"].agg(
    sd="std", p1=lambda s: s.quantile(0.01), p99=lambda s: s.quantile(0.99),
    zero_share=lambda s: (s == 0).mean() * 100)
results["change_by_size"] = chg_size.round(3).to_dict(orient="index")
streak = feat.loc[feat["REPDTE"] <= "2026-06-30", "worse_streak"]
results["worse_streak_dist_pct"] = (streak.clip(upper=4).value_counts(normalize=True).sort_index() * 100).round(2).to_dict()

# ------------------------------------------------------- sector ratios
sec_all = sector_ratio(panel).assign(group="All banks")
panel["size3"] = pd.cut(panel["ASSET"], [0, 1_000_000, 10_000_000, np.inf],
                        labels=["Under $1B", "$1B-$10B", "Over $10B"], right=False)
sec_size = sector_ratio(panel, by="size3").rename(columns={"size3": "group"})
sector = pd.concat([sec_all, sec_size], ignore_index=True)
sector["quarter"] = sector["REPDTE"].dt.to_period("Q").astype(str)
sector.to_csv(os.path.join(out_dir, "sector_ratio_by_group.csv"), index=False)
wide = sector.pivot(index="quarter", columns="group", values="sector_ratio")
results["sector_ratio"] = wide.round(3).to_dict(orient="index")
results["banks_per_size3_2026Q2"] = panel.loc[panel["REPDTE"] == "2026-06-30", "size3"].value_counts().to_dict()

with open(os.path.join(out_dir, "results_step4.json"), "w") as fh:
    json.dump(results, fh, indent=1, default=str)
print(json.dumps({k: v for k, v in results.items() if k != "sector_ratio"}, indent=1, default=str)[:9000])
print(wide.round(3).to_string())
