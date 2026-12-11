"""Step 7: data-preparation checks asked for in the instructor's feedback on the draft.
  (a) point 1: descriptive statistics of the target and key features before and after
      each preparation step;
  (b) point 1: median, KNN, and iterative imputation compared (accuracy on values we hide
      on purpose, and how each one changes the distribution);
  (c) point 2: why volatility is missing, and four ways to handle it;
  (d) point 10: outliers in all numeric and engineered features (IQR rule, Isolation
      Forest, Local Outlier Factor) and the reasons behind them.
The forecasting effect of (b) and (c) is measured in step 8, with the other models.
Run:  python step7_prep_checks.py <project folder>
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (makes IterativeImputer importable)
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from bank_text_tools import size_group, quarter_number, add_bank_features

project = sys.argv[1]
pdir = os.path.join(project, "data", "processed")
SEED = 6630
FIN = ["ncl_ratio", "ncl_change", "ncl_vol4", "worse_streak", "ROA", "asset_growth",
       "deposit_growth", "loan_growth", "equity_to_assets", "loans_to_assets",
       "deposits_to_assets", "log_assets"]
res = {}


def describe(s):
    """One row of descriptive statistics for a numeric series."""
    v = s.dropna()
    return {"n": len(v), "missing_pct": s.isna().mean() * 100, "mean": v.mean(), "sd": v.std(),
            "p1": v.quantile(0.01), "median": v.median(), "p99": v.quantile(0.99),
            "skew": v.skew(), "zero_pct": (v == 0).mean() * 100}


# ------------------------------------------------ (a) statistics at each preparation step
raw = pd.read_csv(os.path.join(project, "data", "fdic_raw", "fdic_panel_2021Q1_2026Q3.csv"))
panel = raw.rename(columns={"NCLNLSR": "ncl_ratio"})
panel["REPDTE"] = pd.to_datetime(panel["REPDTE"].astype(str), format="%Y%m%d")
panel["qnum"] = quarter_number(panel["REPDTE"])
panel["quarter"] = panel["REPDTE"].dt.to_period("Q").astype(str)
panel["size_group"] = size_group(panel["ASSET"])
stages = []
window = panel[panel["REPDTE"] <= "2026-06-30"].copy()
stages.append(("1. Downloaded, 2021 Q1-2026 Q3", panel))
stages.append(("2. Analysis window, 2021 Q1-2026 Q2", window))
w2 = window.copy()
w2.loc[~(w2["LNLSGRJ"] > 0), "ncl_ratio"] = np.nan                  # undefined ratio -> missing
stages.append(("3. Ratio missing when loans are zero", w2))
panel_nan = panel.copy()
panel_nan.loc[~(panel_nan["LNLSGRJ"] > 0), "ncl_ratio"] = np.nan
feat = add_bank_features(panel_nan)
feat_w = feat[feat["REPDTE"] <= "2026-06-30"]
stages.append(("4. Features built (back-to-back quarters only)", feat_w))
pairs = pd.read_csv(os.path.join(pdir, "bank_pairs_with_features.csv"))
stages.append(("5. Modeling pairs (next quarter observed)", pairs))
train = pairs[pairs["split"] == "train"]
imp = SimpleImputer(strategy="median").fit(train[FIN])
pairs_imp = pairs.copy()
pairs_imp[FIN] = imp.transform(pairs[FIN])
stages.append(("6. Modeling pairs after median imputation", pairs_imp))
SHOW = ["ncl_ratio", "ncl_change", "ncl_vol4", "ROA", "asset_growth", "equity_to_assets"]
rows = []
for name, df in stages:
    for v in SHOW:
        if v in df.columns:
            rows.append({"stage": name, "records": len(df), "variable": v, **describe(df[v])})
stage_stats = pd.DataFrame(rows)
stage_stats.to_csv(os.path.join(pdir, "prep_stage_stats.csv"), index=False)

# ------------------------------------------------ (c) why volatility is missing
vol_missing = pairs["ncl_vol4"].isna()
first3 = pairs["quarter"].isin(["2021Q1", "2021Q2", "2021Q3"])
res["vol_missing"] = {
    "pairs": int(vol_missing.sum()), "pct_of_pairs": float(vol_missing.mean() * 100),
    "pct_in_first_three_quarters": float((vol_missing & first3).sum() / vol_missing.sum() * 100),
    "after_2021Q3": int((vol_missing & ~first3).sum()),
    "after_2021Q3_pct_of_those_pairs": float(vol_missing[~first3].mean() * 100),
    "train_pct": float(train["ncl_vol4"].isna().mean() * 100),
    "validation_pct": float(pairs.loc[pairs["split"] == "validation", "ncl_vol4"].isna().mean() * 100),
    "test_pct": float(pairs.loc[pairs["split"].isin(["test", "extra_2026Q3"]), "ncl_vol4"].isna().mean() * 100)}
# the few later cases: new banks or banks with a gap in their reports
late = pairs[vol_missing & ~first3]
hist = feat.groupby("CERT")["qnum"].min()
late_first = late["CERT"].map(hist)
res["vol_missing"]["after_2021Q3_banks_new_since_2021Q2"] = int((late_first > 2).sum())
res["vol_missing"]["after_2021Q3_median_assets_k"] = float(late["ASSET"].median())
res["vol_missing"]["all_pairs_median_assets_k"] = float(pairs["ASSET"].median())

# alternative: volatility from the quarters that are available (2 to 4 back-to-back quarters)
f2 = feat.sort_values(["CERT", "REPDTE"]).copy()
run = (f2.groupby("CERT")["qnum"].diff() != 1).cumsum()                 # a new run after any gap
f2["ncl_vol_avail"] = f2.groupby(run)["ncl_ratio"].transform(lambda s: s.rolling(4, min_periods=2).std())
f2["n_hist"] = f2.groupby(run).cumcount().clip(upper=3) + 1             # quarters in the window, 1-4
alt = f2[["CERT", "quarter", "ncl_vol_avail", "n_hist"]]
alt.to_csv(os.path.join(pdir, "volatility_alternatives.csv"), index=False)
chk = pairs[["CERT", "quarter", "ncl_vol4"]].merge(alt, on=["CERT", "quarter"], how="left", validate="one_to_one")
both = chk["ncl_vol4"].notna()
res["vol_missing"]["alt_equals_vol4_when_4_quarters"] = bool(np.allclose(
    chk.loc[both & (chk["n_hist"] == 4), "ncl_vol4"], chk.loc[both & (chk["n_hist"] == 4), "ncl_vol_avail"], equal_nan=True))
res["vol_missing"]["alt_still_missing_pct"] = float(chk["ncl_vol_avail"].isna().mean() * 100)
res["vol_missing"]["n_hist_counts"] = chk["n_hist"].value_counts().sort_index().to_dict()

# ------------------------------------------------ (b) imputation: hide known values and refill them
rng = np.random.default_rng(SEED)
X_train = train[FIN].to_numpy(dtype=float)
miss_rows = np.isnan(X_train).any(axis=1)
complete = X_train[~miss_rows]
patterns = np.isnan(X_train[miss_rows])                                 # real missing patterns
pick = rng.choice(len(complete), 20000, replace=False)
truth = complete[pick]
mask = patterns[rng.integers(0, len(patterns), len(truth))]             # copy a real pattern onto each row
hidden = truth.copy()
hidden[mask] = np.nan
donors = complete[rng.choice(len(complete), 20000, replace=False)]
donor_rows = np.vstack([donors, X_train[miss_rows]])                    # what each imputer may learn from

scaler = StandardScaler().fit(X_train)                                  # NaN-aware, training rows only
imputers = {
    "Median": SimpleImputer(strategy="median").fit(X_train),
    "KNN (k = 10)": KNNImputer(n_neighbors=10, weights="distance").fit(scaler.transform(donor_rows)),
    "Iterative (Bayesian ridge)": IterativeImputer(max_iter=10, random_state=SEED).fit(scaler.transform(X_train)),
}
filled = {}
for name, im in imputers.items():
    if name == "Median":
        filled[name] = im.transform(hidden)
    else:
        filled[name] = scaler.inverse_transform(im.transform(scaler.transform(hidden)))
acc = []
iqr_train = np.nanquantile(X_train, 0.75, axis=0) - np.nanquantile(X_train, 0.25, axis=0)   # spread that ignores extremes
for j, f in enumerate(FIN):
    hid = mask[:, j]
    if hid.sum() < 50:
        continue
    for name, Xf in filled.items():
        err = Xf[hid, j] - truth[hid, j]
        acc.append({"feature": f, "imputer": name, "hidden_values": int(hid.sum()),
                    "MAE": np.mean(np.abs(err)), "median_abs_error": np.median(np.abs(err)),
                    "MAE_in_IQR": np.mean(np.abs(err)) / iqr_train[j],
                    "sd_imputed_over_sd_true": np.std(Xf[hid, j]) / np.std(truth[hid, j]),
                    "spearman_with_true": pd.Series(Xf[hid, j]).corr(pd.Series(truth[hid, j]), method="spearman")})
acc = pd.DataFrame(acc)
acc.to_csv(os.path.join(pdir, "imputation_accuracy.csv"), index=False)

# fill the real missing values with each imputer, to compare the distributions (figure)
dist = {"Observed (no imputation)": train["ncl_vol4"].dropna().to_numpy()}
vol_j = FIN.index("ncl_vol4")
real_missing = X_train[np.isnan(X_train[:, vol_j])]
for name, im in imputers.items():
    if name == "Median":
        out = im.transform(real_missing)
    else:
        out = scaler.inverse_transform(im.transform(scaler.transform(real_missing)))
    dist[name] = out[:, vol_j]
pd.concat([pd.DataFrame({"version": k, "ncl_vol4": v}) for k, v in dist.items()]).to_csv(
    os.path.join(pdir, "imputed_volatility_values.csv"), index=False)
res["imputed_vol_summary"] = {k: {"n": len(v), "median": float(np.median(v)), "p90": float(np.quantile(v, 0.9)),
                                  "share_equal_to_mode": float(pd.Series(v).round(6).value_counts(normalize=True).iloc[0])}
                              for k, v in dist.items()}

# ------------------------------------------------ (d) outliers in every numeric feature
OUT = ["ncl_ratio", "ncl_change", "ncl_vol4", "ROA", "asset_growth", "deposit_growth", "loan_growth",
       "equity_to_assets", "loans_to_assets", "deposits_to_assets", "log_assets"]
iqr_rows = []
for f in OUT:
    s = feat_w[f].dropna()
    q1, q3 = s.quantile([0.25, 0.75])
    lo, hi = q1 - 3 * (q3 - q1), q3 + 3 * (q3 - q1)                    # "far out" points (3 x IQR)
    out = (feat_w[f] < lo) | (feat_w[f] > hi)
    grp = feat_w.loc[out, "SPECGRPDESC"].value_counts(normalize=True)
    iqr_rows.append({"feature": f, "lower_fence": lo, "upper_fence": hi, "records": int(s.size),
                     "outliers": int(out.sum()), "outlier_pct": out.sum() / s.size * 100,
                     "below": int((feat_w[f] < lo).sum()), "above": int((feat_w[f] > hi).sum()),
                     "banks": int(feat_w.loc[out, "CERT"].nunique()),
                     "top_group": grp.index[0] if len(grp) else "", "top_group_share": grp.iloc[0] * 100 if len(grp) else 0})
iqr = pd.DataFrame(iqr_rows)
iqr.to_csv(os.path.join(pdir, "outliers_iqr.csv"), index=False)

# multivariate: the latest quarter (2026 Q2), one row per bank
snap = feat_w[(feat_w["quarter"] == "2026Q2") & (feat_w["LNLSGRJ"] > 0)].copy()
Xs = SimpleImputer(strategy="median").fit_transform(snap[OUT])
Xs = StandardScaler().fit_transform(Xs)
snap["iforest"] = IsolationForest(n_estimators=500, contamination=0.02, random_state=SEED).fit_predict(Xs) == -1
snap["lof"] = LocalOutlierFactor(n_neighbors=35, contamination=0.02).fit_predict(Xs) == -1
med = snap[OUT].median()
mad = (snap[OUT] - med).abs().median() * 1.4826
robust_z = (snap[OUT] - med) / mad.replace(0, np.nan)


def reason(r, z):
    """Plain-language reason for an unusual bank, checked in this order."""
    if r["SPECGRPDESC"] in ("CREDIT-CARD SPECIALIZATION", "INTERNATIONAL SPECIALIZATION",
                            "OTHER SPECIALIZED UNDER 1 BILLION", "CONSUMER LENDING SPECIALIZATION") \
            or r["BKCLASS"] in ("NC", "OI"):
        return "Specialized business model"
    if (r["asset_growth"] > 25) or (r["loan_growth"] > 40) or (r["deposit_growth"] > 40):
        return "Balance sheet jumped in one quarter (merger, acquisition, or fast growth)"
    if r["equity_to_assets"] > 25 or r["deposits_to_assets"] < 50:
        return "Unusual funding: very high capital or few deposits"
    if r["ncl_ratio"] > 5 or abs(r["ncl_change"]) > 2 or r["ncl_vol4"] > 2:
        return "Credit problems or a volatile ratio"
    if r["ROA"] < -1 or r["ROA"] > 4:
        return "Large loss or unusually high profit"
    return "Combination of moderately unusual values"


flag = snap["iforest"] | snap["lof"]
snap.loc[flag, "reason"] = [reason(snap.loc[i], robust_z.loc[i]) for i in snap.index[flag]]
snap.loc[flag, "top_features"] = [", ".join(robust_z.loc[i].abs().sort_values(ascending=False).index[:3])
                                   for i in snap.index[flag]]
flagged = snap[flag]
flagged[["CERT", "NAME", "STALP", "SPECGRPDESC", "BKCLASS", "size_group", "iforest", "lof", "reason",
         "top_features"] + OUT].to_csv(os.path.join(pdir, "outliers_multivariate_2026Q2.csv"), index=False)
reasons = pd.crosstab(flagged["reason"], [flagged["iforest"], flagged["lof"]])
res["multivariate"] = {
    "banks": int(len(snap)), "iforest": int(snap["iforest"].sum()), "lof": int(snap["lof"].sum()),
    "both": int((snap["iforest"] & snap["lof"]).sum()), "either": int(flag.sum()),
    "reasons": flagged["reason"].value_counts().to_dict(),
    "specialized_share_flagged_pct": float(flagged["reason"].eq("Specialized business model").mean() * 100),
    "specialized_share_all_pct": float((snap["SPECGRPDESC"].isin(["CREDIT-CARD SPECIALIZATION", "INTERNATIONAL SPECIALIZATION",
                                       "OTHER SPECIALIZED UNDER 1 BILLION", "CONSUMER LENDING SPECIALIZATION"])
                                        | snap["BKCLASS"].isin(["NC", "OI"])).mean() * 100),
    "size_flagged": flagged["size_group"].value_counts().to_dict(),
    "size_all": snap["size_group"].value_counts().to_dict()}
# are unusual banks also harder to forecast? persistence error in the next quarter (2026 Q3)
res["multivariate"]["next_abs_change_flagged_vs_other"] = [float(snap.loc[snap["iforest"] | snap["lof"], "next_change"].abs().mean()),
                                                           float(snap.loc[~(snap["iforest"] | snap["lof"]), "next_change"].abs().mean())]

with open(os.path.join(pdir, "results_step7.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=str)
pd.set_option("display.width", 220)
print(stage_stats.round(3).to_string())
print(json.dumps(res, indent=1, default=str))
print(acc.round(3).to_string())
print(iqr.round(2).to_string())
print(reasons.to_string())
print(flagged[["NAME", "SPECGRPDESC", "size_group", "iforest", "lof", "reason", "top_features"]].head(40).to_string())
