"""Step 14: checks asked for in the instructor's feedback on the November report.
  (a) Rolling-origin backtest. For every outcome quarter from 2022 Q2 to 2026 Q3 the models
      are refitted on pairs whose outcome was already known at the prediction point (outcome
      quarter < forecast quarter) and used once. This gives 18 out-of-sample quarters instead
      of 7, including the 2023 banking stress, so performance in stress periods can be shown.
  (b) Incremental value of the FOMC text features, financial-only model against
      financial + text model, by bank size, loan specialization, and period, with intervals
      from resampling banks.
  (c) Is the 0.5 percentage point (pp) threshold for "substantial deterioration" a sensible
      choice? Base rates and ranking quality for other thresholds.
  (d) Occurrence and size of deterioration modeled separately: P(rise >= 0.5 pp) times the
      expected rise among banks that do rise.
Model settings are the ones chosen on the 2025 validation year in step 8 (not re-tuned here).
Run:  python step14_backtest_subgroups.py <project folder>     (about 10 minutes)
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score
from bank_text_tools import macro_quarterly

project = sys.argv[1]
pdir = os.path.join(project, "data", "processed")
fdir = os.path.join(project, "figures")
SEED = 6630
T0 = time.time()
FIN = ["ncl_ratio", "ncl_change", "ncl_vol4", "worse_streak", "ROA", "asset_growth",
       "deposit_growth", "loan_growth", "equity_to_assets", "loans_to_assets",
       "deposits_to_assets", "log_assets"]
TEXT = ["unc_per1k", "weak_adj_per1k", "credit_per1k", "fb_neg_share", "tfidf_svd2"]
MACRO = ["unemp", "unemp_change", "gdp_growth", "fedfunds", "term_spread", "credit_spread"]
SECTOR = ["sec_ratio", "sec_change1", "sec_change4"]
SETS = {"Financial": FIN, "Financial + text": FIN + TEXT,
        "Financial + sector + macro": FIN + SECTOR + MACRO,
        "Financial + sector + macro + text": FIN + SECTOR + MACRO + TEXT}
BIG = 0.5
FIRST_OUTCOME = "2022Q2"          # four training quarters (2021 Q2 - 2022 Q1) before the first forecast
PERIODS = {"2023Q1": "Banking stress (2023 Q1-Q2)", "2023Q2": "Banking stress (2023 Q1-Q2)",
           "2025Q2": "Tariff uncertainty (2025 Q2-Q3)", "2025Q3": "Tariff uncertainty (2025 Q2-Q3)"}
res = {}


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def regressor():
    """Boosting on absolute error, settings chosen in step 8 (max_leaf_nodes=15, min_samples_leaf=200)."""
    return HistGradientBoostingRegressor(loss="absolute_error", learning_rate=0.05, max_iter=500,
                                         max_leaf_nodes=15, min_samples_leaf=200, l2_regularization=1.0,
                                         early_stopping=True, validation_fraction=0.1, n_iter_no_change=20,
                                         random_state=SEED)


def classifier():
    """Boosting classifier for a rise of 0.5 pp or more, same settings as in step 8."""
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=500, max_leaf_nodes=15,
                                          min_samples_leaf=50, l2_regularization=1.0, early_stopping=True,
                                          random_state=SEED)


def precision_at(y, score, k=100):
    """Share of the k highest-scored banks whose ratio rose substantially."""
    order = np.argsort(-score, kind="stable")
    return float(y[order[:k]].mean())


# ------------------------------------------------ data (same merges as step 8)
pairs = pd.read_csv(os.path.join(pdir, "bank_pairs_with_features.csv"))
text_q = pd.read_csv(os.path.join(pdir, "text_quarterly_all.csv")).set_index("release_q")[TEXT]
macro = macro_quarterly(os.path.join(project, "data", "macro_raw"))
sector = pd.read_csv(os.path.join(pdir, "sector_ratio_by_group.csv")).pivot(
    index="quarter", columns="group", values="sector_ratio")
pairs["size3"] = pd.cut(pairs["ASSET"], [0, 1_000_000, 10_000_000, np.inf],
                        labels=["Under $1B", "$1B-$10B", "Over $10B"], right=False).astype(str)
sec_long = pd.concat({
    "sec_ratio": sector.stack(), "sec_change1": sector.diff(1).stack(), "sec_change4": sector.diff(4).stack()},
    axis=1).rename_axis(["quarter", "size3"]).reset_index()
pairs = pairs.merge(sec_long, on=["quarter", "size3"], how="left", validate="many_to_one")
pairs = pairs.merge(text_q, left_on="quarter", right_index=True, how="left")
pairs = pairs.merge(macro[MACRO], left_on="quarter", right_index=True, how="left")
pairs["big_worse"] = (pairs["next_change"] >= BIG).astype(int)
spec = {"COMMERCIAL LENDING SPECIALIZATION": "Commercial lending",
        "AGRICULTURAL SPECIALIZATION": "Agricultural", "MORTGAGE LENDING SPECIALIZATION": "Mortgage lending"}
pairs["loan_type"] = pairs["SPECGRPDESC"].map(spec).fillna("Other / consumer / specialized")

# ------------------------------------------------ (a) rolling-origin backtest
quarters = sorted(q for q in pairs["outcome_q"].unique() if q >= FIRST_OUTCOME)
pred_rows = []
for q in quarters:
    fit_df = pairs[pairs["outcome_q"] < q]
    ev = pairs[pairs["outcome_q"] == q]
    out = ev[["CERT", "quarter", "outcome_q", "size3", "loan_type", "ncl_ratio", "next_ratio",
              "next_change", "big_worse"]].copy()
    out["train_quarters"] = fit_df["outcome_q"].nunique()
    for name, cols in SETS.items():
        reg = regressor().fit(fit_df[cols], fit_df["next_change"])
        out[f"forecast: {name}"] = ev["ncl_ratio"] + reg.predict(ev[cols])
        clf = classifier().fit(fit_df[cols], fit_df["big_worse"])
        out[f"P: {name}"] = clf.predict_proba(ev[cols])[:, 1]
    pred_rows.append(out)
    log(f"backtest {q} done ({len(fit_df):,} training pairs)")
bt = pd.concat(pred_rows, ignore_index=True)
bt["period"] = bt["outcome_q"].map(PERIODS).fillna("Other quarters")
bt.to_csv(os.path.join(pdir, "backtest_predictions.csv"), index=False)

q_rows = []
for q, g in bt.groupby("outcome_q"):
    y, yb = g["next_ratio"].to_numpy(), g["big_worse"].to_numpy()
    row = {"outcome_q": q, "period": g["period"].iloc[0], "banks": len(g), "train_quarters": int(g["train_quarters"].iloc[0]),
           "rise_rate": yb.mean(), "MAE persistence": np.mean(np.abs(y - g["ncl_ratio"])),
           "P@100 current ratio": precision_at(yb, g["ncl_ratio"].to_numpy()),
           "AP current ratio": average_precision_score(yb, g["ncl_ratio"])}
    for name in SETS:
        row[f"MAE {name}"] = np.mean(np.abs(y - g[f"forecast: {name}"]))
        row[f"P@100 {name}"] = precision_at(yb, g[f"P: {name}"].to_numpy())
        row[f"AP {name}"] = average_precision_score(yb, g[f"P: {name}"])
    q_rows.append(row)
bq = pd.DataFrame(q_rows)
for name in SETS:
    bq[f"MAE gain vs persistence (%) {name}"] = (1 - bq[f"MAE {name}"] / bq["MAE persistence"]) * 100
sector_all = sector["All banks"] if "All banks" in sector.columns else sector.iloc[:, 0]
bq["sector_ratio_rose"] = bq["outcome_q"].map(sector_all.diff() > 0)
bq.to_csv(os.path.join(pdir, "backtest_by_quarter.csv"), index=False)

per = bq.groupby("period").mean(numeric_only=True)
res["backtest"] = {
    "quarters": len(bq), "first": quarters[0], "last": quarters[-1],
    "quarters_model_beats_persistence_MAE": int((bq["MAE Financial"] < bq["MAE persistence"]).sum()),
    "mean_MAE_gain_pct": float(bq["MAE gain vs persistence (%) Financial"].mean()),
    "by_period_MAE_gain_pct": per["MAE gain vs persistence (%) Financial"].round(2).to_dict(),
    "by_period_rise_rate": per["rise_rate"].round(4).to_dict(),
    "by_period_P100_classifier": per["P@100 Financial"].round(3).to_dict(),
    "by_period_P100_current_ratio": per["P@100 current ratio"].round(3).to_dict(),
    "quarters_classifier_beats_ratio_P100": int((bq["P@100 Financial"] > bq["P@100 current ratio"]).sum()),
    "quarters_classifier_ties_ratio_P100": int((bq["P@100 Financial"] == bq["P@100 current ratio"]).sum()),
    "quarters_classifier_beats_ratio_AP": int((bq["AP Financial"] > bq["AP current ratio"]).sum()),
    "rising_sector_quarters": int(bq["sector_ratio_rose"].sum()),
    "MAE_gain_pct_rising_vs_other": bq.groupby("sector_ratio_rose")["MAE gain vs persistence (%) Financial"].mean().round(2).to_dict(),
}
# the deteriorating banks themselves: error of persistence vs model among banks that rose 0.5 pp or more
d = bt[bt["big_worse"] == 1]
res["backtest"]["deteriorating_banks_MAE"] = {
    "persistence": float(np.mean(np.abs(d["next_ratio"] - d["ncl_ratio"]))),
    "model": float(np.mean(np.abs(d["next_ratio"] - d["forecast: Financial"]))),
    "n": len(d)}
log("backtest summary done")

# ------------------------------------------------ (b) incremental value of text, by subgroup
rng = np.random.default_rng(SEED)
B = 500


def text_effect(g, base, plus):
    """Change from adding text: MAE (%), and average precision (difference), with 95% intervals
    from resampling banks (all of a bank's quarters stay together)."""
    banks = g["CERT"].unique()
    idx_by_bank = g.groupby("CERT").indices
    def stats(ix):
        h = g.iloc[ix]
        m0 = np.mean(np.abs(h["next_ratio"] - h[f"forecast: {base}"]))
        m1 = np.mean(np.abs(h["next_ratio"] - h[f"forecast: {plus}"]))
        if h["big_worse"].sum() == 0:
            return (m1 / m0 - 1) * 100, np.nan
        ap0 = average_precision_score(h["big_worse"], h[f"P: {base}"])
        ap1 = average_precision_score(h["big_worse"], h[f"P: {plus}"])
        return (m1 / m0 - 1) * 100, ap1 - ap0
    point = stats(np.arange(len(g)))
    boots = []
    for _ in range(B):
        pick = rng.choice(banks, size=len(banks), replace=True)
        boots.append(stats(np.concatenate([idx_by_bank[b] for b in pick])))
    boots = np.array(boots)
    lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)
    return {"MAE_change_pct": point[0], "MAE_lo": lo[0], "MAE_hi": hi[0],
            "AP_change": point[1], "AP_lo": lo[1], "AP_hi": hi[1]}


sub_rows = []
groups = [("All banks", bt)] + \
         [(f"Size: {k}", bt[bt["size3"] == k]) for k in ["Under $1B", "$1B-$10B", "Over $10B"]] + \
         [(f"Loans: {k}", g) for k, g in bt.groupby("loan_type")] + \
         [(f"Period: {k}", g) for k, g in bt.groupby("period")]
for label, g in groups:
    for base, plus in [("Financial", "Financial + text"),
                       ("Financial + sector + macro", "Financial + sector + macro + text")]:
        r = text_effect(g.reset_index(drop=True), base, plus)
        sub_rows.append({"group": label, "comparison": f"{plus} vs {base}", "pairs": len(g),
                         "banks": g["CERT"].nunique(), "rises": int(g["big_worse"].sum()), **r})
    log(f"text effect {label} done")
sub = pd.DataFrame(sub_rows)
sub.to_csv(os.path.join(pdir, "text_increment_by_subgroup.csv"), index=False)
main = sub[sub["comparison"] == "Financial + text vs Financial"]
res["text_increment"] = {
    "groups": len(main),
    "groups_MAE_lower_with_text_CI_below_0": int((main["MAE_hi"] < 0).sum()),
    "groups_MAE_higher_with_text_CI_above_0": int((main["MAE_lo"] > 0).sum()),
    "groups_AP_higher_with_text_CI_above_0": int((main["AP_lo"] > 0).sum()),
    "groups_AP_lower_with_text_CI_below_0": int((main["AP_hi"] < 0).sum()),
    "all_banks": main[main["group"] == "All banks"].iloc[0][["MAE_change_pct", "MAE_lo", "MAE_hi", "AP_change", "AP_lo", "AP_hi"]].astype(float).round(4).to_dict(),
}

# ------------------------------------------------ (c) threshold choice and (d) occurrence x size
train = pd.concat([pairs[pairs["split"] == "train"], pairs[pairs["split"] == "validation"]],
                  ignore_index=True)       # same rows and row order as step 8's final fit (early stopping holds out 10% by row)
test = pairs[pairs["split"].isin(["test", "extra_2026Q3"])].reset_index(drop=True)
chg = train["next_change"]
res["threshold_context"] = {
    "share_train_changes_ge_0.5": float((chg >= 0.5).mean()),
    "percentile_of_0.5_in_train_changes": float((chg < 0.5).mean() * 100),
    "median_ratio_train": float(train["ncl_ratio"].median()),
}
size_sd = train.groupby("size3")["next_change"].std()          # training-period spread of changes by size
thr_rows = []
defs = {"Rise >= 0.25 pp": lambda d: d["next_change"] >= 0.25,
        "Rise >= 0.5 pp (used)": lambda d: d["next_change"] >= 0.5,
        "Rise >= 1.0 pp": lambda d: d["next_change"] >= 1.0,
        "Rise >= 2 SD of its size group": lambda d: d["next_change"] >= 2 * d["size3"].map(size_sd)}
for name, rule in defs.items():
    ytr, yte = rule(train).astype(int), rule(test).astype(int)
    p = classifier().fit(train[FIN], ytr).predict_proba(test[FIN])[:, 1]
    ap_c, ap_r, p_c, p_r = [], [], [], []
    for q, ix in test.groupby("outcome_q").groups.items():
        y = yte[ix].to_numpy()
        ap_c.append(average_precision_score(y, p[ix])); ap_r.append(average_precision_score(y, test.loc[ix, "ncl_ratio"]))
        p_c.append(precision_at(y, p[ix])); p_r.append(precision_at(y, test.loc[ix, "ncl_ratio"].to_numpy()))
    big_share = test.loc[yte == 1, "ASSET"].ge(1_000_000).mean()
    thr_rows.append({"definition": name, "test_rate": yte.mean(), "banks_per_quarter": yte.sum() / test["outcome_q"].nunique(),
                     "share_over_1B": big_share, "AP classifier": np.mean(ap_c), "AP current ratio": np.mean(ap_r),
                     "P@100 classifier": np.mean(p_c), "P@100 current ratio": np.mean(p_r),
                     "lift P@100 classifier": np.mean(p_c) / yte.mean()})
thr = pd.DataFrame(thr_rows)
thr.to_csv(os.path.join(pdir, "threshold_definitions.csv"), index=False)
log("threshold definitions done")

# (d) occurrence: P(rise >= 0.5 pp); size: expected rise among banks that rose, fitted on those banks only
p_occ = classifier().fit(train[FIN], train["big_worse"]).predict_proba(test[FIN])[:, 1]
rose = train[train["big_worse"] == 1]
size_model = HistGradientBoostingRegressor(loss="absolute_error", learning_rate=0.05, max_iter=500, max_leaf_nodes=15,
                                           min_samples_leaf=50, l2_regularization=1.0, early_stopping=True,
                                           random_state=SEED).fit(rose[FIN], rose["next_change"])
size_pred = size_model.predict(test[FIN])
test_rose = test["big_worse"] == 1
res["occurrence_size"] = {
    "size_MAE_model_on_test_rises": float(np.mean(np.abs(test.loc[test_rose, "next_change"] - size_pred[test_rose]))),
    "size_MAE_train_median_on_test_rises": float(np.mean(np.abs(test.loc[test_rose, "next_change"] - rose["next_change"].median()))),
    "train_median_rise_size": float(rose["next_change"].median()),
}
rank_scores = {"P(rise) only": p_occ, "P(rise) x expected size": p_occ * size_pred,
               "Current ratio": test["ncl_ratio"].to_numpy()}
cap_rows = []
for name, sc in rank_scores.items():
    vals = []
    for q, ix in test.groupby("outcome_q").groups.items():
        ix = np.asarray(ix)
        g = test.loc[ix]
        rise_amt = np.where(g["big_worse"] == 1, g["next_change"], 0.0)   # deterioration "volume" of each bank
        order = np.argsort(-sc[ix], kind="stable")[:100]
        vals.append({"P@100": g["big_worse"].to_numpy()[order].mean(),
                     "share_of_deterioration_volume_in_top100": rise_amt[order].sum() / rise_amt.sum()})
    v = pd.DataFrame(vals).mean()
    cap_rows.append({"ranking": name, **v.to_dict()})
cap = pd.DataFrame(cap_rows)
cap.to_csv(os.path.join(pdir, "occurrence_size_ranking.csv"), index=False)
res["occurrence_size"]["ranking"] = cap.set_index("ranking").round(4).to_dict("index")
log("occurrence x size done")

# ------------------------------------------------ figure: backtest by quarter
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
x = np.arange(len(bq))
for a in ax:
    for i, p in enumerate(bq["period"]):
        if p != "Other quarters":
            a.axvspan(i - 0.5, i + 0.5, color="#f3d9c4" if "stress" in p else "#e3e8ef", lw=0)
ax[0].axhline(0, color="black", lw=0.8)
ax[0].plot(x, bq["MAE gain vs persistence (%) Financial"], "o-", color="#1f4e79", label="Financial only")
ax[0].plot(x, bq["MAE gain vs persistence (%) Financial + text"], "s--", color="#c55a11", ms=4, label="Financial + text")
ax[0].set_ylabel("MAE improvement over persistence (%)")
ax[0].set_title("Forecast accuracy: boosting (absolute error) vs 'no change'", fontsize=10, loc="left")
ax[1].plot(x, bq["P@100 Financial"] * 100, "o-", color="#1f4e79", label="Classifier, financial only")
ax[1].plot(x, bq["P@100 Financial + text"] * 100, "s--", color="#c55a11", ms=4, label="Classifier, financial + text")
ax[1].plot(x, bq["P@100 current ratio"] * 100, "^:", color="#548235", label="Sort by current ratio")
ax[1].plot(x, bq["rise_rate"] * 100, color="grey", lw=1, label="Random list (base rate)")
ax[1].set_ylabel("% of top 100 banks that rose 0.5 pp or more")
ax[1].set_title("Watchlist precision, top 100 banks", fontsize=10, loc="left")
for a in ax:
    a.set_xticks(x)
    a.set_xticklabels(bq["outcome_q"], rotation=60, fontsize=8)
    a.spines[["top", "right"]].set_visible(False)
    a.legend(fontsize=8, frameon=False)
fig.text(0.01, 0.005, "Shaded: orange = 2023 banking stress (outcome quarters 2023 Q1-Q2); blue = 2025 tariff uncertainty (2025 Q2-Q3). "
         "Each quarter uses models refitted only on earlier outcomes.", fontsize=8, color="#444")
fig.tight_layout(rect=(0, 0.04, 1, 1))
for ext in ["svg", "pdf", "png"]:
    fig.savefig(os.path.join(fdir, f"fig_backtest_by_quarter.{ext}"), dpi=200 if ext == "png" else None)
plt.close(fig)

# ------------------------------------------------ figure: text increment by subgroup
m = main.iloc[::-1].reset_index(drop=True)
fig, ax = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
for a, col, lo, hi, lab in [(ax[0], "MAE_change_pct", "MAE_lo", "MAE_hi", "Change in MAE from adding text (%)\n(negative = text helps)"),
                            (ax[1], "AP_change", "AP_lo", "AP_hi", "Change in average precision from adding text\n(positive = text helps)")]:
    a.errorbar(m[col], np.arange(len(m)), xerr=[m[col] - m[lo], m[hi] - m[col]], fmt="o", color="#1f4e79", capsize=3)
    a.axvline(0, color="black", lw=0.8)
    a.set_xlabel(lab, fontsize=9)
    a.spines[["top", "right"]].set_visible(False)
ax[0].set_yticks(np.arange(len(m)))
ax[0].set_yticklabels([f"{g}  (n={n:,})".replace("$", r"\$") for g, n in zip(m["group"], m["pairs"])], fontsize=8)
ax[1].xaxis.set_major_locator(plt.MaxNLocator(5))
fig.suptitle("Does adding FOMC text to the financial-only model help? 18 backtest quarters, 95% intervals from resampling banks",
             fontsize=10, x=0.01, ha="left")
fig.tight_layout()
for ext in ["svg", "pdf", "png"]:
    fig.savefig(os.path.join(fdir, f"fig_text_increment_subgroups.{ext}"), dpi=200 if ext == "png" else None)
plt.close(fig)

with open(os.path.join(pdir, "results_step14.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=str)
pd.set_option("display.width", 250)
print(bq[["outcome_q", "period", "rise_rate", "MAE gain vs persistence (%) Financial", "MAE gain vs persistence (%) Financial + text",
          "P@100 Financial", "P@100 Financial + text", "P@100 current ratio"]].round(3).to_string())
print(main.round(3).to_string())
print(thr.round(3).to_string())
print(cap.round(3).to_string())
print(json.dumps(res, indent=1, default=str))
log("done")
