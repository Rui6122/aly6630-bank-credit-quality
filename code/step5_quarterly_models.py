"""Step 5: (a) prediction-point table, (b) quarter-level text vs sector credit
quality, (c) feature relevance on training data, (d) persistence vs random forest
with and without text.
Run:  python step5_quarterly_models.py <project folder>
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.pipeline import make_pipeline

project = sys.argv[1]
pdir = os.path.join(project, "data", "processed")
res = {}
text_q = pd.read_csv(os.path.join(pdir, "text_quarterly_all.csv"))
manifest = pd.read_csv(os.path.join(pdir, "minutes_manifest.csv"), parse_dates=["release_date"])
manifest["release_q"] = manifest["release_date"].dt.to_period("Q").astype(str)
TEXT = ["unc_per1k", "weak_adj_per1k", "credit_per1k", "fb_neg_share", "tfidf_svd2"]

# ---------------------------------------------------------- (a) prediction point
rows = []
for q in text_q["release_q"]:
    qend = pd.Period(q, "Q").end_time.normalize()
    pp = qend + pd.Timedelta(days=60)
    used = manifest[manifest["release_q"] == q]
    later = manifest[(manifest["release_date"] > qend) & (manifest["release_date"] <= pp)]
    rows.append({"feature_quarter": q, "quarter_end": qend.date(),
                 "call_report_due": (qend + pd.Timedelta(days=30)).date(),
                 "foreign_office_due": (qend + pd.Timedelta(days=35)).date(),
                 "prediction_point": pp.date(), "minutes_used": len(used),
                 "last_minutes_release": used["release_date"].max().date(),
                 "days_minutes_before_point": int((pp - used["release_date"].max()).days),
                 "minutes_released_after_qend_not_used": len(later)})
timing = pd.DataFrame(rows)
timing.to_csv(os.path.join(pdir, "prediction_point_table.csv"), index=False)
res["timing_min_days_minutes_before_point"] = int(timing["days_minutes_before_point"].min())
res["timing_all_minutes_before_qend"] = bool((pd.to_datetime(timing["last_minutes_release"])
                                              <= pd.to_datetime(timing["quarter_end"])).all())

# ---------------------------------------------------------- (b) text vs sector, by lag
sector = pd.read_csv(os.path.join(pdir, "sector_ratio_by_group.csv"))
wide = sector.pivot(index="quarter", columns="group", values="sector_ratio")
quarters = list(wide.index)
rng = np.random.default_rng(6630)
lag_rows = []
for group in ["All banks", "Under $1B", "$1B-$10B", "Over $10B"]:
    for k in [1, 2, 3, 4]:
        xs, ys = [], []
        for _, r in text_q.iterrows():
            t = r["release_q"]
            if t in quarters and quarters.index(t) + k < len(quarters):
                xs.append(r[TEXT].values.astype(float))
                ys.append(wide.loc[quarters[quarters.index(t) + k], group] - wide.loc[t, group])
        xs, ys = np.array(xs), np.array(ys)
        for j, m in enumerate(TEXT):
            rho = spearmanr(xs[:, j], ys).statistic
            perm = [spearmanr(rng.permutation(xs[:, j]), ys).statistic for _ in range(2000)]
            p = (np.sum(np.abs(perm) >= abs(rho)) + 1) / (len(perm) + 1)
            lag_rows.append({"group": group, "lag": k, "measure": m, "n_quarters": len(ys),
                             "spearman": rho, "perm_p": p})
lags = pd.DataFrame(lag_rows)
lags.to_csv(os.path.join(pdir, "text_sector_lag_correlations.csv"), index=False)
res["lag_tests"] = len(lags)
res["lag_tests_p_below_05"] = int((lags["perm_p"] < 0.05).sum())
res["lag_strongest"] = lags.reindex(lags["spearman"].abs().sort_values(ascending=False).index).head(8).round(3).to_dict(orient="records")

# ---------------------------------------------------------- (c) feature relevance
pairs = pd.read_csv(os.path.join(pdir, "bank_pairs_with_features.csv"))
pairs = pairs.merge(text_q[["release_q"] + TEXT], left_on="quarter", right_on="release_q", how="left")
FIN = ["ncl_ratio", "ncl_change", "ncl_vol4", "worse_streak", "ROA", "asset_growth",
       "deposit_growth", "loan_growth", "equity_to_assets", "loans_to_assets",
       "deposits_to_assets", "log_assets"]
train = pairs[pairs["split"] == "train"]
val = pairs[pairs["split"] == "validation"]
test = pairs[pairs["split"] == "test"]
extra = pairs[pairs["split"] == "extra_2026Q3"]
res["text_missing_in_pairs"] = int(pairs[TEXT].isna().any(axis=1).sum())

# Spearman with next-quarter change, raw and after removing the current-ratio effect
decile = pd.qcut(train["ncl_ratio"].rank(method="first"), 10, labels=False)
resid = train["next_change"] - train.groupby(decile)["next_change"].transform("mean")
rel = []
for f in FIN + TEXT:
    ok = train[f].notna()
    rel.append({"feature": f, "spearman_next_change": spearmanr(train.loc[ok, f], train.loc[ok, "next_change"]).statistic,
                "spearman_beyond_current_ratio": spearmanr(train.loc[ok, f], resid[ok]).statistic})
rel = pd.DataFrame(rel).set_index("feature")
imp = SimpleImputer(strategy="median").fit(train[FIN + TEXT])          # fitted on training rows only
sample = train.sample(20000, random_state=6630)
mi = mutual_info_regression(imp.transform(sample[FIN + TEXT]), sample["next_change"], random_state=6630)
rel["mutual_info"] = mi

# ---------------------------------------------------------- (d) models
def rf(leaf):
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestRegressor(n_estimators=300, min_samples_leaf=leaf, max_features=0.5,
                                               random_state=6630, n_jobs=-1))


def errors(df, pred, label):
    e = df["next_ratio"].to_numpy() - pred
    out = pd.DataFrame({"outcome_q": df["outcome_q"].to_numpy(), "abs": np.abs(e), "sq": e ** 2,
                        "size_group": df["size_group"].to_numpy()})
    g = out.groupby("outcome_q").agg(MAE=("abs", "mean"), RMSE=("sq", lambda s: np.sqrt(s.mean())), n=("abs", "size"))
    g["model"] = label
    return g.reset_index(), out.assign(model=label)


# choose min_samples_leaf on the validation year with the financial-only model
choice = {}
for leaf in [50, 200]:
    m = rf(leaf).fit(train[FIN], train["next_change"])
    choice[leaf] = float(np.mean(np.abs(val["next_ratio"] - (val["ncl_ratio"] + m.predict(val[FIN])))))
leaf = min(choice, key=choice.get)
res["leaf_choice_val_mae"] = choice
res["leaf_chosen"] = leaf

specs = {"Current ratio only (RF)": ["ncl_ratio"], "Financial (RF)": FIN, "Financial + text (RF)": FIN + TEXT}
tables, details = [], []
for stage, fit_df, eval_dfs in [("validation", train, [val]),
                                ("test", pd.concat([train, val]), [test, extra])]:
    for ev in eval_dfs:
        t, d = errors(ev, ev["ncl_ratio"].to_numpy(), "Persistence")
        tables.append(t.assign(stage=stage)); details.append(d.assign(stage=stage))
    for label, cols in specs.items():
        m = rf(leaf).fit(fit_df[cols], fit_df["next_change"])
        for ev in eval_dfs:
            t, d = errors(ev, ev["ncl_ratio"].to_numpy() + m.predict(ev[cols]), label)
            tables.append(t.assign(stage=stage)); details.append(d.assign(stage=stage))
        if label == "Financial + text (RF)" and stage == "validation":
            pi = permutation_importance(m, val[cols], val["next_change"], scoring="neg_mean_absolute_error",
                                        n_repeats=3, random_state=6630, n_jobs=-1)
            rel["rf_permutation_importance_val"] = pd.Series(pi.importances_mean, index=cols)
model_q = pd.concat(tables, ignore_index=True)
model_q.to_csv(os.path.join(pdir, "model_errors_by_quarter.csv"), index=False)
det = pd.concat(details, ignore_index=True)
overall = det.groupby(["stage", "model"]).agg(MAE=("abs", "mean"), RMSE=("sq", lambda s: np.sqrt(s.mean())), n=("abs", "size"))
by_size = det[det["stage"] == "test"].groupby(["size_group", "model"], observed=True)["abs"].mean().unstack()
overall.to_csv(os.path.join(pdir, "model_errors_overall.csv"))
by_size.to_csv(os.path.join(pdir, "model_errors_test_by_size.csv"))
rel.to_csv(os.path.join(pdir, "feature_relevance.csv"))

res["model_overall"] = overall.round(4).reset_index().to_dict(orient="records")
res["model_by_quarter"] = model_q.round(4).to_dict(orient="records")
res["model_test_by_size"] = by_size.round(4).to_dict(orient="index")
res["relevance"] = rel.round(4).to_dict(orient="index")
with open(os.path.join(pdir, "results_step5.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=str)

print(timing.to_string())
print("\nlag tests:", len(lags), "| p<0.05:", res["lag_tests_p_below_05"])
print(lags.sort_values("perm_p").head(12).round(3).to_string())
print("\nfeature relevance:\n", rel.round(4).to_string())
print("\nleaf choice:", choice, "->", leaf)
print("\noverall:\n", overall.round(4).to_string())
print("\nby quarter:\n", model_q.pivot_table(index=["stage", "outcome_q"], columns="model", values="MAE").round(4).to_string())
print("\ntest by size (MAE):\n", by_size.round(4).to_string())
