"""Step 8: forecasting experiments asked for in the instructor's feedback on the draft.
  point 5  more models: ridge and lasso regression, gradient boosting, and a wider
           random-forest search, all compared with persistence;
  point 3  other targets: log of the next ratio, and a two-part model (is the next
           ratio zero? if not, how large?);
  point 4  why persistence wins on MAE: errors for stable, improving, and worsening banks,
           and a boosting model trained on absolute error;
  points 1-2  imputation and volatility choices, measured by forecast error;
  point 9  ranking: do the models put the banks that worsen substantially at the top?
  point 8  bank level: do text features help beyond sector trends and macro indicators?
Training uses outcome quarters 2021 Q2-2024 Q4, validation 2025 (model choices), and the
test 2026 Q1-Q3 (models refitted on training + validation, used once).
Run:  python step8_models.py <project folder>
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from bank_text_tools import macro_quarterly

project = sys.argv[1]
pdir = os.path.join(project, "data", "processed")
SEED = 6630
T0 = time.time()
FIN = ["ncl_ratio", "ncl_change", "ncl_vol4", "worse_streak", "ROA", "asset_growth",
       "deposit_growth", "loan_growth", "equity_to_assets", "loans_to_assets",
       "deposits_to_assets", "log_assets"]
TEXT = ["unc_per1k", "weak_adj_per1k", "credit_per1k", "fb_neg_share", "tfidf_svd2"]
MACRO = ["unemp", "unemp_change", "gdp_growth", "fedfunds", "term_spread", "credit_spread"]
SECTOR = ["sec_ratio", "sec_change1", "sec_change4"]
BIG = 0.5          # "substantial deterioration": the ratio rises by 0.5 percentage point or more
res = {}


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


# ------------------------------------------------ data: bank pairs + sector, macro, text features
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
vol_alt = pd.read_csv(os.path.join(pdir, "volatility_alternatives.csv"))
pairs = pairs.merge(vol_alt, on=["CERT", "quarter"], how="left", validate="one_to_one")
pairs["big_worse"] = (pairs["next_change"] >= BIG).astype(int)
train = pairs[pairs["split"] == "train"].reset_index(drop=True)
val = pairs[pairs["split"] == "validation"].reset_index(drop=True)
test = pairs[pairs["split"].isin(["test", "extra_2026Q3"])].reset_index(drop=True)
trval = pd.concat([train, val], ignore_index=True)
res["rows"] = {"train": len(train), "validation": len(val), "test": len(test)}
res["big_worse_rate"] = {k: float(d["big_worse"].mean()) for k, d in [("train", train), ("validation", val), ("test", test)]}
res["missing_after_merge"] = {c: int(pairs[c].isna().sum()) for c in SECTOR + TEXT + MACRO}


# ------------------------------------------------ model builders
def rf(leaf=200, mf=0.5, trees=300):
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestRegressor(n_estimators=trees, min_samples_leaf=leaf, max_features=mf,
                                               random_state=SEED, n_jobs=-1))


def hgb(loss="squared_error", leaves=31, leaf=200):
    return HistGradientBoostingRegressor(loss=loss, learning_rate=0.05, max_iter=500, max_leaf_nodes=leaves,
                                         min_samples_leaf=leaf, l2_regularization=1.0, early_stopping=True,
                                         validation_fraction=0.1, n_iter_no_change=20, random_state=SEED)


class Clipper(TransformerMixin, BaseEstimator):
    """Limit each feature to its 0.5th-99.5th training percentiles (for the linear models,
    which extreme values would otherwise dominate)."""
    def fit(self, X, y=None):
        self.lo_, self.hi_ = np.nanpercentile(X, 0.5, axis=0), np.nanpercentile(X, 99.5, axis=0)
        return self

    def transform(self, X):
        return np.clip(X, self.lo_, self.hi_)


def linear(model):
    return make_pipeline(Clipper(), SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), model)


def fit_predict(make, cols, target="next_change", fit_df=None, eval_dfs=None):
    m = make().fit(fit_df[cols].to_numpy(dtype=float), fit_df[target].to_numpy(dtype=float))
    return m, [m.predict(d[cols].to_numpy(dtype=float)) for d in eval_dfs]


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


# ------------------------------------------------ point 5: model choices on the validation year
yv = val["next_ratio"].to_numpy()
search = []
for leaf in [20, 50, 100, 200, 500]:
    for mf in [0.33, 0.5, 1.0]:
        _, (pv,) = fit_predict(lambda: rf(leaf, mf, trees=150), FIN, fit_df=train, eval_dfs=[val])
        search.append({"model": "Random forest", "setting": f"leaf={leaf}, max_features={mf}",
                       "val_MAE": mae(yv, val["ncl_ratio"] + pv), "val_RMSE": rmse(yv, val["ncl_ratio"] + pv),
                       "params": (leaf, mf)})
log("RF search done")
for a in [0.1, 1, 10, 100, 1000]:
    _, (pv,) = fit_predict(lambda: linear(Ridge(alpha=a)), FIN, fit_df=train, eval_dfs=[val])
    search.append({"model": "Ridge", "setting": f"alpha={a}", "val_MAE": mae(yv, val["ncl_ratio"] + pv),
                   "val_RMSE": rmse(yv, val["ncl_ratio"] + pv), "params": a})
for a in [0.0001, 0.001, 0.01, 0.1]:
    _, (pv,) = fit_predict(lambda: linear(Lasso(alpha=a, max_iter=5000)), FIN, fit_df=train, eval_dfs=[val])
    search.append({"model": "Lasso", "setting": f"alpha={a}", "val_MAE": mae(yv, val["ncl_ratio"] + pv),
                   "val_RMSE": rmse(yv, val["ncl_ratio"] + pv), "params": a})
for loss, name in [("squared_error", "Boosting (squared error)"), ("absolute_error", "Boosting (absolute error)")]:
    for leaves in [15, 31, 63]:
        for leaf in [50, 200]:
            _, (pv,) = fit_predict(lambda: hgb(loss, leaves, leaf), FIN, fit_df=train, eval_dfs=[val])
            search.append({"model": name, "setting": f"max_leaf_nodes={leaves}, min_samples_leaf={leaf}",
                           "val_MAE": mae(yv, val["ncl_ratio"] + pv), "val_RMSE": rmse(yv, val["ncl_ratio"] + pv),
                           "params": (leaves, leaf)})
log("linear + boosting search done")
search = pd.DataFrame(search)
# squared-error models are chosen by validation RMSE (what they minimize), the absolute-error
# model by validation MAE; ridge/lasso by RMSE as well
best = {}
for name, g in search.groupby("model"):
    key = "val_MAE" if "absolute" in name else "val_RMSE"
    best[name] = g.loc[g[key].idxmin()]
search.drop(columns="params").to_csv(os.path.join(pdir, "model_search_validation.csv"), index=False)
res["chosen"] = {k: v["setting"] for k, v in best.items()}

leaf_rf, mf_rf = best["Random forest"]["params"]
MODELS = {
    "Ridge": lambda: linear(Ridge(alpha=best["Ridge"]["params"])),
    "Lasso": lambda: linear(Lasso(alpha=best["Lasso"]["params"], max_iter=5000)),
    "Random forest": lambda: rf(leaf_rf, mf_rf),
    "Boosting (squared error)": lambda: hgb("squared_error", *best["Boosting (squared error)"]["params"]),
    "Boosting (absolute error)": lambda: hgb("absolute_error", *best["Boosting (absolute error)"]["params"]),
}
preds = {"validation": pd.DataFrame({"Persistence": val["ncl_ratio"]}),
         "test": pd.DataFrame({"Persistence": test["ncl_ratio"]})}
change_preds = {"validation": {}, "test": {}}
fitted = {}
for name, make in MODELS.items():
    _, (pv,) = fit_predict(make, FIN, fit_df=train, eval_dfs=[val])
    m, (pt,) = fit_predict(make, FIN, fit_df=trval, eval_dfs=[test])
    fitted[name] = m
    preds["validation"][name] = val["ncl_ratio"] + pv
    preds["test"][name] = test["ncl_ratio"] + pt
    change_preds["validation"][name], change_preds["test"][name] = pv, pt
    log(f"final {name} done")
lasso = fitted["Lasso"].steps[-1][1]
names_ind = FIN + [f"missing_{FIN[i]}" for i in fitted["Lasso"].steps[1][1].indicator_.features_]
res["lasso_coefficients"] = dict(zip(names_ind, np.round(lasso.coef_, 5).tolist()))
res["lasso_nonzero"] = int(np.sum(lasso.coef_ != 0))

# ------------------------------------------------ point 3: other targets
for d in (train, val, test, trval):
    d["log_next"] = np.log1p(d["next_ratio"])
    d["is_zero"] = (d["next_ratio"] == 0).astype(int)
p_leaves, p_leaf = best["Boosting (squared error)"]["params"]
for stage, fit_df, ev in [("validation", train, val), ("test", trval, test)]:
    # (a) predict log(1 + next ratio) directly, then transform back
    m = hgb("squared_error", p_leaves, p_leaf).fit(fit_df[FIN], fit_df["log_next"])
    preds[stage]["Log target (boosting)"] = np.expm1(m.predict(ev[FIN])).clip(min=0)
    # (b) two parts: chance that the next ratio is zero, and its size when it is not
    clf = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=500, max_leaf_nodes=p_leaves,
                                         min_samples_leaf=p_leaf, l2_regularization=1.0, early_stopping=True,
                                         random_state=SEED).fit(fit_df[FIN], fit_df["is_zero"])
    pos = fit_df[fit_df["next_ratio"] > 0]
    size = hgb("squared_error", p_leaves, p_leaf).fit(pos[FIN], np.log(pos["next_ratio"]))
    p0 = clf.predict_proba(ev[FIN])[:, 1]
    preds[stage]["Two-part (zero? then size)"] = np.where(p0 >= 0.5, 0.0, np.exp(size.predict(ev[FIN])))
    if stage == "test":
        res["two_part_zero_auc_test"] = float(roc_auc_score(ev["is_zero"], p0))
        res["two_part_predicted_zero_share_test"] = float((p0 >= 0.5).mean())
        res["actual_zero_share_test"] = float(ev["is_zero"].mean())
log("point 3 done")

# overall and per-quarter errors for all forecasts
rows, qrows = [], []
for stage, ev in [("validation", val), ("test", test)]:
    y = ev["next_ratio"].to_numpy()
    for name in preds[stage].columns:
        p = preds[stage][name].to_numpy()
        rows.append({"stage": stage, "model": name, "MAE": mae(y, p), "RMSE": rmse(y, p),
                     "MedAE": float(np.median(np.abs(y - p))), "n": len(y)})
        for q, idx in ev.groupby("outcome_q").groups.items():
            qrows.append({"stage": stage, "outcome_q": q, "model": name, "MAE": mae(y[idx], p[idx]),
                          "RMSE": rmse(y[idx], p[idx])})
overall = pd.DataFrame(rows)
overall.to_csv(os.path.join(pdir, "model_comparison_overall.csv"), index=False)
byq = pd.DataFrame(qrows)
byq.to_csv(os.path.join(pdir, "model_comparison_by_quarter.csv"), index=False)
wins = byq.pivot_table(index=["stage", "outcome_q"], columns="model", values="MAE")
res["quarters_where_beats_persistence_MAE"] = {m: int((wins[m] < wins["Persistence"]).sum()) for m in wins.columns if m != "Persistence"}
wins_r = byq.pivot_table(index=["stage", "outcome_q"], columns="model", values="RMSE")
res["quarters_where_beats_persistence_RMSE"] = {m: int((wins_r[m] < wins_r["Persistence"]).sum()) for m in wins_r.columns if m != "Persistence"}

# ------------------------------------------------ point 4: where the errors come from
both = pd.concat([val.assign(stage="validation"), test.assign(stage="test")], ignore_index=True)
allp = pd.concat([preds["validation"], preds["test"]], ignore_index=True)
both["group"] = pd.cut(both["next_change"], [-np.inf, -0.1, 0.1, BIG, np.inf], right=False,
                       labels=["Improved (fell 0.1 pp or more)", "Stable (within 0.1 pp)",
                               "Worsened 0.1-0.5 pp", "Worsened 0.5 pp or more"])
err_rows = []
for name in ["Persistence", "Ridge", "Random forest", "Boosting (squared error)", "Boosting (absolute error)",
             "Two-part (zero? then size)"]:
    e = (both["next_ratio"] - allp[name]).abs()
    for gname, idx in both.groupby("group", observed=True).groups.items():
        err_rows.append({"model": name, "group": gname, "pairs": len(idx), "share_of_pairs": len(idx) / len(both),
                         "MAE": float(e[idx].mean()), "share_of_total_abs_error": float(e[idx].sum() / e.sum())})
    err_rows.append({"model": name, "group": "All", "pairs": len(both), "share_of_pairs": 1.0,
                     "MAE": float(e.mean()), "share_of_total_abs_error": 1.0})
err_groups = pd.DataFrame(err_rows)
err_groups.to_csv(os.path.join(pdir, "errors_by_change_group.csv"), index=False)
ch = both["next_change"]
res["change_distribution_heldout"] = {"exactly_zero_pct": float((ch == 0).mean() * 100),
                                      "abs_below_0.1_pct": float((ch.abs() < 0.1).mean() * 100),
                                      "median": float(ch.median()), "mean": float(ch.mean())}
rf_change = np.concatenate([change_preds["validation"]["Random forest"], change_preds["test"]["Random forest"]])
abs_change = np.concatenate([change_preds["validation"]["Boosting (absolute error)"],
                             change_preds["test"]["Boosting (absolute error)"]])
res["predicted_change"] = {
    "rf_abs_mean": float(np.mean(np.abs(rf_change))), "rf_abs_below_0.01_pct": float(np.mean(np.abs(rf_change) < 0.01) * 100),
    "abs_loss_abs_mean": float(np.mean(np.abs(abs_change))),
    "abs_loss_abs_below_0.01_pct": float(np.mean(np.abs(abs_change) < 0.01) * 100)}
# error quantiles (distribution of absolute errors)
qs = [0.25, 0.5, 0.75, 0.9, 0.99]
res["abs_error_quantiles"] = {name: np.quantile((both["next_ratio"] - allp[name]).abs(), qs).round(4).tolist()
                              for name in ["Persistence", "Random forest", "Boosting (absolute error)", "Ridge"]}
# mean reversion: residual of persistence = actual change, by current-ratio band
both["band"] = pd.cut(both["ncl_ratio"], [-0.01, 0, 0.5, 1, 2, 5, np.inf],
                      labels=["0", "0-0.5", "0.5-1", "1-2", "2-5", "over 5"])
band = both.groupby("band", observed=True).agg(pairs=("next_change", "size"), mean_change=("next_change", "mean"),
                                               median_change=("next_change", "median"))
for name in ["Persistence", "Random forest", "Boosting (absolute error)"]:
    band[f"MAE {name}"] = (both["next_ratio"] - allp[name]).abs().groupby(both["band"], observed=True).mean()
band.to_csv(os.path.join(pdir, "errors_by_current_ratio.csv"))
log("point 4 done")

# ------------------------------------------------ points 1-2: imputation and volatility choices
def rf_with(fit_df, eval_df, cols, pre=None):
    """Draft random forest (leaf 200, half the features) after a given preparation."""
    Xf, Xe = fit_df[cols].to_numpy(dtype=float), eval_df[cols].to_numpy(dtype=float)
    if pre is not None:
        pre.fit(Xf)
        Xf, Xe = pre.transform(Xf), pre.transform(Xe)
    m = RandomForestRegressor(n_estimators=300, min_samples_leaf=200, max_features=0.5,
                              random_state=SEED, n_jobs=-1).fit(Xf, fit_df["next_change"])
    return eval_df["ncl_ratio"].to_numpy() + m.predict(Xe)


class ScaledImputer:
    """Standardize, impute, and transform back (KNN and iterative imputers work on standardized data)."""
    def __init__(self, imputer, max_rows=20000):
        self.imputer, self.max_rows = imputer, max_rows

    def fit(self, X):
        self.sc_ = StandardScaler().fit(X)
        Z = self.sc_.transform(X)
        if len(Z) > self.max_rows:                         # KNN keeps its donors in memory
            keep = np.random.default_rng(SEED).choice(len(Z), self.max_rows, replace=False)
            Z = Z[keep]
        self.imputer.fit(Z)
        return self

    def transform(self, X):
        return self.sc_.inverse_transform(self.imputer.transform(self.sc_.transform(X)))


VARIANTS = {
    "Median (draft)": (FIN, lambda: SimpleImputer(strategy="median"), None),
    "Median + missing indicators": (FIN, lambda: SimpleImputer(strategy="median", add_indicator=True), None),
    "KNN (k = 10)": (FIN, lambda: ScaledImputer(KNNImputer(n_neighbors=10, weights="distance")), None),
    "Iterative (Bayesian ridge)": (FIN, lambda: ScaledImputer(IterativeImputer(max_iter=10, random_state=SEED), 10**9), None),
    "Volatility from 2-4 quarters + history length": (
        [c for c in FIN if c != "ncl_vol4"] + ["ncl_vol_avail", "n_hist"],
        lambda: SimpleImputer(strategy="median", add_indicator=True), None),
    "Train only on banks with 4 quarters of history": (FIN, lambda: SimpleImputer(strategy="median"), "complete"),
}
imp_rows = []
for name, (cols, make_pre, how) in VARIANTS.items():
    for stage, fit_df, ev in [("validation", train, val), ("test", trval, test)]:
        fd = fit_df[fit_df["ncl_vol4"].notna()] if how == "complete" else fit_df
        p = rf_with(fd, ev, cols, make_pre())
        y = ev["next_ratio"].to_numpy()
        imp_rows.append({"variant": name, "stage": stage, "MAE": mae(y, p), "RMSE": rmse(y, p),
                         "AP_big_worse": float(average_precision_score(ev["big_worse"], p - ev["ncl_ratio"])),
                         "train_rows": len(fd)})
    log(f"imputation variant {name} done")
imp_res = pd.DataFrame(imp_rows)
imp_res.to_csv(os.path.join(pdir, "imputation_forecast_effect.csv"), index=False)
for stage, fit_df, ev in [("validation", train, val), ("test", trval, test)]:      # boosting: missing values as their own branch
    m = hgb("squared_error", p_leaves, p_leaf).fit(fit_df[FIN], fit_df["next_change"])
    p = ev["ncl_ratio"] + m.predict(ev[FIN])
    y = ev["next_ratio"]
    imp_res.loc[len(imp_res)] = {"variant": "No imputation (boosting splits on missing)", "stage": stage,
                                 "MAE": mae(y, p), "RMSE": rmse(y, p),
                                 "AP_big_worse": float(average_precision_score(ev["big_worse"], p - ev["ncl_ratio"])),
                                 "train_rows": len(fit_df)}
imp_res.to_csv(os.path.join(pdir, "imputation_forecast_effect.csv"), index=False)

# ------------------------------------------------ point 9: ranking banks that worsen substantially
cls_params = dict(learning_rate=0.05, max_iter=500, max_leaf_nodes=p_leaves, min_samples_leaf=p_leaf,
                  l2_regularization=1.0, early_stopping=True, random_state=SEED)
scores = {"validation": {}, "test": {}}
for stage, fit_df, ev in [("validation", train, val), ("test", trval, test)]:
    s = scores[stage]
    s["Current ratio (highest first)"] = ev["ncl_ratio"].to_numpy()
    s["Last change (largest rise first)"] = ev["ncl_change"].fillna(0).to_numpy()
    for name in ["Ridge", "Random forest", "Boosting (squared error)"]:
        s[f"{name}: predicted change"] = change_preds[stage][name]
    clf = HistGradientBoostingClassifier(**cls_params).fit(fit_df[FIN], fit_df["big_worse"])
    s["Boosting classifier: P(rise of 0.5 pp or more)"] = clf.predict_proba(ev[FIN])[:, 1]
    lr = make_pipeline(Clipper(), SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                       LogisticRegression(C=1.0, max_iter=2000)).fit(fit_df[FIN].to_numpy(float), fit_df["big_worse"])
    s["Logistic regression: P(rise of 0.5 pp or more)"] = lr.predict_proba(ev[FIN].to_numpy(float))[:, 1]
    s["Random order"] = np.random.default_rng(SEED).random(len(ev))
    if stage == "test":
        for nm, X in [("Boosting classifier + text", FIN + TEXT), ("Boosting classifier + sector + macro", FIN + SECTOR + MACRO),
                      ("Boosting classifier + sector + macro + text", FIN + SECTOR + MACRO + TEXT)]:
            c2 = HistGradientBoostingClassifier(**cls_params).fit(fit_df[X], fit_df["big_worse"])
            s[nm] = c2.predict_proba(ev[X])[:, 1]
rank_rows = []
for stage, ev in [("validation", val), ("test", test)]:
    for name, sc in scores[stage].items():
        for q, idx in ev.groupby("outcome_q").groups.items():
            y = ev.loc[idx, "big_worse"].to_numpy()
            order = np.argsort(-sc[idx], kind="stable")
            row = {"stage": stage, "outcome_q": q, "score": name, "banks": len(idx), "worsened": int(y.sum()),
                   "AP": average_precision_score(y, sc[idx]), "ROC_AUC": roc_auc_score(y, sc[idx])}
            for K in [50, 100, 200]:
                top = y[order[:K]]
                row[f"precision@{K}"] = top.mean()
                row[f"recall@{K}"] = top.sum() / y.sum()
            R = int(y.sum())
            row["precision@R"] = y[order[:R]].mean()                # K = number of banks that worsened
            rank_rows.append(row)
rank = pd.DataFrame(rank_rows)
rank.to_csv(os.path.join(pdir, "ranking_by_quarter.csv"), index=False)
rank_sum = rank.groupby(["stage", "score"]).mean(numeric_only=True).reset_index()
rank_sum.to_csv(os.path.join(pdir, "ranking_summary.csv"), index=False)
log("point 9 done")

# ------------------------------------------------ point 8 (bank level): text beyond sector trends and macro
SETS = {"Financial": FIN, "Financial + text": FIN + TEXT, "Financial + sector trend": FIN + SECTOR,
        "Financial + sector trend + macro": FIN + SECTOR + MACRO,
        "Financial + sector trend + macro + text": FIN + SECTOR + MACRO + TEXT}
p8 = []
for name, cols in SETS.items():
    for stage, fit_df, ev in [("validation", train, val), ("test", trval, test)]:
        m = hgb("squared_error", p_leaves, p_leaf).fit(fit_df[cols], fit_df["next_change"])
        p = ev["ncl_ratio"] + m.predict(ev[cols])
        y = ev["next_ratio"]
        for q, idx in ev.groupby("outcome_q").groups.items():
            p8.append({"features": name, "stage": stage, "outcome_q": q, "MAE": mae(y[idx], p[idx]),
                       "RMSE": rmse(y[idx], p[idx])})
p8 = pd.DataFrame(p8)
p8.to_csv(os.path.join(pdir, "text_vs_macro_bank_level.csv"), index=False)
piv = p8.pivot_table(index="outcome_q", columns="features", values="RMSE")
res["bank_level_text_beyond_macro"] = {
    "quarters_text_lowers_RMSE_vs_sector_macro": int((piv["Financial + sector trend + macro + text"]
                                                      < piv["Financial + sector trend + macro"]).sum()),
    "quarters_text_lowers_RMSE_vs_financial": int((piv["Financial + text"] < piv["Financial"]).sum()),
    "quarters": len(piv)}
log("point 8 bank level done")

# save predictions for the figures
pd.concat([val[["CERT", "quarter", "outcome_q", "ncl_ratio", "next_ratio", "next_change", "size_group"]].assign(stage="validation")
           .join(preds["validation"].add_prefix("pred: ")),
           test[["CERT", "quarter", "outcome_q", "ncl_ratio", "next_ratio", "next_change", "size_group"]].assign(stage="test")
           .join(preds["test"].add_prefix("pred: "))], ignore_index=True).to_csv(
    os.path.join(pdir, "model_predictions_heldout.csv"), index=False)
with open(os.path.join(pdir, "results_step8.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=str)

pd.set_option("display.width", 250)
print(search.drop(columns="params").round(4).to_string())
print(json.dumps(res, indent=1, default=str))
print(overall.round(4).to_string())
print(wins.round(4).to_string())
print(err_groups.round(4).to_string())
print(band.round(4).to_string())
print(imp_res.round(4).to_string())
print(rank_sum.round(3).to_string())
print(p8.groupby(["stage", "features"])[["MAE", "RMSE"]].mean().round(4).to_string())
