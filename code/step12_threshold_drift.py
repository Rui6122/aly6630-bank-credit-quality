"""Step 12: turning the deterioration classifier into a watchlist decision, and checking
whether the data changed over time.
  (a) the boosting classifier and logistic regression from step 8 (same features and
      settings), refitted here so their probabilities can be saved; the test average
      precision must match step 8;
  (b) confusion matrices at four thresholds chosen on the 2025 validation year only:
      the default 0.5, the F1-best threshold, a "screening" threshold that catches half of
      the deteriorating banks (missing a problem bank costs more than one extra review, as
      in a medical screening test), and a fixed review capacity of 100 banks a quarter;
  (c) class imbalance: the same models with class weights that balance the two classes;
  (d) calibration: predicted probability against the observed rate, by decile;
  (e) drift: population stability index (PSI) of each feature, training against
      validation and test, and the base rate of substantial deterioration by year.
Run:  python step12_threshold_drift.py <project folder>
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 6630
BIG = 0.5
FIN = ["ncl_ratio", "ncl_change", "ncl_vol4", "worse_streak", "ROA", "asset_growth",
       "deposit_growth", "loan_growth", "equity_to_assets", "loans_to_assets",
       "deposits_to_assets", "log_assets"]
CLS = dict(learning_rate=0.05, max_iter=500, max_leaf_nodes=15, min_samples_leaf=50,
           l2_regularization=1.0, early_stopping=True, random_state=SEED)   # step 8's chosen setting
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "DejaVu Sans"})


def save(fig, fdir, name):
    fig.tight_layout()
    for ext in ("svg", "pdf"):
        fig.savefig(os.path.join(fdir, f"{name}.{ext}"))
    fig.savefig(os.path.join(fdir, f"{name}.png"), dpi=200)
    plt.close(fig)


def clip_to_train(X_fit, X):
    """Limit each feature to the 0.5th-99.5th percentiles of the fitting rows (as step 8's Clipper)."""
    lo, hi = np.nanpercentile(X_fit, 0.5, axis=0), np.nanpercentile(X_fit, 99.5, axis=0)
    return np.clip(X, lo, hi)


def logistic(weight=None):
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         LogisticRegression(C=1.0, max_iter=2000, class_weight=weight))


def per_quarter_ap(df, score):
    """Average precision computed in each outcome quarter, then averaged (as in step 8)."""
    return float(np.mean([average_precision_score(g["big_worse"], g[score]) for _, g in df.groupby("outcome_q")]))


def top_k_flags(df, score, k=100):
    """1 for the k highest scores within each outcome quarter."""
    rank = df.groupby("outcome_q")[score].rank(method="first", ascending=False)
    return (rank <= k).astype(int)


def psi(expected, actual, bins=10):
    """Population stability index with bins from the expected (training) deciles.
    Rule of thumb: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 large shift."""
    e, a = expected.dropna(), actual.dropna()
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    pe = np.histogram(e, edges)[0] / len(e)
    pa = np.histogram(a, edges)[0] / len(a)
    pe, pa = np.clip(pe, 1e-4, None), np.clip(pa, 1e-4, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def main(project):
    pdir = os.path.join(project, "data", "processed")
    fdir = os.path.join(project, "figures")
    res = {}
    pairs = pd.read_csv(os.path.join(pdir, "bank_pairs_with_features.csv"))
    pairs["big_worse"] = (pairs["next_change"] >= BIG).astype(int)
    train = pairs[pairs["split"] == "train"].reset_index(drop=True)
    val = pairs[pairs["split"] == "validation"].reset_index(drop=True)
    test = pairs[pairs["split"].isin(["test", "extra_2026Q3"])].reset_index(drop=True)
    trval = pd.concat([train, val], ignore_index=True)
    assert train["outcome_q"].max() < val["outcome_q"].min() <= val["outcome_q"].max() < test["outcome_q"].min(), \
        "splits must be in time order"

    # ---------------------------------------------------------------- (a) + (c) models
    specs = {"Boosting classifier": lambda w: HistGradientBoostingClassifier(**CLS, class_weight=w),
             "Logistic regression": lambda w: logistic(w)}
    for stage, fit_df, ev in [("validation", train, val), ("test", trval, test)]:
        Xf = fit_df[FIN].to_numpy(float)
        for name, make in specs.items():
            for weight, tag in [(None, ""), ("balanced", " (balanced classes)")]:
                Xa = clip_to_train(Xf, Xf) if name.startswith("Logistic") else Xf
                Xe = clip_to_train(Xf, ev[FIN].to_numpy(float)) if name.startswith("Logistic") else ev[FIN].to_numpy(float)
                m = make(weight).fit(Xa, fit_df["big_worse"])
                ev[name + tag] = m.predict_proba(Xe)[:, 1]
        print(f"  models fitted for {stage}", flush=True)
    models = [n + t for n in specs for t in ["", " (balanced classes)"]]
    imb = []
    for stage, ev in [("validation", val), ("test", test)]:
        for m in models + ["ncl_ratio"]:
            flags = top_k_flags(ev, m)
            imb.append({"stage": stage, "model": "Current ratio (highest first)" if m == "ncl_ratio" else m,
                        "AP": per_quarter_ap(ev, m),
                        "precision_at_100": float(ev.loc[flags == 1].groupby("outcome_q")["big_worse"].mean().mean()),
                        "mean_predicted_prob": float(ev[m].mean()) if m != "ncl_ratio" else np.nan,
                        "observed_rate": float(ev["big_worse"].mean())})
    imb = pd.DataFrame(imb)
    imb.to_csv(os.path.join(pdir, "classifier_imbalance_check.csv"), index=False)
    step8 = pd.read_csv(os.path.join(pdir, "ranking_summary.csv")).set_index(["stage", "score"])
    res["reproduces_step8_test_AP"] = {
        "boosting_here": imb.query("stage == 'test' and model == 'Boosting classifier'")["AP"].item(),
        "boosting_step8": float(step8.loc[("test", "Boosting classifier: P(rise of 0.5 pp or more)"), "AP"]),
        "logistic_here": imb.query("stage == 'test' and model == 'Logistic regression'")["AP"].item(),
        "logistic_step8": float(step8.loc[("test", "Logistic regression: P(rise of 0.5 pp or more)"), "AP"])}

    # ---------------------------------------------------------------- (b) thresholds chosen on validation
    score = "Boosting classifier"
    prec, rec, thr = precision_recall_curve(val["big_worse"], val[score])
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    t_f1 = float(thr[np.argmax(f1)])
    t_screen = float(thr[np.where(rec[:-1] >= 0.5)[0].max()])          # highest threshold that still catches 50%
    rules = {"Default threshold 0.5": ("threshold", 0.5),
             f"Best F1 on validation ({t_f1:.3f})": ("threshold", t_f1),
             f"Screening: catch 50% on validation ({t_screen:.3f})": ("threshold", t_screen),
             "Review capacity: top 100 banks per quarter": ("topk", 100)}
    cm_rows = []
    for rule, (kind, v) in rules.items():
        for stage, ev in [("validation", val), ("test", test)]:
            pred = (ev[score] >= v).astype(int) if kind == "threshold" else top_k_flags(ev, score, v)
            tn, fp, fn, tp = confusion_matrix(ev["big_worse"], pred, labels=[0, 1]).ravel()
            q = ev["outcome_q"].nunique()
            cm_rows.append({"rule": rule, "stage": stage, "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
                            "flagged_per_quarter": (tp + fp) / q, "precision": tp / max(tp + fp, 1),
                            "recall": tp / max(tp + fn, 1), "false_positive_rate": fp / max(fp + tn, 1),
                            "quarters": q})
    cm = pd.DataFrame(cm_rows)
    cm.to_csv(os.path.join(pdir, "threshold_confusion.csv"), index=False)
    res["thresholds"] = {"f1_best": t_f1, "screening_recall50": t_screen}

    # ---------------------------------------------------------------- (d) calibration (test)
    dec = pd.qcut(test[score].rank(method="first"), 10, labels=False)
    calib = test.groupby(dec).agg(mean_predicted=(score, "mean"), observed=("big_worse", "mean"), banks=("big_worse", "size"))
    calib.to_csv(os.path.join(pdir, "classifier_calibration_test.csv"))

    # ---------------------------------------------------------------- (e) drift
    drift = []
    for f in FIN:
        drift.append({"feature": f, "PSI_train_vs_validation": psi(train[f], val[f]),
                      "PSI_train_vs_test": psi(train[f], test[f])})
    drift = pd.DataFrame(drift)
    drift.to_csv(os.path.join(pdir, "drift_psi.csv"), index=False)
    pairs["outcome_year"] = pairs["outcome_q"].str[:4]
    by_year = pairs.groupby("outcome_year").agg(pairs=("big_worse", "size"), rise_05pp_rate=("big_worse", "mean"),
                                                mean_next_change=("next_change", "mean"),
                                                median_ratio=("ncl_ratio", "median"))
    by_year.to_csv(os.path.join(pdir, "drift_target_by_year.csv"))
    res["drift_max_psi_test"] = drift.set_index("feature")["PSI_train_vs_test"].round(3).to_dict()
    res["rise_rate_by_year"] = by_year["rise_05pp_rate"].round(4).to_dict()

    # per-bank scores for the dashboard (public FDIC data)
    keep = ["CERT", "NAME", "STALP", "size_group", "SPECGRPDESC", "quarter", "outcome_q", "ncl_ratio",
            "next_ratio", "next_change", "big_worse", "Boosting classifier", "Logistic regression"]
    test[keep].rename(columns={"Boosting classifier": "p_boosting", "Logistic regression": "p_logistic"}).to_csv(
        os.path.join(pdir, "classifier_scores_test.csv"), index=False)

    # ---------------------------------------------------------------- figures
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1.3, 1, 1]})
    p_t, r_t, _ = precision_recall_curve(test["big_worse"], test[score])
    axes[0].plot(r_t, p_t, color="#1f4e79", lw=1.5, label="Boosting classifier (test)")
    axes[0].axhline(test["big_worse"].mean(), color="#7f7f7f", ls=":", label="Random list")
    marks = {"Default 0.5": ("o", "#7f7f7f"), "Best F1": ("s", "#548235"), "Screening": ("^", "#c55a11"), "Top 100": ("D", "#7f6000")}
    for (rule, _), (lab, (mk, c)) in zip(rules.items(), marks.items()):
        r = cm[(cm["rule"] == rule) & (cm["stage"] == "test")].iloc[0]
        axes[0].scatter(r["recall"], r["precision"], marker=mk, color=c, s=60, zorder=3,
                        label=f"{lab}: {r['flagged_per_quarter']:.0f} banks/quarter")
    axes[0].set_xlabel("Recall: share of deteriorating banks caught")
    axes[0].set_ylabel("Precision: share of flagged banks\nthat deteriorated")
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[0].set_ylim(0, 0.6)
    for ax, rule, title in [(axes[1], "Review capacity: top 100 banks per quarter", "Top 100 per quarter"),
                            (axes[2], list(rules)[2], "Screening threshold")]:
        r = cm[(cm["rule"] == rule) & (cm["stage"] == "test")].iloc[0]
        mat = np.array([[r["TN"], r["FP"]], [r["FN"], r["TP"]]])
        ax.imshow(mat, cmap="Blues", vmin=0, vmax=mat.max() * 1.2)
        names = [["True negative", "False positive\n(Type I: extra review)"],
                 ["False negative\n(Type II: missed bank)", "True positive"]]
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{names[i][j]}\n{mat[i, j]:,}", ha="center", va="center", fontsize=9,
                        color="white" if mat[i, j] > mat.max() * 0.6 else "black")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Not flagged", "Flagged"])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Stable", "Rose ≥0.5 pp"], rotation=90, va="center")
        ax.set_title(f"{title}: precision {r['precision']:.0%}, recall {r['recall']:.0%}", fontsize=10, loc="left")
    save(fig, fdir, "fig_threshold_confusion")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    d = drift.sort_values("PSI_train_vs_test")
    axes[0].barh(range(len(d)), d["PSI_train_vs_test"], color="#1f4e79")
    axes[0].set_yticks(range(len(d)))
    axes[0].set_yticklabels(d["feature"], fontsize=9)
    axes[0].axvline(0.1, color="#c55a11", ls="--", lw=1)
    axes[0].set_xlabel("PSI, training vs test (0.1 = moderate shift)")
    yrs = by_year.index.tolist()
    axes[1].bar(yrs, by_year["rise_05pp_rate"] * 100, color="#c55a11")
    axes[1].set_ylabel("% of banks whose ratio rose ≥0.5 pp")
    axes[1].set_xlabel("Outcome year")
    axes[2].plot([0, calib["mean_predicted"].max() * 1.1], [0, calib["mean_predicted"].max() * 1.1], color="#7f7f7f", ls=":")
    axes[2].plot(calib["mean_predicted"], calib["observed"], "o-", color="#1f4e79")
    axes[2].set_xlabel("Predicted probability (test decile mean)")
    axes[2].set_ylabel("Observed share that rose ≥0.5 pp")
    save(fig, fdir, "fig_drift_calibration")

    with open(os.path.join(pdir, "results_step12.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    pd.set_option("display.width", 200)
    print(imb.round(4).to_string())
    print(cm.round(3).to_string())
    print(calib.round(4).to_string())
    print(drift.round(3).to_string())
    print(by_year.round(4).to_string())
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
