"""Step 10: summary checks and figures for the final report (results of steps 7-9).
  - bank-level bootstrap of the error differences between persistence and each model
    (banks are resampled, so the quarters of one bank stay together);
  - quarter-by-quarter comparison of the ranking scores;
  - figures: volatility before and after imputation, model errors compared with persistence,
    errors by type of change, and precision at K.
APA style: no titles inside the images, saved as SVG, PDF, and PNG.
Run:  python step10_final_figures.py <project folder>
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

project = sys.argv[1]
pdir = os.path.join(project, "data", "processed")
fdir = os.path.join(project, "figures")
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "DejaVu Sans"})
SEED, B = 6630, 2000
res = {}


def save(fig, name, tight=False):
    kw = {"bbox_inches": "tight"} if tight else {}
    if not tight:
        fig.tight_layout()
    fig.savefig(os.path.join(fdir, name + ".svg"), **kw)
    fig.savefig(os.path.join(fdir, name + ".pdf"), **kw)
    fig.savefig(os.path.join(fdir, name + ".png"), dpi=200, **kw)
    plt.close(fig)


# ------------------------------------------------ bootstrap of error differences (by bank)
pred = pd.read_csv(os.path.join(pdir, "model_predictions_heldout.csv"))
models = [c[6:] for c in pred.columns if c.startswith("pred: ") and c != "pred: Persistence"]
rng = np.random.default_rng(SEED)
boot = {}
for stage, d in pred.groupby("stage"):
    banks, idx = np.unique(d["CERT"], return_inverse=True)
    W = rng.multinomial(len(banks), np.full(len(banks), 1 / len(banks)), size=B)   # bank weights per resample
    n_b = np.bincount(idx, minlength=len(banks)).astype(float)
    y = d["next_ratio"].to_numpy()
    e0 = y - d["pred: Persistence"].to_numpy()
    a0, s0 = np.bincount(idx, np.abs(e0)), np.bincount(idx, e0 ** 2)
    n_w = W @ n_b
    mae0, rmse0 = (W @ a0) / n_w, np.sqrt((W @ s0) / n_w)
    for m in models:
        e = y - d["pred: " + m].to_numpy()
        a, s = np.bincount(idx, np.abs(e)), np.bincount(idx, e ** 2)
        d_mae = (mae0 - (W @ a) / n_w) / mae0 * 100               # % reduction compared with persistence
        d_rmse = (rmse0 - np.sqrt((W @ s) / n_w)) / rmse0 * 100
        point_mae = (np.mean(np.abs(e0)) - np.mean(np.abs(e))) / np.mean(np.abs(e0)) * 100
        point_rmse = (np.sqrt(np.mean(e0 ** 2)) - np.sqrt(np.mean(e ** 2))) / np.sqrt(np.mean(e0 ** 2)) * 100
        boot[(stage, m)] = {"MAE_reduction_pct": point_mae, "MAE_ci": np.percentile(d_mae, [2.5, 97.5]).tolist(),
                            "RMSE_reduction_pct": point_rmse, "RMSE_ci": np.percentile(d_rmse, [2.5, 97.5]).tolist()}
res["bootstrap_vs_persistence"] = {f"{k[0]} | {k[1]}": v for k, v in boot.items()}
res["bootstrap_banks"] = {s: int(d["CERT"].nunique()) for s, d in pred.groupby("stage")}

# ------------------------------------------------ ranking: quarter by quarter
rq = pd.read_csv(os.path.join(pdir, "ranking_by_quarter.csv"))
cls = "Boosting classifier: P(rise of 0.5 pp or more)"
cur = "Current ratio (highest first)"
w = rq.pivot_table(index=["stage", "outcome_q"], columns="score", values=["AP", "precision@100", "ROC_AUC"])
res["ranking_quarters"] = len(w)
res["classifier_beats_current_ratio_AP"] = int((w[("AP", cls)] > w[("AP", cur)]).sum())
res["classifier_beats_current_ratio_p100"] = int((w[("precision@100", cls)] > w[("precision@100", cur)]).sum())
res["regression_auc_below_half"] = {s: int((w[("ROC_AUC", s)] < 0.5).sum()) for s in
                                    ["Random forest: predicted change", "Ridge: predicted change",
                                     "Boosting (squared error): predicted change"]}
rs = pd.read_csv(os.path.join(pdir, "ranking_summary.csv"))
base = rq.groupby("stage").apply(lambda g: (g["worsened"] / g["banks"]).mean(), include_groups=False)
res["base_rate"] = base.to_dict()

# ------------------------------------------------ Figure: volatility before and after imputation
vol = pd.read_csv(os.path.join(pdir, "imputed_volatility_values.csv"))
obs = vol.loc[vol["version"] == "Observed (no imputation)", "ncl_vol4"]
bins = np.linspace(0, 1.5, 61)
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), sharey=True)
for ax, (ver, lab, col) in zip(axes, [("Median", "Median", "#c55a11"), ("KNN (k = 10)", "KNN (k = 10)", "#1f4e79"),
                                      ("Iterative (Bayesian ridge)", "Iterative (Bayesian ridge)", "#548235")]):
    ax.hist(obs.clip(upper=1.5), bins=bins, density=True, color="#d9d9d9", label="Observed values")
    imp = vol.loc[vol["version"] == ver, "ncl_vol4"]
    if imp.nunique() == 1:
        ax.axvline(imp.iloc[0], color=col, lw=2.5, label=f"Imputed (all = {imp.iloc[0]:.2f})")
    else:
        ax.hist(imp.clip(0, 1.5), bins=bins, density=True, histtype="step", lw=2, color=col, label="Imputed values")
    ax.set_title(lab, fontsize=11, loc="left")
    ax.set_xlabel("Volatility, pp (clipped at 1.5)")
    ax.legend(frameon=False, fontsize=9)
axes[0].set_ylabel("Density")
save(fig, "fig_prep_volatility_imputation")

# ------------------------------------------------ Figure: errors compared with persistence
show = ["Ridge", "Lasso", "Random forest", "Boosting (squared error)", "Boosting (absolute error)",
        "Log target (boosting)", "Two-part (zero? then size)"]
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
for ax, metric in zip(axes, ["MAE", "RMSE"]):
    for j, (stage, mk, c) in enumerate([("validation", "o", "#9dc3e6"), ("test", "s", "#1f4e79")]):
        for i, m in enumerate(show):
            b = boot[(stage, m)]
            v, (lo, hi) = -b[f"{metric}_reduction_pct"], [-x for x in b[f"{metric}_ci"]][::-1]
            yy = i + (j - 0.5) * 0.3
            ax.plot([lo, hi], [yy, yy], color=c, lw=1.5)
            ax.plot(v, yy, marker=mk, color=c, ms=6, ls="", label=stage.capitalize() if i == 0 else None)
    ax.axvline(0, color="black", lw=0.9)
    ax.set_xlabel(f"{metric}: % difference from persistence\n(left of 0 = more accurate than persistence)")
axes[0].set_yticks(range(len(show)))
axes[0].set_yticklabels([m.replace("Two-part (zero? then size)", "Two-part model") for m in show])
axes[0].invert_yaxis()
axes[1].legend(frameon=False, fontsize=10, loc="lower right")
save(fig, "fig_models_vs_persistence")

# ------------------------------------------------ Figure: where the errors come from
eg = pd.read_csv(os.path.join(pdir, "errors_by_change_group.csv"))
groups = ["Improved (fell 0.1 pp or more)", "Stable (within 0.1 pp)", "Worsened 0.1-0.5 pp", "Worsened 0.5 pp or more"]
glab = ["Improved\n(fell ≥ 0.1 pp)", "Stable\n(within 0.1 pp)", "Worsened\n0.1–0.5 pp", "Worsened\n≥ 0.5 pp"]
mods = [("Persistence", "#404040"), ("Random forest", "#1f4e79"), ("Boosting (absolute error)", "#c55a11")]
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
x = np.arange(len(groups))
for k, (m, c) in enumerate(mods):
    v = eg[eg["model"] == m].set_index("group").loc[groups]
    axes[0].bar(x + (k - 1) * 0.27, v["MAE"], width=0.27, color=c, label=m)
share = eg[eg["model"] == "Persistence"].set_index("group").loc[groups, "share_of_pairs"]
axes[0].set_xticks(x)
axes[0].set_xticklabels([f"{g}\n{s:.0%} of pairs" for g, s in zip(glab, share)], fontsize=9.5)
axes[0].set_yscale("log")
axes[0].set_yticks([0.03, 0.1, 0.3, 1.0]); axes[0].set_yticklabels(["0.03", "0.1", "0.3", "1.0"])
axes[0].minorticks_off()
axes[0].set_ylabel("MAE, percentage points (log scale)")
axes[0].legend(frameon=False, fontsize=9, loc="upper left")
p0 = eg[eg["model"] == "Persistence"].set_index("group")
for k, (m, c) in enumerate(mods[1:]):
    v = eg[eg["model"] == m].set_index("group")
    contrib = (v.loc[groups, "MAE"] - p0.loc[groups, "MAE"]) * v.loc[groups, "share_of_pairs"]
    axes[1].bar(x + (k - 0.5) * 0.36, contrib, width=0.36, color=c, label=m)
axes[1].axhline(0, color="black", lw=0.8)
axes[1].set_xticks(x)
axes[1].set_xticklabels(glab, fontsize=9.5)
axes[1].set_ylabel("Contribution to the overall MAE gap\nwith persistence (pp; above 0 = worse)")
axes[1].legend(frameon=False, fontsize=9, loc="upper right")
save(fig, "fig_errors_by_change_group")
res["mae_gap_contributions"] = {
    m: {g: float((eg[(eg["model"] == m) & (eg["group"] == g)]["MAE"].iloc[0] - p0.loc[g, "MAE"]) * p0.loc[g, "share_of_pairs"])
        for g in groups} for m, _ in mods[1:]}

# ------------------------------------------------ Figure: precision at K (test)
scores = [("Boosting classifier: P(rise of 0.5 pp or more)", "Boosting classifier", "#c55a11"),
          ("Logistic regression: P(rise of 0.5 pp or more)", "Logistic regression", "#f4b183"),
          ("Current ratio (highest first)", "Current ratio, highest first", "#1f4e79"),
          ("Last change (largest rise first)", "Last change, largest rise first", "#9dc3e6"),
          ("Random forest: predicted change", "Random forest: predicted change", "#7f7f7f"),
          ("Random order", "Random order", "#d9d9d9")]
t = rs[rs["stage"] == "test"].set_index("score")
fig, ax = plt.subplots(figsize=(9, 4.2))
Ks = [50, 100, 200]
for k, (s, lab, c) in enumerate(scores):
    ax.bar(np.arange(3) + (k - 2.5) * 0.13, [t.loc[s, f"precision@{K}"] for K in Ks], width=0.13, color=c,
           label=lab, edgecolor="#404040", lw=0.4)
ax.axhline(base["test"], color="black", ls=":", lw=1, label=f"Share of all banks that worsened ({base['test']:.1%})")
ax.set_xticks(range(3)); ax.set_xticklabels([f"Top {K} banks" for K in Ks])
ax.set_ylabel("Precision: share of listed banks\nwhose ratio rose ≥ 0.5 pp")
ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper right", bbox_to_anchor=(1.0, 1.02))
ax.set_ylim(0, 0.36)
save(fig, "fig_ranking_precision_at_k")

with open(os.path.join(pdir, "results_step10.json"), "w") as fh:
    json.dump(res, fh, indent=1)
print(json.dumps(res, indent=1))
