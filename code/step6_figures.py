"""Step 6: draw the report figures from the saved tables.
APA style: no titles inside the images (titles go in the report), large text,
saved as SVG and PDF (vector, for the HTML and LaTeX reports) and PNG.
Run:  python step6_figures.py <project folder>
"""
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
esc = lambda t: t.replace("$", r"\$")   # show $ signs as text, not math
C = {"All banks": "#1f4e79", "Under $1B": "#c55a11", "$1B-$10B": "#548235", "Over $10B": "#7f6000"}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(fdir, name + ".svg"))
    fig.savefig(os.path.join(fdir, name + ".pdf"))
    fig.savefig(os.path.join(fdir, name + ".png"), dpi=200)
    plt.close(fig)


def quarter_ticks(ax, labels, every=4):
    ax.set_xticks(range(0, len(labels), every))
    ax.set_xticklabels([labels[i] for i in range(0, len(labels), every)], rotation=0)


pairs = pd.read_csv(os.path.join(pdir, "bank_pairs_with_features.csv"))
raw = pd.read_csv(os.path.join(project, "data", "fdic_raw", "fdic_panel_2021Q1_2026Q3.csv"))
raw = raw[(raw["REPDTE"] <= 20260630) & (raw["LNLSGRJ"] > 0)]

# Figure: distribution of the target (level and quarterly change)
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4))
lvl = raw["NCLNLSR"]
axes[0].hist(lvl.clip(upper=6), bins=60, color="#1f4e79")
axes[0].set_xlabel("Noncurrent loan ratio, % (values above 6% shown at 6%)")
axes[0].set_ylabel("Bank-quarters")
axes[0].text(0.45, 0.85, f"Exactly zero: {(lvl == 0).mean():.1%}\nMedian: {lvl.median():.2f}%\n99th percentile: {lvl.quantile(.99):.1f}%",
             transform=axes[0].transAxes)
feat_chg = pd.read_csv(os.path.join(pdir, "ncl_change_all_quarters.csv"))["ncl_change"].dropna()
axes[1].hist(feat_chg.clip(-2, 2), bins=80, color="#c55a11")
axes[1].set_xlabel("Quarterly change, percentage points (clipped at ±2)")
axes[1].set_ylabel("Bank-quarters")
axes[1].text(0.03, 0.85, f"No change: {(feat_chg == 0).mean():.1%}\nSD: {feat_chg.std():.2f} pp", transform=axes[1].transAxes)
save(fig, "fig1_target_distribution")

# Figure: data-quality flags by quarter
dq = pd.read_csv(os.path.join(pdir, "data_quality_by_quarter.csv"))
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9))
for col, lab, c in [("zero_den", "Zero loan denominator", "#1f4e79"), ("miss_roe", "Missing ROE", "#c55a11"),
                    ("miss_equity", "Missing equity", "#7f7f7f"), ("neg_equity", "Negative equity", "#548235")]:
    axes[0].plot(dq["quarter"], dq[col], marker="o", ms=3, label=lab, color=c)
axes[0].set_ylabel("Records per quarter")
axes[0].legend(frameon=False, fontsize=9)
quarter_ticks(axes[0], list(dq["quarter"]))
axes[1].plot(dq["quarter"], dq["neg_roa"], marker="o", ms=3, color="#7f6000")
axes[1].set_ylabel("Records with negative ROA")
quarter_ticks(axes[1], list(dq["quarter"]))
save(fig, "fig2_data_quality_by_quarter")

# Figure: sector noncurrent ratio by size group
sector = pd.read_csv(os.path.join(pdir, "sector_ratio_by_group.csv"))
wide = sector.pivot(index="quarter", columns="group", values="sector_ratio")
fig, ax = plt.subplots(figsize=(8.5, 3.9))
for g in ["All banks", "Under $1B", "$1B-$10B", "Over $10B"]:
    ax.plot(wide.index, wide[g], marker="o", ms=3, label=esc(g), color=C[g], lw=2.4 if g == "All banks" else 1.6)
ax.set_ylabel("Noncurrent loans / total loans, %")
ax.legend(frameon=False, ncol=4, loc="upper center")
quarter_ticks(ax, list(wide.index))
save(fig, "fig3_sector_ratio_by_size")

# Figure: text measures over the 22 release quarters
tq = pd.read_csv(os.path.join(pdir, "text_quarterly_all.csv"))
fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.4), sharex=True)
panels = [("unc_per1k", None, "Uncertainty terms per 1,000 words"),
          ("weak_adj_per1k", "weak_per1k", "Economic-weakening terms per 1,000 words"),
          ("credit_per1k", None, "Credit-constraint sentences per 1,000 words"),
          ("fb_neg_share", None, "FinBERT: share of negative sentences")]
for ax, (col, raw_col, lab) in zip(axes.flat, panels):
    ax.plot(tq["release_q"], tq[col], marker="o", ms=3, color="#1f4e79", label="adjusted" if raw_col else None)
    if raw_col:
        ax.plot(tq["release_q"], tq[raw_col], ls="--", color="#9dc3e6", label="raw count")
        ax.legend(frameon=False, fontsize=9)
    ax.axvspan(14.5, 18.5, color="#f2f2f2", zorder=0)
    ax.axvspan(18.5, 21.5, color="#e2efda", zorder=0)
    ax.set_title(lab, fontsize=10, loc="left")
for ax in axes[1]:
    quarter_ticks(ax, list(tq["release_q"]))
fig.tight_layout(rect=[0, 0.05, 1, 1])
fig.text(0.5, 0.012, "Release quarter of the minutes (grey = validation feature quarters, green = test feature quarters)",
         ha="center", fontsize=10)
fig.savefig(os.path.join(fdir, "fig4_text_measures.svg"))
fig.savefig(os.path.join(fdir, "fig4_text_measures.pdf"))
fig.savefig(os.path.join(fdir, "fig4_text_measures.png"), dpi=200)
plt.close(fig)

# Figure: TF-IDF regime score vs all-bank sector ratio (standardized)
s = tq.set_index("release_q")["tfidf_svd2"]
sec = wide["All banks"].reindex(s.index)
z = lambda v: (v - v.mean()) / v.std()
fig, ax = plt.subplots(figsize=(8.5, 3.8))
ax.plot(s.index, z(-s), marker="o", ms=3, color="#c55a11", label="TF-IDF tightening-language score (sign reversed)")
ax.plot(s.index, z(sec), marker="s", ms=3, color="#1f4e79", label="All-bank noncurrent ratio, same quarter")
ax.set_ylabel("Standardized value (z-score)")
ax.legend(frameon=False, fontsize=9, loc="lower right")
quarter_ticks(ax, list(s.index))
save(fig, "fig5_tfidf_regime_vs_sector")

# Figure: lag correlations heat maps
lags = pd.read_csv(os.path.join(pdir, "text_sector_lag_correlations.csv"))
names = {"unc_per1k": "Uncertainty", "weak_adj_per1k": "Weakening (adj.)", "credit_per1k": "Credit constraint",
         "fb_neg_share": "FinBERT negative", "tfidf_svd2": "TF-IDF tightening"}
fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.4), sharey=True, sharex=True)
for ax, g in zip(axes.flat, ["All banks", "Under $1B", "$1B-$10B", "Over $10B"]):
    sub = lags[lags["group"] == g]
    mat = sub.pivot(index="measure", columns="lag", values="spearman").loc[list(names)]
    rot = sub.pivot(index="measure", columns="lag", values="rotation_p").loc[list(names)]
    mat.loc["tfidf_svd2"] *= -1   # show the tightening direction, as in the TF-IDF figure
    im = ax.imshow(mat.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            star = "*" if rot.values[i, j] < 0.05 else ""
            ax.text(j, i, f"{mat.values[i, j]:.2f}{star}", ha="center", va="center", fontsize=11)
    ax.set_xticks(range(4)); ax.set_xticklabels([f"+{k}" for k in mat.columns])
    ax.set_title(esc(g), fontsize=12)
for ax in axes[1]:
    ax.set_xlabel("Quarters ahead")
for ax in axes[:, 0]:
    ax.set_yticks(range(len(names))); ax.set_yticklabels(list(names.values()))
fig.colorbar(im, ax=axes, shrink=0.6, label="Spearman correlation")
fig.savefig(os.path.join(fdir, "fig6_lag_correlations.svg"), bbox_inches="tight")
fig.savefig(os.path.join(fdir, "fig6_lag_correlations.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(fdir, "fig6_lag_correlations.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

# Figure: feature relevance (training period)
rel = pd.read_csv(os.path.join(pdir, "feature_relevance.csv")).set_index("feature")
label = {"ncl_ratio": "Current noncurrent ratio", "ncl_change": "Change from last quarter", "ncl_vol4": "Volatility (4 quarters)",
         "worse_streak": "Quarters of worsening in a row", "ROA": "Return on assets", "asset_growth": "Asset growth",
         "deposit_growth": "Deposit growth", "loan_growth": "Loan growth", "equity_to_assets": "Equity / assets",
         "loans_to_assets": "Loans / assets", "deposits_to_assets": "Deposits / assets", "log_assets": "Log assets",
         "unc_per1k": "Text: uncertainty", "weak_adj_per1k": "Text: weakening", "credit_per1k": "Text: credit constraint",
         "fb_neg_share": "Text: FinBERT negative", "tfidf_svd2": "Text: TF-IDF tightening score"}
rel = rel.loc[list(label)]
rel.loc["tfidf_svd2", ["spearman_next_change", "spearman_beyond_current_ratio"]] *= -1   # tightening direction
fig, ax = plt.subplots(figsize=(8, 6.2))
y = np.arange(len(rel))
ax.barh(y - 0.2, rel["spearman_next_change"], height=0.4, color="#1f4e79", label="Spearman with next-quarter change")
ax.barh(y + 0.2, rel["spearman_beyond_current_ratio"], height=0.4, color="#f4b183",
        label="Same, after removing the current-ratio effect")
ax.set_yticks(y); ax.set_yticklabels([label[f] for f in rel.index]); ax.invert_yaxis()
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Spearman correlation (training pairs, outcomes 2021Q2-2024Q4)")
ax.legend(frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=1)
save(fig, "fig7_feature_relevance")

# Figure: model errors by outcome quarter (dot plot, so the axis need not start at 0)
mq = pd.read_csv(os.path.join(pdir, "model_errors_by_quarter.csv"))
order = ["Persistence", "Current ratio only (RF)", "Financial (RF)", "Financial + text (RF)"]
styles = [("#404040", "o", "-"), ("#9dc3e6", "^", "--"), ("#1f4e79", "s", "-"), ("#c55a11", "D", "-")]
qs = sorted(mq["outcome_q"].unique())
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
for ax, metric in zip(axes, ["MAE", "RMSE"]):
    piv = mq.pivot_table(index="outcome_q", columns="model", values=metric).loc[qs, order]
    for m, (c, mk, ls) in zip(order, styles):
        ax.plot(range(len(qs)), piv[m], marker=mk, ls=ls, color=c, label=m, ms=6, lw=1.4)
    ax.set_xticks(range(len(qs))); ax.set_xticklabels([q[2:] for q in qs], fontsize=10)
    ax.axvline(3.5, color="black", ls=":", lw=1)
    ax.set_ylabel(metric + " (percentage points)")
    ax.set_xlabel("Outcome quarter (validation | test)")
axes[0].legend(frameon=False, fontsize=9.5, loc="upper left")
save(fig, "fig8_model_errors")
print(sorted(os.listdir(fdir)))
