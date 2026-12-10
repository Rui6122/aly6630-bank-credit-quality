"""Step 5b: check the quarter-level text vs sector correlations more honestly.
Both series move slowly, so shuffling quarters at random overstates the evidence.
  (1) rotation test: shift the text series around the circle, which keeps its
      slow pattern, and see how often a shifted series correlates as strongly;
  (2) use the quarter-to-quarter change in the text measure instead of its level.
Run:  python step5b_lag_robustness.py <project folder>
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

project = sys.argv[1]
pdir = os.path.join(project, "data", "processed")
text_q = pd.read_csv(os.path.join(pdir, "text_quarterly_all.csv")).set_index("release_q")
sector = pd.read_csv(os.path.join(pdir, "sector_ratio_by_group.csv"))
wide = sector.pivot(index="quarter", columns="group", values="sector_ratio")
lags = pd.read_csv(os.path.join(pdir, "text_sector_lag_correlations.csv"))
TEXT = ["unc_per1k", "weak_adj_per1k", "credit_per1k", "fb_neg_share", "tfidf_svd2"]
quarters = list(wide.index)


def rotation_p(x, y):
    """Share of circular shifts of x whose |Spearman| with y is at least as large
    as the real one (the real alignment counts as one of the shifts)."""
    obs = abs(spearmanr(x, y).statistic)
    shifted = [abs(spearmanr(np.roll(x, s), y).statistic) for s in range(1, len(x))]
    return (1 + sum(r >= obs for r in shifted)) / len(x)


rot_p, diff_rho, diff_p = [], [], []
for _, row in lags.iterrows():
    k, g, m = int(row["lag"]), row["group"], row["measure"]
    ts = [t for t in text_q.index if t in quarters and quarters.index(t) + k < len(quarters)]
    x = text_q.loc[ts, m].to_numpy(float)
    y = np.array([wide.loc[quarters[quarters.index(t) + k], g] - wide.loc[t, g] for t in ts])
    rot_p.append(rotation_p(x, y))
    dx = np.diff(x)                      # change in the text measure from the previous quarter
    r = spearmanr(dx, y[1:]).statistic
    diff_rho.append(r)
    diff_p.append(rotation_p(dx, y[1:]))
lags["rotation_p"] = rot_p
lags["diff_spearman"] = diff_rho
lags["diff_rotation_p"] = diff_p
lags.to_csv(os.path.join(pdir, "text_sector_lag_correlations.csv"), index=False)

summary = {"tests": len(lags),
           "naive_shuffle_p_below_05": int((lags["perm_p"] < 0.05).sum()),
           "rotation_p_below_05": int((lags["rotation_p"] < 0.05).sum()),
           "rotation_p_at_or_below_10": int((lags["rotation_p"] <= 0.10).sum()),
           "diff_rotation_p_below_05": int((lags["diff_rotation_p"] < 0.05).sum()),
           "diff_abs_rho_above_044": int((lags["diff_spearman"].abs() > 0.44).sum())}
best = lags.sort_values("rotation_p").head(10)
summary["best_rotation"] = best[["group", "lag", "measure", "n_quarters", "spearman", "perm_p",
                                 "rotation_p", "diff_spearman", "diff_rotation_p"]].round(3).to_dict(orient="records")
by_group = lags.groupby(["measure", "group"])["spearman"].mean().unstack().round(3)
summary["mean_rho_over_lags"] = by_group.to_dict(orient="index")
with open(os.path.join(pdir, "results_step5b.json"), "w") as fh:
    json.dump(summary, fh, indent=1)
print(json.dumps({k: v for k, v in summary.items() if k not in ("best_rotation", "mean_rho_over_lags")}, indent=1))
print(best.round(3).to_string())
print("\nmean Spearman over lags 1-4 (levels):\n", by_group.to_string())
print("\nall rows, lag 1:\n", lags[lags["lag"] == 1].round(3).to_string())
