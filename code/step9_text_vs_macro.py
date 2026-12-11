"""Step 9 (instructor's feedback, point 8): with only 22 quarterly text values, does FOMC
text tell us anything about later sector credit quality that the sector's own recent
trend and standard macroeconomic indicators do not?
All analysis is at the quarter level (one row per quarter), so thousands of bank records
that share the same text values are never counted as separate evidence.
  (a) partial correlation: text vs the later change in the sector ratio after removing
      what the trend and macro indicators explain (rotation test for the p-value);
  (b) out-of-sample check: small regressions refitted each quarter on past quarters only
      (expanding window), with and without one text measure.
Run:  python step9_text_vs_macro.py <project folder>
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from bank_text_tools import macro_quarterly

project = sys.argv[1]
pdir = os.path.join(project, "data", "processed")
TEXT = ["unc_per1k", "weak_adj_per1k", "credit_per1k", "fb_neg_share", "tfidf_svd2"]
MACRO_BASE = ["fedfunds", "credit_spread"]          # chosen in advance: policy rate and credit conditions
GROUPS = ["All banks", "Under $1B", "$1B-$10B", "Over $10B"]
MIN_TRAIN = 10                                       # first forecast uses 10 past quarters

text_q = pd.read_csv(os.path.join(pdir, "text_quarterly_all.csv")).set_index("release_q")[TEXT]
macro = macro_quarterly(os.path.join(project, "data", "macro_raw"))
sector = pd.read_csv(os.path.join(pdir, "sector_ratio_by_group.csv")).pivot(
    index="quarter", columns="group", values="sector_ratio")
quarters = list(sector.index)


def ols_fit_predict(X_tr, y_tr, X_te):
    A = np.column_stack([np.ones(len(X_tr)), X_tr])
    beta, *_ = np.linalg.lstsq(A, y_tr, rcond=None)
    return np.column_stack([np.ones(len(X_te)), X_te]) @ beta


def residual(y, X):
    A = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return y - A @ beta


def rotation_p(x, y, stat):
    """Shift x around the circle (keeps its slow pattern) and count shifts at least as strong."""
    n = len(x)
    null = [abs(stat(np.roll(x, s), y)) for s in range(1, n)]
    return (np.sum(np.array(null) >= abs(stat(x, y))) + 1) / n


def spearman(a, b):
    return spearmanr(a, b).statistic


partial_rows, oos_rows = [], []
for group in GROUPS:
    for k in [1, 4]:
        rows = []
        for t in text_q.index:
            if t in quarters and quarters.index(t) + k < len(quarters) and quarters.index(t) >= 1:
                i = quarters.index(t)
                rows.append({"quarter": t, "y": sector.iloc[i + k][group] - sector.iloc[i][group],
                             "trend": sector.iloc[i][group] - sector.iloc[i - 1][group],
                             **macro.loc[t, MACRO_BASE].to_dict(), **text_q.loc[t].to_dict()})
        d = pd.DataFrame(rows)
        y = d["y"].to_numpy()
        base = d[["trend"] + MACRO_BASE].to_numpy()
        # (a) partial correlations
        ry = residual(y, base)
        for m in TEXT:
            rx = residual(d[m].to_numpy(), base)
            partial_rows.append({"group": group, "horizon_q": k, "measure": m, "n_quarters": len(d),
                                 "raw_spearman": spearman(d[m], y), "raw_rotation_p": rotation_p(d[m].to_numpy(), y, spearman),
                                 "partial_spearman": spearman(rx, ry), "partial_rotation_p": rotation_p(rx, ry, spearman)})
        # (b) expanding-window forecasts
        specs = {"Average change so far": [], "Sector trend": ["trend"],
                 "Sector trend + macro": ["trend"] + MACRO_BASE}
        specs.update({f"Sector trend + macro + {m}": ["trend"] + MACRO_BASE + [m] for m in TEXT})
        for name, cols in specs.items():
            errs = []
            for j in range(MIN_TRAIN + k - 1, len(d)):
                tr = d.iloc[: j - (k - 1)]                       # rows whose outcome is known by quarter j
                if cols:
                    p = ols_fit_predict(tr[cols].to_numpy(), tr["y"].to_numpy(), d.iloc[[j]][cols].to_numpy())[0]
                else:
                    p = tr["y"].mean()
                errs.append(abs(d.iloc[j]["y"] - p))
            oos_rows.append({"group": group, "horizon_q": k, "model": name, "forecasts": len(errs),
                             "MAE_pp": float(np.mean(errs))})
partial = pd.DataFrame(partial_rows)
partial.to_csv(os.path.join(pdir, "text_partial_correlations.csv"), index=False)
oos = pd.DataFrame(oos_rows)
oos.to_csv(os.path.join(pdir, "text_vs_macro_quarter_oos.csv"), index=False)

piv = oos.pivot_table(index=["group", "horizon_q"], columns="model", values="MAE_pp")
base_mae = piv["Sector trend + macro"]
text_cols = [c for c in piv.columns if c.startswith("Sector trend + macro + ")]
res = {
    "partial_tests": len(partial),
    "partial_p_below_05": int((partial["partial_rotation_p"] < 0.05).sum()),
    "raw_p_below_05": int((partial["raw_rotation_p"] < 0.05).sum()),
    "expected_false_positives_at_05": len(partial) * 0.05,
    "oos_cells": int(len(piv) * len(text_cols)),
    "oos_text_beats_trend_macro": int(sum((piv[c] < base_mae).sum() for c in text_cols)),
    "oos_text_beats_trend_macro_by_10pct": int(sum((piv[c] < 0.9 * base_mae).sum() for c in text_cols)),
    "oos_macro_beats_trend": int((piv["Sector trend + macro"] < piv["Sector trend"]).sum()),
    "oos_trend_beats_average": int((piv["Sector trend"] < piv["Average change so far"]).sum()),
    "oos_cells_base": int(len(piv)),
}
with open(os.path.join(pdir, "results_step9.json"), "w") as fh:
    json.dump(res, fh, indent=1)
pd.set_option("display.width", 250)
print(json.dumps(res, indent=1))
print(partial.round(3).sort_values("partial_rotation_p").head(12).to_string())
print(piv.round(3).to_string())
