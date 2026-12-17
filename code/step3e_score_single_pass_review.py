"""Step 3e: score the single labeling pass of the 240 review sentences.
The labels are in data/labels/review_labels_240_single_pass.csv (same sentences and label
definitions as the review packets; one labeler, so no agreement statistic).
Reports, against the answer key (data/labels/human_review_key.csv):
  - FinBERT accuracy and its confusion table on 60 sentences (20 per FinBERT label);
  - precision of each dictionary (real / (real + false)) with a 95% Wilson interval,
    overall and by period (training period vs 2024Q4-2026Q2), and the share negated;
  - false negatives: sentences without any match that express one of the three ideas.
Run:  python step3e_score_single_pass_review.py <project folder>
"""
import json
import os
import sys

import pandas as pd

from step3d_score_human_review import wilson


def score(project):
    """Score the single-pass labels; write a CSV and a JSON file to data/processed."""
    key = pd.read_csv(os.path.join(project, "data", "labels", "human_review_key.csv")).set_index("id")
    lab = pd.read_csv(os.path.join(project, "data", "labels", "review_labels_240_single_pass.csv"),
                      keep_default_na=False).set_index("id")
    res = {}

    # FinBERT: share of sentences where FinBERT's label equals ours
    f = lab[lab.index.str.startswith("F")]
    truth = f["label"]
    fb = key.loc[f.index, "fb_label"].str.lower()
    res["finbert"] = {"sentences": int(len(f)),
                      "accuracy": float((fb == truth).mean()),
                      "accuracy_by_finbert_label": (fb == truth).groupby(fb).mean().round(3).to_dict(),
                      "confusion_rows_finbert_cols_labeler": pd.crosstab(fb, truth).to_dict(orient="index"),
                      "unsure": int((f["unsure"] == "yes").sum())}

    # dictionaries: precision overall and by period
    d = lab[lab.index.str.startswith("D")].join(key[["list", "period"]])
    rows = []
    for (lst, period), g in list(d.groupby(["list", "period"])) + [((l, "all"), g) for l, g in d.groupby("list")]:
        real, false, neg = (g["label"] == "real").sum(), (g["label"] == "false").sum(), (g["label"] == "negated").sum()
        lo, hi = wilson(real, real + false)
        rows.append({"list": lst, "period": period, "sentences": len(g), "real": int(real), "false": int(false),
                     "negated": int(neg), "precision": real / max(real + false, 1), "ci_low": lo, "ci_high": hi,
                     "unsure": int((g["unsure"] == "yes").sum())})
    tab = pd.DataFrame(rows).sort_values(["list", "period"])

    # false negatives among sentences without any dictionary match
    u = lab[lab.index.str.startswith("U")]
    res["false_negatives"] = {c: int((u[c] == "yes").sum()) for c in ["uncertainty", "weakening", "tighter_credit"]}
    res["false_negatives"]["sentences"] = int(len(u))

    out = os.path.join(project, "data", "processed")
    tab.to_csv(os.path.join(out, "review_single_pass_dictionary_precision.csv"), index=False)
    with open(os.path.join(out, "results_step3e.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    print(json.dumps(res, indent=1, default=str))
    print(tab.round(3).to_string(index=False))
    return res


if __name__ == "__main__":
    score(sys.argv[1])
