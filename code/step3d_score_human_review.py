"""Step 3d: score the human review of the text measures (instructor feedback, points 6-7 on
the draft and point 9 on the November report).
Two team members label the same 240 sentences independently in
review_packets/review_packet_reviewer_A.xlsx and ..._B.xlsx (no AI tools). This script
reads both packets and the answer key (data/labels/human_review_key.csv) and reports:
  - agreement between the two reviewers (Cohen's kappa) for each sheet;
  - FinBERT accuracy against each reviewer and against the sentences both agree on;
  - precision of each dictionary (real matches / (real + false)), and the share negated;
  - false negatives: sentences without a match that a reviewer says do express the idea.
If the packets are not filled in yet, it says how many labels are missing and stops.
Run:  python step3d_score_human_review.py <project folder>
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

SHEETS = {"1_FinBERT": "your_label", "2_Dictionary_matches": "your_label"}
NO_MATCH = ["uncertainty", "weakening", "tighter_credit"]


def wilson(k, n, z=1.96):
    """95% Wilson score interval for a proportion k/n."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (centre - half, centre + half)


def read_packet(path):
    """Return the three labelled sheets of one reviewer's packet as data frames."""
    return {s: pd.read_excel(path, sheet_name=s) for s in ["1_FinBERT", "2_Dictionary_matches", "3_No_match"]}


def missing_labels(packet):
    """Number of empty label cells in one packet."""
    n = packet["1_FinBERT"]["your_label"].isna().sum() + packet["2_Dictionary_matches"]["your_label"].isna().sum()
    n += packet["3_No_match"][NO_MATCH].isna().sum().sum()
    return int(n)


def clean(s):
    return s.astype(str).str.strip().str.lower()


def score(project):
    rdir = os.path.join(project, "review_packets")
    key = pd.read_csv(os.path.join(project, "data", "labels", "human_review_key.csv"))
    A = read_packet(os.path.join(rdir, "review_packet_reviewer_A.xlsx"))
    B = read_packet(os.path.join(rdir, "review_packet_reviewer_B.xlsx"))
    gaps = {"A": missing_labels(A), "B": missing_labels(B)}
    if gaps["A"] or gaps["B"]:
        print(f"Review not complete: {gaps['A']} empty labels in packet A, {gaps['B']} in packet B. "
              "Nothing scored.")
        return None
    res = {}
    # ---------------------------------------------------------------- FinBERT
    fa = A["1_FinBERT"].set_index("id")["your_label"].pipe(clean)
    fb = B["1_FinBERT"].set_index("id")["your_label"].pipe(clean)
    truth = key.set_index("id").loc[fa.index, "fb_label"].str.lower()
    both = fa[fa == fb]
    res["finbert"] = {"kappa_reviewers": float(cohen_kappa_score(fa, fb.loc[fa.index])),
                      "accuracy_vs_A": float((fa == truth).mean()), "accuracy_vs_B": float((fb.loc[fa.index] == truth).mean()),
                      "sentences_agreed": int(len(both)),
                      "accuracy_on_agreed": float((both == truth.loc[both.index]).mean()),
                      "confusion_on_agreed": pd.crosstab(truth.loc[both.index], both).to_dict()}
    # ---------------------------------------------------------------- dictionaries
    da = A["2_Dictionary_matches"].set_index("id")
    db = B["2_Dictionary_matches"].set_index("id")
    la, lb = clean(da["your_label"]), clean(db["your_label"]).loc[da.index]
    res["dictionary_kappa_reviewers"] = float(cohen_kappa_score(la, lb))
    rows = []
    for lst, g in da.groupby("list"):
        for who, lab in [("A", la), ("B", lb)]:
            v = lab.loc[g.index]
            real, false, neg = int((v == "real").sum()), int((v == "false").sum()), int((v == "negated").sum())
            lo, hi = wilson(real, real + false)
            rows.append({"list": lst, "reviewer": who, "real": real, "false": false, "negated": neg,
                         "precision": real / max(real + false, 1), "ci_low": lo, "ci_high": hi})
        agree = la.loc[g.index] == lb.loc[g.index]
        rows.append({"list": lst, "reviewer": "A and B agree", "real": np.nan, "false": np.nan, "negated": np.nan,
                     "precision": np.nan, "ci_low": np.nan, "ci_high": np.nan,
                     "share_same_label": float(agree.mean())})
    dict_tab = pd.DataFrame(rows)
    # ---------------------------------------------------------------- false negatives
    na = A["3_No_match"].set_index("id")
    nb = B["3_No_match"].set_index("id").loc[na.index]
    fn = {}
    for c in NO_MATCH:
        a, b = clean(na[c]), clean(nb[c])
        fn[c] = {"yes_A": int((a == "yes").sum()), "yes_B": int((b == "yes").sum()),
                 "yes_both": int(((a == "yes") & (b == "yes")).sum()), "sentences": int(len(a)),
                 "kappa": float(cohen_kappa_score(a, b)) if a.nunique() > 1 or b.nunique() > 1 else np.nan}
    res["false_negatives"] = fn
    out = os.path.join(project, "data", "processed")
    dict_tab.to_csv(os.path.join(out, "human_review_dictionary_precision.csv"), index=False)
    with open(os.path.join(out, "results_step3d.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    print(json.dumps(res, indent=1, default=str))
    print(dict_tab.round(3).to_string())
    return res


if __name__ == "__main__":
    score(sys.argv[1])
