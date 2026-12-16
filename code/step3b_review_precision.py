"""Step 3b: precision of the three dictionaries in the 60-sentence review sample.
The labels (real / false / negated) are in data/labels/dictionary_review_labels.csv;
they come from a single labeling pass and are not an independent check.
  (a) precision of each list, with a 95% Wilson interval, before and after the
      negation and price-context rules;
  (b) a sensitivity check: tighten the weakening rules so that they would also remove
      the false matches found in the sample, recount all sentences, and see how much
      the quarterly weakening measure and its lag correlations change.
Run:  python step3b_review_precision.py <project folder>
"""
import ast
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from bank_text_tools import find_term_matches

project = sys.argv[1]
code_dir = os.path.dirname(os.path.abspath(__file__))
pdir = os.path.join(project, "data", "processed")
labels = pd.read_csv(os.path.join(project, "data", "labels", "dictionary_review_labels.csv"))
sents = pd.read_csv(os.path.join(pdir, "minutes_sentences.csv"))


def wilson(k, n, z=1.96):
    """95% Wilson score interval for a share k / n."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


# ------------------------------------------------ (a) rule result for each sampled sentence
rule = sents[["file", "sentence", "unc_n", "unc_negated", "weak_n", "weak_negated", "weak_price"]].drop_duplicates()
lab = labels.merge(rule, on=["file", "sentence"], how="left", validate="one_to_one")
weak_kept = (lab["weak_n"] - lab["weak_negated"] - lab["weak_price"]).clip(lower=0) > 0   # same rule as step 2
lab["kept_by_rules"] = np.where(lab["category"] == "uncertainty", lab["unc_n"] - lab["unc_negated"] > 0,
                       np.where(lab["category"] == "economic weakening", weak_kept, True))
lab.drop(columns=["unc_n", "unc_negated", "weak_n", "weak_negated", "weak_price"]).to_csv(
    os.path.join(pdir, "dictionary_review_labeled.csv"), index=False)

rows = []
for cat in ["uncertainty", "economic weakening", "credit constraint"]:
    d = lab[lab["category"] == cat]
    kept = d[d["kept_by_rules"]]
    n, k = len(kept), int((kept["label"] == "real").sum())
    # flip the borderline labels: real -> not real, and false/negated -> real
    flip = (kept["borderline"] == "yes")
    k_flip = int(((kept["label"] == "real") ^ flip).sum())
    lo, hi = wilson(k, n)
    rows.append({"list": cat, "sampled": len(d), "real": int((d["label"] == "real").sum()),
                 "false": int((d["label"] == "false").sum()), "negated": int((d["label"] == "negated").sum()),
                 "precision_before_rules": (d["label"] == "real").mean(),
                 "removed_by_rules": int((~d["kept_by_rules"]).sum()),
                 "removed_that_were_real": int(((~d["kept_by_rules"]) & (d["label"] == "real")).sum()),
                 "kept": n, "real_kept": k, "precision": k / n, "ci_low": lo, "ci_high": hi,
                 "borderline": int((d["borderline"] == "yes").sum()), "precision_borderline_flipped": k_flip / n})
prec = pd.DataFrame(rows)
prec.to_csv(os.path.join(pdir, "dictionary_precision.csv"), index=False)
res = {"precision": prec.round(4).to_dict(orient="records")}

# ------------------------------------------------ (b) sensitivity check for the weakening list
tree = ast.parse(open(os.path.join(code_dir, "step2_text.py"), encoding="utf-8").read())
sets = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id in ("WEAKENING", "PRICE_WORDS")}
WEAKENING, PRICE_WORDS = sets["WEAKENING"], sets["PRICE_WORDS"]
PRICE_WORDS_2 = PRICE_WORDS | {"rent", "rents"}            # rents are prices too (sample sentence 31)


def near(words, word, vocab, window):
    for i, w in enumerate(words):
        if w == word and any(n in vocab for n in words[max(0, i - window): i + window + 1]):
            return True
    return False


def policy_pace(words, word):
    """'slowing the pace of increase / runoff': the Committee slowing its own actions."""
    return any(w == word and words[i + 1: i + 3] == ["the", "pace"] for i, w in enumerate(words))


kept_old, kept_new, newly_removed = [], [], []
for s in sents["sentence"]:
    words = re.findall(r"[a-z]+", s.lower())
    old = new = 0
    for w, neg in find_term_matches(s, WEAKENING):
        drop_old = neg or near(words, w, PRICE_WORDS, 4)
        drop_new = drop_old or near(words, w, PRICE_WORDS_2, 6) or policy_pace(words, w)
        old += not drop_old
        new += not drop_new
        if drop_new and not drop_old:
            newly_removed.append((w, s))
    kept_old.append(old)
    kept_new.append(new)
sents["weak_kept_old"], sents["weak_kept_new"] = kept_old, kept_new
words_q = pd.read_csv(os.path.join(pdir, "text_quarterly_dictionary.csv")).set_index("release_q")["words"]
q = sents.groupby("release_q")[["weak_kept_old", "weak_kept_new"]].sum()
q = q.div(words_q, axis=0) * 1000
text_q = pd.read_csv(os.path.join(pdir, "text_quarterly_all.csv")).set_index("release_q")
q["weak_adj_per1k_step2"] = text_q["weak_adj_per1k"]

sector = pd.read_csv(os.path.join(pdir, "sector_ratio_by_group.csv"))
wide = sector.pivot(index="quarter", columns="group", values="sector_ratio")
quarters = list(wide.index)
lag_rows = []
for group in ["All banks", "Under $1B", "$1B-$10B", "Over $10B"]:
    for k in [1, 2, 3, 4]:                                   # same alignment as step 5
        ts = [t for t in q.index if t in quarters and quarters.index(t) + k < len(quarters)]
        y = [wide.loc[quarters[quarters.index(t) + k], group] - wide.loc[t, group] for t in ts]
        lag_rows.append({"group": group, "lag": k,
                         "rho_original": spearmanr(q.loc[ts, "weak_kept_old"], y).statistic,
                         "rho_revised": spearmanr(q.loc[ts, "weak_kept_new"], y).statistic})
lagdf = pd.DataFrame(lag_rows)
mean_by_group = lagdf.groupby("group")[["rho_original", "rho_revised"]].mean()
res["sensitivity"] = {
    "matches_kept_original": int(sents["weak_kept_old"].sum()),
    "matches_kept_revised": int(sents["weak_kept_new"].sum()),
    "extra_matches_removed": len(newly_removed),
    "original_recount_equals_step2": bool(np.allclose(q["weak_kept_old"], q["weak_adj_per1k_step2"])),
    "spearman_original_vs_revised_22q": float(spearmanr(q["weak_kept_old"], q["weak_kept_new"]).statistic),
    "mean_rho_lags_1_4_by_group": mean_by_group.round(3).to_dict(orient="index"),
    "max_abs_change_in_lag_rho": float((lagdf["rho_revised"] - lagdf["rho_original"]).abs().max()),
}
q.round(4).to_csv(os.path.join(pdir, "weakening_sensitivity_by_quarter.csv"))

with open(os.path.join(pdir, "results_step3b.json"), "w") as fh:
    json.dump(res, fh, indent=1)
print(prec.round(3).to_string())
print(json.dumps(res["sensitivity"], indent=1))
print("\nmatches removed only by the revised rules:")
for w, s in newly_removed:
    print(f"  [{w}] {s[:150]}")
