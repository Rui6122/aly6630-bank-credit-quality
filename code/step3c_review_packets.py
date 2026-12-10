"""Step 3c: review packets for two team members (instructor feedback on the draft, points 6 and 7).
Each reviewer labels the same 240 sentences on their own, without seeing any model output:
  sheet 1  60 sentences for checking FinBERT (20 per FinBERT label, reviewers do not see the label);
  sheet 2  120 dictionary matches (40 per list: the 20 from the first check, 2021 Q1-2024 Q3,
           plus 20 from 2024 Q4-2026 Q2; the credit list has only 1 later sentence, so the
           rest come from the unused training-period sentences);
  sheet 3  60 sentences with no dictionary match, for finding false negatives
           (30 that FinBERT labels negative, 30 others, so the miss rate can be weighted back).
The hidden information (FinBERT label, stratum, period, the label from the first check) goes to
data/labels/human_review_key.csv, which the reviewers should not open.
Needs openpyxl.   Run:  python step3c_review_packets.py <project folder>
"""
import os
import re
import sys

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

project = sys.argv[1]
pdir = os.path.join(project, "data", "processed")
SEED = 6631
CREDIT_WORDS = {"credit", "lending", "loan", "loans"}            # same lists as bank_text_tools.py
TIGHT_WORDS = {"tight", "tighter", "tightened", "tightening", "restrictive",
               "stringent", "constrained", "constraints", "limited", "reduced"}

s = pd.read_csv(os.path.join(pdir, "minutes_sentences_finbert.csv")).drop_duplicates(["file", "sentence"])
s["period"] = np.where(s["release_q"] <= "2024Q3", "2021Q1-2024Q3", "2024Q4-2026Q2")
first = pd.read_csv(os.path.join(project, "data", "labels", "dictionary_review_labels.csv"))
used = set(zip(first["file"], first["sentence"]))


def credit_words(sentence):
    w = set(re.findall(r"[a-z]+", sentence.lower()))
    return ", ".join(sorted(w & CREDIT_WORDS)) + " + " + ", ".join(sorted(w & TIGHT_WORDS))


# ------------------------------------------------ sheet 2: dictionary matches (40 per list)
rows = []
for cat, mask, terms in [("uncertainty", s["unc_n"] > 0, "unc_terms"),
                         ("economic weakening", s["weak_n"] > 0, "weak_terms"),
                         ("credit constraint", s["credit_sent"] == 1, None)]:
    old = first[first["category"] == cat].merge(s, on=["file", "sentence", "release_q"], how="left")
    old = old.rename(columns={"id": "first_check_id"})
    old = old.assign(source="first check (its label kept in key)", first_check_label=old["label"])
    pool = s[mask & ~pd.Series([(f, t) in used for f, t in zip(s["file"], s["sentence"])], index=s.index)]
    late = pool[pool["period"] == "2024Q4-2026Q2"]
    new = late.sample(n=min(20, len(late)), random_state=SEED)
    if len(new) < 20:                                     # credit list: fill from the unused earlier sentences
        new = pd.concat([new, pool[pool["period"] == "2021Q1-2024Q3"].sample(n=20 - len(new), random_state=SEED)])
    new = new.assign(source="new draw", first_check_label="")
    both = pd.concat([old, new], ignore_index=True).assign(list=cat)
    both["matched_words"] = [credit_words(x) if terms is None else str(m).replace(";", ", ")
                             for x, m in zip(both["sentence"], both[terms] if terms else both["sentence"])]
    rows.append(both)
dic = pd.concat(rows, ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)
dic["id"] = [f"D{i:03d}" for i in range(1, len(dic) + 1)]

# ------------------------------------------------ sheet 3: no match in any list (false negatives)
taken = used | set(zip(dic["file"], dic["sentence"]))
none = s[(s["unc_n"] == 0) & (s["weak_n"] == 0) & (s["credit_sent"] == 0)].copy()
none["stratum"] = np.where(none["fb_label"] == "negative", "FinBERT negative", "FinBERT not negative")
strata_size = none["stratum"].value_counts().to_dict()
unm = pd.concat([g.sample(n=30, random_state=SEED) for _, g in none.groupby("stratum")])
unm = unm.sample(frac=1, random_state=SEED).reset_index(drop=True)
unm["id"] = [f"U{i:02d}" for i in range(1, len(unm) + 1)]
unm["stratum_size"] = unm["stratum"].map(strata_size)
taken |= set(zip(unm["file"], unm["sentence"]))

# ------------------------------------------------ sheet 1: FinBERT (20 per predicted label)
rest = s[~pd.Series([(f, t) in taken for f, t in zip(s["file"], s["sentence"])], index=s.index)]
fb = pd.concat([g.sample(n=20, random_state=SEED) for _, g in rest.groupby("fb_label")])
fb = fb.sample(frac=1, random_state=SEED).reset_index(drop=True)
fb["id"] = [f"F{i:02d}" for i in range(1, len(fb) + 1)]

# ------------------------------------------------ hidden key for scoring
key = pd.concat([
    fb.assign(sheet="1_FinBERT")[["id", "sheet", "file", "release_q", "period", "sentence", "fb_label",
                                  "fb_negative", "fb_positive", "fb_neutral"]],
    dic.assign(sheet="2_Dictionary_matches")[["id", "sheet", "file", "release_q", "period", "sentence", "list",
                                              "matched_words", "source", "first_check_id", "first_check_label", "fb_label"]],
    unm.assign(sheet="3_No_match")[["id", "sheet", "file", "release_q", "period", "sentence", "stratum",
                                    "stratum_size", "fb_label"]],
], ignore_index=True)
key.to_csv(os.path.join(project, "data", "labels", "human_review_key.csv"), index=False)

# ------------------------------------------------ the two packets (identical, labeled separately)
INTRO = [
    "Sentence review for the final project (instructor feedback on the draft, points 6 and 7)",
    "",
    "Two team members label the same sentences independently. Please work alone, and do not discuss the",
    "sentences with the other reviewer until you have both finished; we will compare the two sets of labels",
    "and report how often you agree. Please do not use AI tools for these labels: the instructor asked for",
    "human judgment. About 75 minutes in total. Save the file and send it back to Rui.",
    "",
    "Sheet 1_FinBERT (60 sentences). Read each sentence as a statement about the economy or financial",
    "conditions, from a central bank's point of view, and choose one label:",
    "  negative = conditions are bad or getting worse, or the sentence stresses a risk",
    "             (weaker spending, rising unemployment, tighter credit, inflation too high or not coming down)",
    "  positive = conditions are good or improving, or a risk is easing",
    "             (solid job gains, inflation moving down toward 2 percent, supply problems easing)",
    "  neutral  = factual, procedural, or mixed with no clear direction (e.g. describing a policy decision)",
    "",
    "Sheet 2_Dictionary_matches (120 sentences). Each sentence contains a word from the list shown.",
    "Judge how the matched word is used:",
    "  real    = used in the intended sense: uncertainty about the outlook (uncertainty list), a weaker",
    "            economy or labor market (economic weakening list), tighter credit or lending conditions",
    "            for households or businesses (credit constraint list)",
    "  false   = used in another sense, e.g. 'inflation slowed', 'slowing the pace of rate increases',",
    "            'volatile components of GDP', 'tighter monetary policy' (not bank credit)",
    "  negated = the sentence says the condition is smaller, absent, or easing,",
    "            e.g. 'less uncertainty', 'would reduce uncertainty', 'credit had not tightened'",
    "",
    "Sheet 3_No_match (60 sentences). These contain no word from any list. For each idea, answer yes or no:",
    "  uncertainty      = uncertainty about the economic or policy outlook",
    "  weakening        = weaker activity, spending, investment, or labor market (actual or expected)",
    "  tighter_credit   = tighter lending standards or credit conditions, or harder access to credit",
    "  If you answer yes, write the words that carry the meaning in 'words' (this shows what the lists miss).",
    "",
    "In every sheet, set 'unsure' to yes when a sentence could reasonably go either way, and add a short note",
    "if it helps. Every sentence needs a label (sheet 1 and 2) or three yes/no answers (sheet 3).",
]


SHOWN = {"id", "release_q", "list", "matched_words", "sentence"}


def write_sheet(wb, name, df, cols, widths, lists):
    ws = wb.create_sheet(name)
    ws.append(cols)
    for _, r in df.iterrows():
        ws.append([r[c] if c in SHOWN else None for c in cols])   # reviewer columns start empty
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="DDDDDD")
    for i, w in enumerate(widths):
        ws.column_dimensions[chr(65 + i)].width = w
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "A2"
    for col, options in lists.items():
        dv = DataValidation(type="list", formula1='"' + ",".join(options) + '"', allow_blank=True)
        ws.add_data_validation(dv)
        letter = chr(65 + cols.index(col))
        dv.add(f"{letter}2:{letter}{len(df) + 1}")


out_dir = os.path.join(project, "review_packets")
os.makedirs(out_dir, exist_ok=True)
for reviewer in ["A", "B"]:
    wb = Workbook()
    ws = wb.active
    ws.title = "instructions"
    ws.append([f"Reviewer {reviewer} — name: ______________________"])
    ws["A1"].font = Font(bold=True)
    for line in INTRO:
        ws.append([line])
    ws.column_dimensions["A"].width = 120
    write_sheet(wb, "1_FinBERT", fb, ["id", "release_q", "sentence", "your_label", "unsure", "note"],
                [6, 10, 95, 12, 8, 30], {"your_label": ["negative", "neutral", "positive"], "unsure": ["yes"]})
    write_sheet(wb, "2_Dictionary_matches", dic,
                ["id", "release_q", "list", "matched_words", "sentence", "your_label", "unsure", "note"],
                [6, 10, 18, 20, 90, 12, 8, 30], {"your_label": ["real", "false", "negated"], "unsure": ["yes"]})
    write_sheet(wb, "3_No_match", unm,
                ["id", "release_q", "sentence", "uncertainty", "weakening", "tighter_credit", "words", "unsure", "note"],
                [6, 10, 90, 12, 12, 13, 22, 8, 24],
                {"uncertainty": ["yes", "no"], "weakening": ["yes", "no"], "tighter_credit": ["yes", "no"],
                 "unsure": ["yes"]})
    wb.save(os.path.join(out_dir, f"review_packet_reviewer_{reviewer}.xlsx"))

print("sheet sizes:", {"FinBERT": len(fb), "dictionary": len(dic), "no match": len(unm)})
print("dictionary by list and source:\n", dic.groupby(["list", "source"]).size().to_string())
print("dictionary by period:", dic["period"].value_counts().to_dict())
print("FinBERT sample by label:", fb["fb_label"].value_counts().to_dict(), "| by period:", fb["period"].value_counts().to_dict())
print("no-match strata (population):", strata_size)
