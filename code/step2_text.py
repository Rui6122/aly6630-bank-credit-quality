"""Step 2: clean the FOMC minutes and build quarterly text measures.
Run:  python step2_text.py <project folder>
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from bank_text_tools import (extract_outlook_section, count_words, split_sentences,
                             find_term_matches, is_credit_constraint_sentence)

project = sys.argv[1]
raw_dir = os.path.join(project, "data", "minutes_raw")
out_dir = os.path.join(project, "data", "processed")

# Dictionary version 1 (fixed before looking at any outcome data)
UNCERTAINTY = {"uncertain", "uncertainty", "uncertainties", "unclear", "unpredictable",
               "unknown", "volatile", "volatility"}
WEAKENING = {"weak", "weaker", "weakened", "weakening", "weakness", "slow", "slower",
             "slowed", "slowing", "slowdown", "soft", "softer", "softened", "softening",
             "softness", "decline", "declined", "declines", "declining", "contraction",
             "contracted", "recession", "downturn", "deteriorate", "deteriorated",
             "deteriorating", "deterioration"}
PRICE_WORDS = {"inflation", "prices", "price"}   # 'inflation slowed' is not economic weakening


def near_price_word(sentence, word, window=4):
    """True when the matched word sits within `window` words of 'inflation' or
    'prices', e.g. 'inflation had slowed' (good news, not a weaker economy)."""
    words = re.findall(r"[a-z]+", sentence.lower())
    for i, w in enumerate(words):
        if w == word:
            nearby = words[max(0, i - window): i + window + 1]
            if any(n in PRICE_WORDS for n in nearby):
                return True
    return False


manifest = pd.read_csv(os.path.join(out_dir, "minutes_manifest.csv"))
manifest["release_date"] = pd.to_datetime(manifest["release_date"])
manifest["release_q"] = manifest["release_date"].dt.to_period("Q").astype(str)

doc_rows, sent_rows = [], []
for _, doc in manifest.iterrows():
    html = open(os.path.join(raw_dir, doc["file"]), "rb").read()
    section, n_par = extract_outlook_section(html)
    assert section, f"section not found in {doc['file']}"
    sentences = split_sentences(section)
    doc_rows.append({"file": doc["file"], "meeting_end": doc["meeting_end"],
                     "release_date": doc["release_date"].date(), "release_q": doc["release_q"],
                     "paragraphs": n_par, "words": count_words(section),
                     "sentences": len(sentences), "first_words": " ".join(section.split()[:12]),
                     "last_words": " ".join(section.split()[-12:]), "text": section})
    for k, s in enumerate(sentences):
        unc = find_term_matches(s, UNCERTAINTY)
        weak = find_term_matches(s, WEAKENING)
        weak_price = [w for w, neg in weak if near_price_word(s, w)]
        credit = is_credit_constraint_sentence(s)
        sent_rows.append({"file": doc["file"], "release_q": doc["release_q"], "sent_id": k,
                          "sentence": s, "words": count_words(s),
                          "unc_n": len(unc), "unc_negated": sum(neg for _, neg in unc),
                          "unc_terms": ";".join(w for w, _ in unc),
                          "weak_n": len(weak), "weak_negated": sum(neg for _, neg in weak),
                          "weak_price": len(weak_price),
                          "weak_terms": ";".join(w for w, _ in weak),
                          "credit_sent": int(credit)})

docs = pd.DataFrame(doc_rows)
sents = pd.DataFrame(sent_rows)
docs.drop(columns="text").to_csv(os.path.join(out_dir, "minutes_sections.csv"), index=False)
docs[["file", "release_q", "text"]].to_csv(os.path.join(out_dir, "minutes_section_text.csv"), index=False)
sents.to_csv(os.path.join(out_dir, "minutes_sentences.csv"), index=False)

# ------------------------------------------------ quarterly scores per 1,000 words
sents["weak_adj"] = (sents["weak_n"] - sents["weak_negated"] - sents["weak_price"]).clip(lower=0)
sents["unc_adj"] = sents["unc_n"] - sents["unc_negated"]
q = sents.groupby("release_q").agg(words=("words", "sum"), sentences=("sent_id", "size"),
                                   unc=("unc_n", "sum"), unc_adj=("unc_adj", "sum"),
                                   weak=("weak_n", "sum"), weak_adj=("weak_adj", "sum"),
                                   credit=("credit_sent", "sum"))
q["docs"] = docs.groupby("release_q").size()
for col in ["unc", "unc_adj", "weak", "weak_adj", "credit"]:
    q[col + "_per1k"] = q[col] / q["words"] * 1000
q = q.reset_index()
q.to_csv(os.path.join(out_dir, "text_quarterly_dictionary.csv"), index=False)

print(docs[["file", "release_q", "paragraphs", "words", "sentences"]].to_string())
print("\nwords per release quarter (pilot: 2024Q1 = 4,408, 2024Q2 = 4,080):")
print(docs.groupby("release_q")["words"].sum().loc[["2024Q1", "2024Q2"]])
print("\nquarterly scores:")
print(q[["release_q", "docs", "words", "unc", "unc_per1k", "unc_adj_per1k", "weak_per1k",
         "weak_adj_per1k", "credit", "credit_per1k"]].round(2).to_string())
print("\nall uncertainty terms:", sents["unc_terms"].str.split(";").explode().value_counts().to_dict())
print("all weakening terms:", sents["weak_terms"].str.split(";").explode().value_counts().head(20).to_dict())
