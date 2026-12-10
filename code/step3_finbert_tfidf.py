"""Step 3: two text methods beyond the keyword dictionaries, plus the sheet
for manually checking dictionary matches.
  (a) FinBERT sentence sentiment (pretrained transformer, Hugging Face)
  (b) TF-IDF fitted on training-period quarters only, reduced to one score
Run:  python step3_finbert_tfidf.py <project folder>
"""
import os
import sys

os.environ["HF_HUB_OFFLINE"] = "1"   # use the FinBERT copy already on this computer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

project = sys.argv[1]
out_dir = os.path.join(project, "data", "processed")
sents = pd.read_csv(os.path.join(out_dir, "minutes_sentences.csv"))
texts = pd.read_csv(os.path.join(out_dir, "minutes_section_text.csv"))
TRAIN_LAST_TEXT_Q = "2024Q3"   # text quarters whose next-quarter outcome falls in the training period

# ------------------------------------------------------------ (a) FinBERT
name = "ProsusAI/finbert"
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForSequenceClassification.from_pretrained(name)
model.eval()
labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
probs = []
with torch.no_grad():
    for start in range(0, len(sents), 32):
        batch = sents["sentence"].iloc[start:start + 32].tolist()
        enc = tokenizer(batch, padding=True, truncation=True, max_length=256, return_tensors="pt")
        probs.append(torch.softmax(model(**enc).logits, dim=1).numpy())
probs = np.vstack(probs)
for i, lab in enumerate(labels):
    sents["fb_" + lab] = probs[:, i]
sents["fb_label"] = [labels[i] for i in probs.argmax(axis=1)]
sents.to_csv(os.path.join(out_dir, "minutes_sentences_finbert.csv"), index=False)

fb_q = sents.groupby("release_q").agg(
    fb_neg_share=("fb_label", lambda s: (s == "negative").mean()),
    fb_pos_share=("fb_label", lambda s: (s == "positive").mean()))
fb_q["fb_net_negative"] = fb_q["fb_neg_share"] - fb_q["fb_pos_share"]

# ------------------------------------------------------------ (b) TF-IDF
quarter_docs = texts.groupby("release_q")["text"].apply(" ".join)
train_q = quarter_docs[quarter_docs.index <= TRAIN_LAST_TEXT_Q]
vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2, max_df=0.9,
                      token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b")
X_train = vec.fit_transform(train_q)            # vocabulary and weights from training quarters
X_all = vec.transform(quarter_docs)
svd = TruncatedSVD(n_components=2, random_state=6630).fit(X_train)
tf_q = pd.DataFrame({"tfidf_svd1": svd.transform(X_all)[:, 0],
                     "tfidf_svd2": svd.transform(X_all)[:, 1]}, index=quarter_docs.index)
terms = np.array(vec.get_feature_names_out())
order = np.argsort(svd.components_[1])
print("vocabulary size:", len(terms), "| training quarters:", len(train_q))
print("SVD2 lowest-loading terms:", terms[order[:12]].tolist())
print("SVD2 highest-loading terms:", terms[order[-12:]].tolist())
# language change: cosine distance from the previous quarter
dense = X_all.toarray()
dense = dense / np.linalg.norm(dense, axis=1, keepdims=True)
change = [np.nan] + [1 - float(dense[i] @ dense[i - 1]) for i in range(1, len(dense))]
tf_q["tfidf_change"] = change
# the most distinctive words of each quarter
top_terms = {q: ", ".join(terms[np.argsort(X_all[i].toarray()[0])[::-1][:6]])
             for i, q in enumerate(quarter_docs.index)}
tf_q["top_terms"] = pd.Series(top_terms)

text_q = pd.read_csv(os.path.join(out_dir, "text_quarterly_dictionary.csv")).set_index("release_q")
text_q = text_q.join(fb_q).join(tf_q)
text_q.to_csv(os.path.join(out_dir, "text_quarterly_all.csv"))
print(text_q[["unc_per1k", "weak_adj_per1k", "credit_per1k", "fb_neg_share",
              "fb_net_negative", "tfidf_svd2", "tfidf_change"]].round(3).to_string())
print(text_q["top_terms"].to_string())
cols = ["unc_per1k", "weak_adj_per1k", "credit_per1k", "fb_neg_share", "tfidf_svd2"]
print("\nSpearman correlations between text measures (22 quarters):")
print(text_q[cols].corr(method="spearman").round(2).to_string())

# ------------------------------------------- sheet for the manual dictionary check
train_s = sents[sents["release_q"] <= TRAIN_LAST_TEXT_Q]
picks = []
for cat, mask in [("uncertainty", train_s["unc_n"] > 0), ("economic weakening", train_s["weak_n"] > 0),
                  ("credit constraint", train_s["credit_sent"] == 1)]:
    pool = train_s[mask]
    take = pool.sample(n=min(20, len(pool)), random_state=6630)
    take = take.assign(category=cat, pool_size=len(pool))
    picks.append(take)
sheet = pd.concat(picks)
sheet["matched_words"] = np.where(sheet["category"] == "uncertainty", sheet["unc_terms"],
                         np.where(sheet["category"] == "economic weakening", sheet["weak_terms"],
                                  "credit + tightness word"))
sheet = sheet[["category", "release_q", "file", "matched_words", "sentence"]].reset_index(drop=True)
sheet.insert(0, "id", range(1, len(sheet) + 1))
sheet["your_label"] = ""
sheet["note"] = ""
sheet.to_csv(os.path.join(out_dir, "dictionary_review_sample.csv"), index=False)
print("\nreview sheet rows:", len(sheet), sheet.groupby("category").size().to_dict())
print("pool sizes (training period):", {c: int(p['pool_size'].iloc[0]) for c, p in zip(
    ["uncertainty", "economic weakening", "credit constraint"], picks)})
