# Bank Financial Health, FOMC Minutes, and Next-Quarter Credit Quality

ALY 6630 final project (Northeastern University, College of Professional Studies, Fall 2026).
Team: Shiyue Qiu, Minh Tung Nguyen, Mehak Agrawal, and Rui Zhang.

**Question.** Do Federal Open Market Committee (FOMC) minutes add information to bank financial data
when forecasting a bank's noncurrent loan ratio one quarter ahead?

**Data.**
- FDIC BankFind financials, 2021 Q1 – 2026 Q3 (107,268 bank-quarter records), from `https://api.fdic.gov/banks/financials`
- The outlook section of the 44 FOMC minutes released from January 2021 to June 2026, from `federalreserve.gov`

**Methods.** Keyword dictionaries with negation and price-context rules, sentence-level FinBERT sentiment,
a TF-IDF score fitted on training quarters only, and a persistence baseline compared with random forests
with and without the text measures.

**Main result (draft, December 5, 2026).** Persistence (next ratio = current ratio) had the lowest mean absolute
error in all seven held-out quarters. The 22 quarterly text observations move with sector credit quality as one
slow cycle, and the relationship disappears when quarter-to-quarter changes are used. A bank's own credit history
is the useful signal; FOMC text is better used as context. The final version is due December 17, 2026.

## Folder layout

| Folder | Contents |
|---|---|
| `code/` | Analysis scripts, run in order (see below); shared functions in `bank_text_tools.py` |
| `data/fdic_raw/` | Downloaded FDIC panel |
| `data/minutes_raw/` | Downloaded FOMC minutes (HTML) |
| `data/processed/` | Cleaned data, text measures, model results |
| `data/labels/` | Dictionary review labels and the key for the team review packets |
| `figures/` | Report figures (SVG, PDF, PNG) |
| `report/` | Draft report (PDF, Word, LaTeX) and the source used to build it |
| `review_packets/` | Sentence review sheets for two team members |

## How to run

Python 3.12 with pandas, numpy, scipy, scikit-learn, matplotlib, requests, beautifulsoup4, torch,
transformers, and openpyxl. Each script takes the project folder as its argument:

```bash
python code/step1_download.py .        # download FDIC data and FOMC minutes
python code/step2_text.py .            # clean the minutes, keyword dictionaries
python code/step3_finbert_tfidf.py .   # FinBERT and TF-IDF
python code/step3b_review_precision.py .
python code/step3c_review_packets.py .
python code/step4_fdic_eda.py .        # clean the FDIC panel, exploratory analysis
python code/step5_quarterly_models.py .
python code/step5b_lag_robustness.py .
python code/step6_figures.py .
```

`step3_finbert_tfidf.py` uses the `ProsusAI/finbert` model from Hugging Face.

## Use of AI tools

This is the one statement on AI use for the code and data in this repository; the files themselves do not
repeat it. The report has its own section, "Contributions and Use of AI Tools".

- **Team (all four authors).** The research questions, the choice of data sources, the target variable, the
  persistence benchmark, and the comparison of financial-only and financial-plus-text models come from our
  project proposal and our November 20 exploratory report.
- **Claude (Anthropic), an AI assistant, used by Rui Zhang.** Claude downloaded the data, wrote and ran all of
  the Python code in `code/`, produced the figures and tables, drafted the report text, built the review
  packets, and wrote this README.
- **Sentence labels.** The 60 labels in `data/labels/dictionary_review_labels.csv` (also in
  `data/processed/dictionary_review_labeled.csv` and in the `first_check_label` column of
  `data/labels/human_review_key.csv`) were assigned by Claude and have not been checked by a team member.
  Claude also helped write the word lists, so these labels are not an independent check.
- **Human review.** The sentences in `review_packets/` are labeled by two team members, independently and
  without AI tools.
- FinBERT (`ProsusAI/finbert`) is a pretrained language model that we use as one of the text measures. It is
  part of the analysis, not an assistant.
