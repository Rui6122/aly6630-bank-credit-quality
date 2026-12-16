# Bank Financial Health, FOMC Minutes, and Next-Quarter Credit Quality

ALY 6630 final project (Northeastern University, College of Professional Studies, Fall 2026).
Team: Shiyue Qiu, Minh Tung Nguyen, Mehak Agrawal, and Rui Zhang.

**Question.** Can bank financial data and Federal Open Market Committee (FOMC) minutes help credit-risk
analysts forecast a bank's noncurrent loan ratio one quarter ahead and identify the banks to watch?

**Data.**
- FDIC BankFind financials, 2021 Q1 – 2026 Q3 (107,268 bank-quarter records), from `https://api.fdic.gov/banks/financials`
- The outlook section of the 44 FOMC minutes released from January 2021 to June 2026, from `federalreserve.gov`
- Five FRED series (UNRATE, GDPC1, FEDFUNDS, T10Y2Y, BAA10Y), from `fred.stlouisfed.org`

**Methods.** Keyword dictionaries with negation and price-context rules, sentence-level FinBERT sentiment,
and a TF-IDF score fitted on training quarters only; median, KNN, iterative, peer-group, and k-means cluster
imputation; z-score and IQR rules, Isolation Forest, LOF, KNN distance, and DBSCAN for outliers; a persistence baseline compared with ridge, lasso, random forest,
and gradient boosting (squared and absolute error), a log target, and a two-part model; precision and recall
at K, decision thresholds, and class imbalance for ranking banks; a rolling backtest over 18 quarters including the
2023 banking stress; quarter-level tests of the text against sector trends and macroeconomic indicators, and the
value of text by bank size, loan specialization, and period; drift (PSI) and calibration checks.

**Main result (final report, December 2026).** Persistence (next ratio = current ratio) beat every model trained
on squared error in mean absolute error in all seven held-out quarters; only gradient boosting trained on absolute
error beat it, by 1.2% (and in 15 of 18 quarters of a rolling backtest, by 2.0% on average). A classifier for a rise of 0.5 percentage point or more ranked banks for review best
(27% precision in the top 100, against 8.2% of all banks), but sorting by the current ratio did nearly as well.
FOMC text added no reliable information beyond sector trends and macroeconomic indicators.

## Folder layout

| Folder | Contents |
|---|---|
| `code/` | Analysis scripts, run in order (see below); shared functions in `bank_text_tools.py` |
| `data/fdic_raw/` | Downloaded FDIC panel |
| `data/minutes_raw/` | Downloaded FOMC minutes (HTML) |
| `data/processed/` | Cleaned data, text measures, model results |
| `data/labels/` | Dictionary review labels and the key for the team review packets |
| `data/macro_raw/` | Downloaded FRED series |
| `dashboard/` | `index.html`: interactive dashboard (opens offline in any browser) and `build_dashboard.py`, which builds it |
| `figures/` | Report figures (SVG, PDF, PNG) |
| `notebooks/` | `final_project_walkthrough.ipynb`: imports the helper functions and walks through the steps |
| `presentation/` | Final slides (PowerPoint, with speaker notes), the script that builds them, speaker scripts in English and Chinese, and Q&A preparation |
| `report/` | Draft and final reports (PDF, Word, LaTeX) and the sources used to build them |
| `review_packets/` | Sentence review sheets for two team members |
| `tests/` | Automated tests (pytest): data contracts, helper functions, pipeline order |

## How to run

Python 3.12 or later; install the packages with `pip install -r requirements.txt`.
Each script takes the project folder as its argument. To rerun everything in dependency order (and rebuild the
dashboard) use `python code/run_pipeline.py .`; add `--download` to fetch the data again, or `--from step8` to
start at one step. Step 3c is never run by it, because it would overwrite the filled-in review packets.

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
python code/step1b_download_macro.py . # FRED series (final report)
python code/step7_prep_checks.py .     # before/after statistics, imputation test, outliers
python code/step8_models.py .          # model comparison, error analysis, ranking (about 40 minutes)
python code/step9_text_vs_macro.py .   # quarter-level text vs sector trend and macro indicators
python code/step10_final_figures.py .  # bootstrap intervals and new figures
python code/step11_foundational_eda.py .     # distributions, associations, missing patterns, 4 outlier methods, cluster imputation, Parquet
python code/step12_threshold_drift.py .      # class imbalance, decision thresholds, confusion matrices, calibration, drift
python code/step14_backtest_subgroups.py .   # rolling backtest, text value by group, threshold choice (about 3 minutes)
python code/step13_pipeline_diagram.py .     # data layers and script-order diagrams
python code/step3d_score_human_review.py .   # after both review packets are filled in: kappa, FinBERT accuracy, precision
python dashboard/build_dashboard.py .
python -m pytest tests
python report/source/build_final_report.py . <build folder>
python presentation/source/build_deck.py . presentation/ALY6630_Group4_Final_Presentation.pptx   # needs python-pptx
```

`step3_finbert_tfidf.py` uses the `ProsusAI/finbert` model from Hugging Face.

## Use of AI tools

We used Claude (Anthropic), an AI assistant, to download the data, write and run the code, make the figures and tables, draft the report and the presentation slides, build the dashboard and tests, and label the 60 sentences in `data/labels/dictionary_review_labels.csv` (not checked by a team member); details are in the report's section "Contributions and Use of AI Tools".
