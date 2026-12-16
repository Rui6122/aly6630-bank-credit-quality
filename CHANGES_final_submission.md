# Changes for the final submission (branch `shiyue/course-alignment`)

Prepared by Shiyue Qiu with Claude (AI assistant), December 16, 2026. All numbers below come from code that was run;
nothing was typed in by hand. Nothing has been merged into `main` yet, so please review before we merge.

## Why

We went through the instructor's three rounds of feedback (proposal, November 20 report, December 5 draft), plus the
extra request for foundational EDA, and the course topics the instructor said earn extra credit: an interactive HTML
dashboard instead of slides, unit tests, `requirements.txt`, a pipeline/DAG diagram, a baseline, and honest limitations.
Report Appendix B now has three tables that map **every** feedback point to the section that answers it.

## What is new

| Area | What | Where |
|---|---|---|
| Foundational EDA | Distributions of all numerical and categorical variables, Pearson vs Spearman, Cramér's V / Kruskal–Wallis associations, missing-value patterns, z-score vs IQR, four multivariate outlier methods (Isolation Forest, LOF, KNN distance, DBSCAN) compared, peer-group and k-means imputation, cleaned panel saved as Parquet | `code/step11_foundational_eda.py`, report Appendix E, dashboard tab B |
| Thresholds and drift | Class imbalance (balanced weights), decision thresholds chosen on 2025 (default 0.5 flags **0** banks; F1 cut-off 0.082 → precision 15.6%, recall 53.8%), confusion matrices, calibration, PSI drift | `code/step12_threshold_drift.py`, dashboard tabs E and G |
| Backtest and stress periods | Rolling backtest over 18 quarters (2022 Q2–2026 Q3), each refitted only on data known at the time | `code/step14_backtest_subgroups.py`, report Figure 8 and Table D4, dashboard tab I |
| Text value by group | Financial-only vs financial + text, by bank size, loan specialization, and period, with intervals from resampling banks | step 14, report Figure 9 |
| Threshold justification | 0.5 pp compared with 0.25 pp, 1 pp, and 2 SD of the bank's size group | step 14, report Table D3 |
| Occurrence × size | P(rise) × expected size of the rise, compared with P(rise) alone and with sorting by the current ratio | step 14, report "Ranking Banks for Review" |
| Human review scoring | Computes Cohen's kappa, FinBERT accuracy, and dictionary precision (Wilson CI) once both packets are filled in | `code/step3d_score_human_review.py` |
| Pipeline | Bronze/Silver/Gold diagram and script-order DAG (checked for cycles); `run_pipeline.py` reruns everything in order | `code/step13_pipeline_diagram.py`, `code/run_pipeline.py` |
| Tests | 28 pytest tests: data contracts (row counts, ratio recompute, no future leakage, time-ordered splits), helper functions, pipeline order | `tests/` (`python -m pytest tests`) |
| Dashboard | Offline interactive HTML: 6 plain-language main tabs + 9 appendix tabs, watchlist per quarter with supporting indicators, Fed-minutes sentences per quarter | `dashboard/index.html` (open in a browser; arrow keys switch tabs) |
| Packages | `requirements.txt` with minimum versions | repo root |

## Key new results

- **Backtest:** boosting trained on absolute error beat persistence in **15 of 18** quarters, by **2.0%** on average (1.2% in the 2026 test).
  In the 2023 banking stress it still beat persistence (+2.6%), but the classifier was no better than sorting by the current ratio (16% of the top 100 each).
- **Deteriorating banks:** among the 5,019 bank-quarters that rose ≥ 0.5 pp, the model missed by 1.44 points and persistence by 1.37: no model foresees the big jumps.
- **Text by group:** in none of 11 comparisons (size, loan type, period) did text help with an interval excluding zero; in 6 it made the error slightly worse.
- **Threshold:** 0.5 pp is the 95th percentile of training changes and more than doubles the median bank's ratio (0.32%); about 350 banks per quarter.
- **Imputation:** KNN recovers hidden volatility best (MAE 0.086 vs 0.182 for the median); peer-group ≈ median; k-means fails on loan growth. Forecast test MAE barely changes (0.2952–0.2965).
- **Outliers:** 130 of 4,224 banks flagged by at least one of four methods, 35 by all four; flagged banks moved about 3× as much next quarter.

## Report changes (`report/source/final_body.md`, rebuilt PDF and Word)

- Introduction: a **contribution** paragraph (what distinguishes us from prior work).
- Data: prediction point now states that results are **retrospective** (no reporting vintages).
- Data Preparation: nine imputation methods (Table 3 gains peer-group and k-means rows), z-score vs IQR, KNN distance and DBSCAN.
- Ranking: threshold justification, decision cut-offs and class imbalance, occurrence × size.
- New section "Backtest Across 18 Quarters and the 2023 Banking Stress" (Figure 8).
- "Text at the Bank Level": subgroup comparison (Figure 9).
- Recommendations: refresh pipeline and dashboard; Limitations: bank-specific text (annual reports, enforcement actions) as the main extension.
- Contributions: states that Shiyue used Claude for the final-submission additions.
- Appendix B: three feedback tables; Appendix D: Tables D3–D4; new Appendix E: eight foundational EDA figures (including the feature-relevance and lag-by-size figures from the draft).
- Length: 51 pages (32 before the references, 19 of appendices). The instructor asked for a shorter report; the new
  material went mostly into the appendices. If we need to cut, Appendix E is also in the dashboard.

## Still to do (needs the team)

1. **Human review (feedback points 6 and 7, asked for twice).** Two of us must label the 240 sentences in
   `review_packets/review_packet_reviewer_A.xlsx` and `..._B.xlsx` **independently and without AI**. Then run
   `python code/step3d_score_human_review.py .` and replace the "not completed" sentences in the report section
   "How Far Can the Text Measures Be Trusted?", Limitations, and Appendix B rows 6–7 with the real kappa / accuracy / precision.
   We must not fill these in ourselves or with AI.
2. **LaTeX PDF is out of date.** The LaTeX source (`report/..._LaTeX_source/main.tex`) is regenerated, but this machine has no LaTeX.
   Whoever has LaTeX (Rui?) should run `latexmk -pdf main.tex` there and replace `report/ALY6630_Final_Report_Bank_Credit_Quality_LaTeX.pdf`.
3. **Slides are updated.** `presentation/ALY6630_Group4_Final_Presentation.pptx` now has 29 slides (24 main + 5 backup)
   with the new numbers, the foundational EDA, the backtest, the watchlist-length slide, and the dashboard. Speaker scripts are in
   `presentation/speech_script_EN.md` (about 25 minutes, with a "less time" plan) and `speech_script_ZH.md`; likely questions with
   short answers are in `presentation/QA_prep.md`. The instructor gives extra credit for showing an HTML dashboard, so we can switch
   to `dashboard/index.html` on slide 22.
4. **Small number difference to know about:** the watchlist classifier gives 26.7% precision in the top 100 in Table 9 (original run)
   and 25.3% when refitted on this machine (a different scikit-learn version; same data and settings). The report and dashboard say
   "about one in four" in the main story and explain the difference in the notes.

## Suggested presentation flow (follows the instructor's storyline)

1. The question: which banks should analysts watch next quarter? (tab 1)
2. What the data show: skewed target, size matters, data-quality fixes (tab 2; EDA in appendix B)
3. Can we predict it? Persistence is hard to beat, and why (tab 3): most banks do not move; squared-error models nudge every bank; big jumps are not visible in advance. The backtest shows the result holds over 18 quarters.
4. Who to watch: a classifier for the event, precision at 100 ≈ 1 in 4 vs 1 in 12 random; the cut-off depends on review capacity (tab 4)
5. Fed minutes: good description of the cycle, no predictive value beyond trend and macro; only 22 observations (tab 5)
6. Recommendations and limitations (tab 6, appendix H)

## How to check

```bash
pip install -r requirements.txt
python -m pytest tests                       # 28 passed
python code/step14_backtest_subgroups.py .   # about 3 minutes
python dashboard/build_dashboard.py .
python report/source/build_final_report.py "$PWD" /tmp/report_build
```
