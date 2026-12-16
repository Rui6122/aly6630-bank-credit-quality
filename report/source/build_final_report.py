"""Build the APA-style final report: PDF via HTML + Chrome, a .docx copy, and a LaTeX
(apa7 class) version that is compiled with latexmk.
Tables are generated from the saved result files, so the numbers in the tables
always match the analysis outputs.
Run:  python build_report.py <project folder> <build folder>
"""
import ast
import json
import os
import re
import shutil
import subprocess
import sys

import pandas as pd

project, build = sys.argv[1], sys.argv[2]
src = os.path.join(project, "report", "source")
pdir = os.path.join(project, "data", "processed")
code = os.path.join(project, "code")
os.makedirs(build, exist_ok=True)
shutil.copytree(os.path.join(project, "figures"), os.path.join(build, "figures"), dirs_exist_ok=True)
body = open(os.path.join(src, "final_body.md"), encoding="utf-8").read()
r4 = json.load(open(os.path.join(pdir, "results_step4.json")))


def fmt(x, d=0):
    return f"{x:,.{d}f}".replace("-", "−")


def pipe(header, rows, widths=None, align=None):
    """Markdown pipe table. widths = relative dash counts, align = 'l'/'r' per column."""
    widths = widths or [10] * len(header)
    align = align or ["l"] + ["r"] * (len(header) - 1)
    sep = []
    for w, a in zip(widths, align):
        sep.append("-" * w + ":" if a == "r" else ":" + "-" * w)
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(sep) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    md = "\n".join(lines)
    TABLE_DATA[md] = (header, rows, widths, align)
    return md


T = {}
TABLE_DATA = {}   # markdown table -> (header, rows, widths, align), reused for the LaTeX tables
SIZE3 = {"$1B-$10B": "$1B–$10B"}
SIZE_NAMES = {"<$100M": "Under $100M", "$100M-$1B": "$100M–$1B", "$1B-$10B": "$1B–$10B",
              "$10B-$250B": "$10B–$250B", ">$250B": "Over $250B"}

# ---------------------------------------------------------------- Table 1: data sources
text_q = pd.read_csv(os.path.join(pdir, "text_quarterly_all.csv"))
man = pd.read_csv(os.path.join(pdir, "minutes_manifest.csv"))
sp = r4["pairs_by_split"]
T["t1"] = pipe(["Item", "Value"], [
    ["FDIC report dates downloaded (December 5, 2026)", "23 (2021 Q1–2026 Q3)"],
    ["Fields kept", "21"],
    ["Bank-quarter records / institutions, 2021 Q1–2026 Q2", f"{fmt(r4['records_main'])} / {fmt(r4['institutions_main'])}"],
    ["Records with positive loans (target defined), 2021 Q1–2026 Q2", fmt(r4["target_level"]["n"])],
    ["Bank-quarter records, 2026 Q3", fmt(r4["records_2026q3"])],
    ["FOMC minutes (released January 6, 2021 to May 20, 2026)", f"{len(man)}"],
    ["Words / sentences in the extracted outlook sections",
     f"{fmt(text_q['words'].sum())} / {fmt(text_q['sentences'].sum())}"],
    ["Quarterly text observations (training period)", f"{len(text_q)} ({(text_q['release_q'] <= '2024Q3').sum()})"],
    ["FRED series (downloaded December 11, 2026)", "UNRATE, GDPC1, FEDFUNDS, T10Y2Y, BAA10Y"],
    ["Forecasting pairs: training / validation / test",
     f"{fmt(sp['train'])} / {fmt(sp['validation'])} / {fmt(sp['test'] + sp['extra_2026Q3'])}"],
], widths=[50, 24], align=["l", "r"])

# ---------------------------------------------------------------- Table 2: before / after preparation
st = pd.read_csv(os.path.join(pdir, "prep_stage_stats.csv"))
VAR = {"ncl_ratio": "Noncurrent ratio", "ncl_change": "Quarterly change", "ncl_vol4": "Volatility",
       "ROA": "ROA", "asset_growth": "Asset growth"}
STAGE = {"1.": "1. Downloaded (2021 Q1–2026 Q3)", "2.": "2. Analysis window (to 2026 Q2)",
         "3.": "3. Zero-loan ratios set to missing", "4.": "4. Features built",
         "5.": "5. Modeling pairs", "6.": "6. After median imputation"}
show = {"1.": ["ncl_ratio", "ROA"], "2.": ["ncl_ratio"], "3.": ["ncl_ratio"],
        "4.": ["ncl_change", "ncl_vol4", "ROA", "asset_growth"], "5.": ["ncl_ratio", "ncl_change", "ncl_vol4", "ROA"],
        "6.": ["ncl_change", "ncl_vol4"]}
rows = []
for k, vars_ in show.items():
    g = st[st["stage"].str.startswith(k)].set_index("variable")
    for j, v in enumerate(vars_):
        r = g.loc[v]
        rows.append([STAGE[k] if j == 0 else "", fmt(r["records"]) if j == 0 else "", VAR[v], fmt(r["missing_pct"], 1),
                     fmt(r["mean"], 2), fmt(r["sd"], 2), fmt(r["median"], 2), fmt(r["p99"], 2), fmt(r["skew"], 1),
                     fmt(r["zero_pct"], 1)])
T["tPrep"] = pipe(["Stage", "Records", "Variable", "Missing (%)", "Mean", "SD", "Median", "99th pct.", "Skew", "Zero (%)"],
                  rows, widths=[20, 8, 13, 7, 6, 6, 6, 7, 7, 6], align=["l", "r", "l"] + ["r"] * 7)

# ---------------------------------------------------------------- Table 3: imputation
acc = pd.read_csv(os.path.join(pdir, "imputation_accuracy_with_clustering.csv"))   # step 7 results + step 11 cluster methods
acc = acc[acc["feature"] == "ncl_vol4"].set_index("imputer")
ie = pd.read_csv(os.path.join(pdir, "imputation_forecast_effect_with_clustering.csv"))
ie = ie[ie["stage"] == "test"].set_index("variant")
IMP = [("Median (draft)", "Median (draft)", "Median"),
       ("Median + missing indicators", "Median + missing-value indicators", None),
       ("KNN (k = 10)", "KNN, 10 neighbors", "KNN (k = 10)"),
       ("Iterative (Bayesian ridge)", "Iterative (Bayesian ridge)", "Iterative (Bayesian ridge)"),
       ("Peer-group median (size x specialization)", "Peer-group median (size × specialization)", "Peer-group median (size x specialization)"),
       ("K-means cluster median (k = 8)", "K-means cluster median (8 clusters)", "K-means cluster median (k = 8)"),
       ("Volatility from 2-4 quarters + history length", "Volatility from 2–4 quarters + history length", None),
       ("Train only on banks with 4 quarters of history", "Train only on banks with full history", None),
       ("No imputation (boosting splits on missing)", "No imputation: boosting splits on missing", None)]
best_mae = ie["MAE"].min()
rows = []
for key, lab, a in IMP:
    r = ie.loc[key]
    rows.append([lab, fmt(acc.loc[a, "MAE"], 3) if a else "–", fmt(acc.loc[a, "sd_imputed_over_sd_true"], 2) if a else "–",
                 f"**{r['MAE']:.4f}**" if r["MAE"] == best_mae else f"{r['MAE']:.4f}", f"{r['RMSE']:.4f}",
                 f"{r['AP_big_worse']:.3f}"])
T["tImp"] = pipe(["Method", "Volatility MAE on hidden values (pp)", "SD ratio", "Test MAE", "Test RMSE", "Test AP"],
                 rows, widths=[34, 12, 8, 9, 9, 8])

# ---------------------------------------------------------------- Table 4: IQR outliers
iq = pd.read_csv(os.path.join(pdir, "outliers_iqr.csv"))
FEAT = {"ncl_ratio": "Noncurrent ratio", "ncl_change": "Quarterly change", "ncl_vol4": "Volatility (4 quarters)",
        "ROA": "ROA", "asset_growth": "Asset growth", "deposit_growth": "Deposit growth", "loan_growth": "Loan growth",
        "equity_to_assets": "Equity / assets", "loans_to_assets": "Loans / assets",
        "deposits_to_assets": "Deposits / assets", "log_assets": "Log assets"}
rows = [[FEAT[r["feature"]], fmt(r["records"]), f"{fmt(r['lower_fence'], 2)} to {fmt(r['upper_fence'], 2)}",
         fmt(r["outlier_pct"], 1), fmt(r["below"]), fmt(r["above"]), fmt(r["banks"])] for _, r in iq.iterrows()]
T["tIQR"] = pipe(["Feature", "Records", "Fences", "Outside (%)", "Below", "Above", "Institutions"],
                 rows, widths=[18, 9, 16, 8, 7, 7, 9])

# ---------------------------------------------------------------- Table 5: multivariate outliers by reason
mo = pd.read_csv(os.path.join(pdir, "outliers_multivariate_2026Q2.csv"))
mo = mo[mo["iforest"] | mo["lof"]]
REASON = ["Specialized business model", "Credit problems or a volatile ratio",
          "Balance sheet jumped in one quarter (merger, acquisition, or fast growth)",
          "Large loss or unusually high profit", "Unusual funding: very high capital or few deposits",
          "Combination of moderately unusual values"]
RLAB = {REASON[2]: "Balance sheet jumped in one quarter (merger or fast growth)"}
rows = []
for rsn in REASON:
    g = mo[mo["reason"] == rsn]
    rows.append([RLAB.get(rsn, rsn), len(g), int(g["iforest"].sum()), int(g["lof"].sum()),
                 int((g["iforest"] & g["lof"]).sum())])
rows.append(["Total", len(mo), int(mo["iforest"].sum()), int(mo["lof"].sum()), int((mo["iforest"] & mo["lof"]).sum())])
T["tOut"] = pipe(["Reason", "Banks", "Isolation Forest", "LOF", "Both"], rows, widths=[40, 8, 10, 8, 8])

# ---------------------------------------------------------------- Table 6: target by size (as in the draft)
lv, ch = r4["target_by_size"], r4["change_by_size"]
rows = []
for k, name in SIZE_NAMES.items():
    a, c = lv[k], ch[k]
    rows.append([name, fmt(a["banks_quarters"]), fmt(a["zero_share"], 1), fmt(a["median"], 2), fmt(a["mean"], 2),
                 fmt(a["p90"], 2), fmt(a["skew"], 1), fmt(c["sd"], 2), f"{fmt(c['p1'], 2)} to {fmt(c['p99'], 2)}"])
tl, tc = r4["target_level"], r4["target_change"]
rows.append(["All banks", fmt(tl["n"]), fmt(tl["zero_share_pct"], 1), fmt(tl["median"], 2), fmt(tl["mean"], 2),
             fmt(tl["p90"], 2), fmt(tl["skewness"], 1), fmt(tc["sd"], 2), f"{fmt(tc['p1'], 2)} to {fmt(tc['p99'], 2)}"])
T["t3"] = pipe(["Size group", "Bank-quarters", "Zero ratio (%)", "Median (%)", "Mean (%)", "90th pct. (%)",
                "Skewness", "SD of change (pp)", "1st to 99th pct. of change (pp)"],
               rows, widths=[12, 10, 8, 8, 8, 8, 8, 9, 14])

# ---------------------------------------------------------------- Table 7: quarter-level text vs trend and macro
oq = pd.read_csv(os.path.join(pdir, "text_vs_macro_quarter_oos.csv"))
pv = oq.pivot_table(index=["group", "horizon_q"], columns="model", values="MAE_pp")
TNAME = {"unc_per1k": "uncertainty", "weak_adj_per1k": "weakening", "credit_per1k": "credit constraint",
         "fb_neg_share": "FinBERT", "tfidf_svd2": "TF-IDF"}
tcols = [c for c in pv.columns if c.startswith("Sector trend + macro + ")]
rows = []
for g in ["All banks", "Under $1B", "$1B-$10B", "Over $10B"]:
    for k in [1, 4]:
        r = pv.loc[(g, k)]
        bt = min(tcols, key=lambda c: r[c])
        vals = [r["Average change so far"], r["Sector trend"], r["Sector trend + macro"], r[bt]]
        lo = min(vals)
        cells = [f"**{v:.3f}**" if v == lo else f"{v:.3f}" for v in vals]
        rows.append([SIZE3.get(g, g), f"{k}", *cells[:3], f"{cells[3]} ({TNAME[bt.split(' + ')[-1]]})",
                     f"{int(sum(r[c] < r['Sector trend + macro'] for c in tcols))} of 5"])
T["tTextQ"] = pipe(["Group", "Quarters ahead", "Average change so far", "Sector trend", "Trend + macro",
                    "Trend + macro + best text", "Text measures that lower MAE"],
                   rows, widths=[11, 8, 10, 9, 9, 18, 10])

# ---------------------------------------------------------------- Table 8: model comparison
ov = pd.read_csv(os.path.join(pdir, "model_comparison_overall.csv"))
r8 = json.load(open(os.path.join(pdir, "results_step8.json")))
MOD = ["Persistence", "Ridge", "Lasso", "Random forest", "Boosting (squared error)", "Boosting (absolute error)",
       "Log target (boosting)", "Two-part (zero? then size)"]
MLAB = {"Two-part (zero? then size)": "Two-part (zero or not, then size)"}
piv = {(r["stage"], r["model"]): r for _, r in ov.iterrows()}
cols = [("validation", "MAE"), ("validation", "RMSE"), ("test", "MAE"), ("test", "RMSE"), ("test", "MedAE")]
best = {c: min(piv[(c[0], m)][c[1]] for m in MOD) for c in cols}
rows = []
for m in MOD:
    row = [MLAB.get(m, m)]
    for c in cols:
        v = piv[(c[0], m)][c[1]]
        row.append(f"**{v:.4f}**" if v == best[c] else f"{v:.4f}")
    row += ["–", "–"] if m == "Persistence" else [str(r8["quarters_where_beats_persistence_MAE"][m]),
                                                   str(r8["quarters_where_beats_persistence_RMSE"][m])]
    rows.append(row)
T["tModels"] = pipe(["Model", "Validation MAE", "Validation RMSE", "Test MAE", "Test RMSE", "Test median abs. error",
                     "Quarters better: MAE", "Quarters better: RMSE"], rows, widths=[24, 9, 9, 9, 9, 9, 8, 8])

# ---------------------------------------------------------------- Table 9: ranking
rs = pd.read_csv(os.path.join(pdir, "ranking_summary.csv"))
rv, rt = rs[rs["stage"] == "validation"].set_index("score"), rs[rs["stage"] == "test"].set_index("score")
RANK = [("Boosting classifier: P(rise of 0.5 pp or more)", "Boosting classifier"),
        ("Logistic regression: P(rise of 0.5 pp or more)", "Logistic regression"),
        ("Current ratio (highest first)", "Current ratio, highest first"),
        ("Last change (largest rise first)", "Last change, largest rise first"),
        ("Random forest: predicted change", "Random forest: predicted change"),
        ("Boosting (squared error): predicted change", "Boosting (squared error): predicted change"),
        ("Ridge: predicted change", "Ridge: predicted change"),
        ("Random order", "Random order")]
rows = []
for k, lab in RANK:
    v = [f"{rv.loc[k, 'AP']:.3f}", f"{rv.loc[k, 'ROC_AUC']:.3f}",
         f"{rt.loc[k, 'AP']:.3f}", f"{rt.loc[k, 'ROC_AUC']:.3f}", f"{rt.loc[k, 'precision@100']:.3f}",
         f"{rt.loc[k, 'recall@100']:.3f}"]
    rows.append([lab] + v)
T["tRank"] = pipe(["Ranking score", "Validation AP", "Validation AUC", "Test AP", "Test AUC", "Test precision at 100",
                   "Test recall at 100"], rows, widths=[30, 9, 9, 8, 8, 9, 9])

# ---------------------------------------------------------------- Appendix B: response to feedback on the draft
fb = [
    ["1", "Statistics before and after preparation; try KNN and iterative imputation", "Data Preparation; Tables 2–3; Figure 1",
     "Six-stage statistics; KNN, iterative, peer-group, and k-means cluster imputation compared with the median on hidden values and in forecasts."],
    ["2", "Missing volatility is not typical volatility", "Missing Volatility and Imputation; Table 3",
     "Traced the cause (start of the data window, new banks); indicators, volatility from 2–4 quarters with history length, complete-history training, boosting's own handling."],
    ["3", "Skewed target with 13.7% zeros: transformations or separate occurrence and size", "Why Persistence Wins; Ranking Banks for Review",
     "Log target and two-part model tested; occurrence of deterioration modeled with a classifier and its size with a second model."],
    ["4", "Why persistence wins: residuals, error distributions, stable versus deteriorating banks; model the change", "Why Persistence Wins; Figure 6",
     "Errors by type of change and by current ratio, error quantiles, size of predicted changes; all models predict the change."],
    ["5", "Regularized linear model, boosting, wider search", "Forecasting and Ranking Banks; Table 8; Figure 5; Table D2",
     "Ridge, lasso, boosting with two losses, 15 random forest settings; bootstrap intervals; rolling backtest over 18 quarters."],
    ["6", "FinBERT checked by at least two team members", "How Far Can the Text Measures Be Trusted?",
     "Review packets prepared (60 FinBERT sentences, labels hidden) and a scoring script written; the team review was not completed at the time of writing."],
    ["7", "Wider dictionary validation with reviewer agreement", "How Far Can the Text Measures Be Trusted?; Appendix C",
     "120 matches and 60 non-matches for false negatives in the same packets; kappa computed by the scoring script; not completed at the time of writing."],
    ["8", "Text beyond macroeconomic indicators and sector trends; caution with 22 observations", "Does Text Add Information at the Quarter Level?; Table 7; Text at the Bank Level",
     "FRED indicators added; partial correlations with a rotation test and out-of-sample quarter-level forecasts; bank-level models with sector and macro features."],
    ["9", "Precision and recall at K or ranking measures", "Ranking Banks for Review; Table 9; Figure 7; Table D3",
     "Precision and recall at 50, 100, and 200 banks, average precision, AUC, and decision thresholds."],
    ["10", "Outliers in all features with IQR, Isolation Forest, or LOF, and their causes", "Outliers and Their Causes; Tables 4–5; Appendix E",
     "IQR fences for 11 features; Isolation Forest, LOF, KNN distance, and DBSCAN on 2026 Q2; a reason for every flagged bank."],
    ["11", "Shorter report with better flow; explain the baseline result", "Whole report; What We Learned From the Baseline",
     "Methodological detail moved to appendices; sections follow the research questions."],
]
T["tB"] = pipe(["#", "Feedback point", "Where addressed", "What we did"], fb, widths=[3, 24, 22, 40], align=["l", "l", "l", "l"])
fb2 = [
    ["1", "Show completed exploratory analysis and results instead of plans", "Data Preparation; Exploratory Findings; Appendix E",
     "All analyses are completed and reported with their results."],
    ["2", "Use the full FOMC minutes", "Data",
     "All 44 minutes from January 2021 to June 2026, outlook section of each."],
    ["3", "Analyze the target distribution", "The Target Is Skewed and Depends on Bank Size; Figure 2; Table 6",
     "Zeros, skewness, tails, and quarterly changes, overall and by size."],
    ["4", "Investigate zero loan denominators, negative equity, and missing profitability", "Cleaning Steps; Appendix D, Table D1",
     "2,004 zero-loan records set to missing; 211 negative-equity records and missing ROE traced to the institutions behind them."],
    ["5", "Feature engineering beyond the current ratio", "Cleaning Steps, step 4; Appendix E",
     "Change, volatility, consecutive increases, growth rates, balance-sheet shares, and size; relevance measured on training data."],
    ["6", "Temporal availability and prediction point", "Data, Prediction point; Figure E6",
     "Prediction 60 days after quarter end; timeline of filing and release dates; results limited to retrospective prediction."],
    ["7", "Only 22 quarterly text observations", "Does Text Add Information at the Quarter Level?",
     "Text tested at the quarter level with rotation tests and the smallest attainable p value reported."],
    ["8", "Go beyond dictionaries: TF-IDF, embeddings, or transformers", "FOMC Language Follows the Policy Cycle",
     "Dictionaries compared with FinBERT (a transformer) and TF-IDF with dimension reduction."],
    ["9", "Validate the dictionaries with a manual review", "How Far Can the Text Measures Be Trusted?",
     "First check of 60 sentences; two-person review of 240 sentences prepared, not completed."],
    ["10", "Lagged text against sector credit quality by bank size", "Does Text Add Information at the Quarter Level?; Appendix E",
     "Correlations at lags of one to four quarters for all banks and three size groups."],
    ["11", "Feature relevance using training data only", "Appendix E, Figure E7",
     "Spearman correlation, correlation beyond the current ratio, and mutual information on training pairs."],
    ["12", "Distinguish original, external, and AI-assisted work", "Contributions and Use of AI Tools",
     "Three-part statement naming who used AI for which steps."],
    ["13", "Extensive foundational EDA: distributions, missing-value patterns, systematic outlier detection", "Appendix E",
     "Numeric and categorical distributions, correlation and association, missing-value patterns, four outlier methods compared."],
]
T["tB2"] = pipe(["#", "Feedback point", "Where addressed", "What we did"], fb2, widths=[3, 24, 22, 40], align=["l", "l", "l", "l"])
fb3 = [
    ["1", "State what distinguishes the project from existing research", "Introduction, Contribution",
     "Three specific contributions: persistence as the benchmark, evaluation for the watchlist decision, text tested where it varies."],
    ["2", "Statistical power of 22 text observations", "Does Text Add Information at the Quarter Level?",
     "Text tested on 22 quarters, not 100,000 records; smallest attainable p value reported; bank-level intervals called optimistic."],
    ["3", "Bank-specific text sources", "Limitations",
     "Not added; we explain which sources would add bank-level variation and why they were out of scope."],
    ["4", "Compare dictionaries with a domain-specific NLP method and evaluate passages manually", "FOMC Language Follows the Policy Cycle; How Far Can the Text Measures Be Trusted?",
     "FinBERT compared with the dictionaries; manual review prepared."],
    ["5", "Practical prediction date and reporting vintages", "Data, Prediction point",
     "60-day prediction point; claims limited to retrospective prediction because vintages are not available."],
    ["6", "Performance in stress periods and for deteriorating banks", "Backtest Across 18 Quarters; Figure 8; Figure 6",
     "Rolling backtest including the 2023 banking stress; errors for deteriorating banks reported separately."],
    ["7", "Classification objective with a justified threshold and class imbalance", "Ranking Banks for Review; Table D3",
     "Classifier for a rise of 0.5 pp; threshold compared with three alternatives; class weighting and decision thresholds tested."],
    ["8", "Text value by size, loan portfolio, and period", "Text at the Bank Level; Figure 9",
     "Financial-only against financial + text by size, loan specialization, and period, with intervals."],
    ["9", "Repeatable refresh pipeline and monitoring dashboard", "Recommendations; dashboard/index.html",
     "One command reruns the pipeline in dependency order; interactive dashboard with watchlist, indicators, and sentences from the minutes."],
]
T["tB3"] = pipe(["#", "Feedback point", "Where addressed", "What we did"], fb3, widths=[3, 24, 22, 40], align=["l", "l", "l", "l"])

# ---------------------------------------------------------------- Table D3: threshold definitions (step 14)
th = pd.read_csv(os.path.join(pdir, "threshold_definitions.csv"))
rows = [[r["definition"].replace(">=", "≥"), f"{r['test_rate'] * 100:.1f}", f"{r['banks_per_quarter']:,.0f}",
         f"{r['AP classifier']:.3f}", f"{r['AP current ratio']:.3f}", f"{r['P@100 classifier'] * 100:.1f}",
         f"{r['P@100 current ratio'] * 100:.1f}"] for _, r in th.iterrows()]
T["tThr"] = pipe(["Definition", "Test rate (%)", "Banks per quarter", "AP, classifier", "AP, current ratio",
                  "Precision at 100, classifier (%)", "Precision at 100, current ratio (%)"], rows,
                 widths=[26, 8, 9, 9, 9, 11, 11])

# ---------------------------------------------------------------- Table D4: backtest by period (step 14)
bq = pd.read_csv(os.path.join(pdir, "backtest_by_quarter.csv"))
per = bq.groupby("period").agg(q=("outcome_q", "size"), rise=("rise_rate", "mean"),
                                gain=("MAE gain vs persistence (%) Financial", "mean"),
                                wins=("MAE gain vs persistence (%) Financial", lambda x: int((x > 0).sum())),
                                pc=("P@100 Financial", "mean"), pr=("P@100 current ratio", "mean"))
per = per.reindex(["Banking stress (2023 Q1-Q2)", "Tariff uncertainty (2025 Q2-Q3)", "Other quarters"])
rows = [[k.replace("-", "–"), str(v.q), f"{v.rise * 100:.1f}", f"{v.gain:+.1f}", f"{v.wins} of {v.q}",
         f"{v.pc * 100:.0f}", f"{v.pr * 100:.0f}"] for k, v in per.iterrows()]
rows.append(["All 18 quarters", str(len(bq)), f"{bq['rise_rate'].mean() * 100:.1f}",
             f"{bq['MAE gain vs persistence (%) Financial'].mean():+.1f}",
             f"{int((bq['MAE gain vs persistence (%) Financial'] > 0).sum())} of {len(bq)}",
             f"{bq['P@100 Financial'].mean() * 100:.0f}", f"{bq['P@100 current ratio'].mean() * 100:.0f}"])
T["tBack"] = pipe(["Period (outcome quarters)", "Quarters", "Rise ≥ 0.5 pp (%)", "MAE gain over persistence (%)",
                   "Quarters with a gain", "Precision at 100, classifier (%)", "Precision at 100, current ratio (%)"], rows,
                  widths=[26, 8, 9, 11, 9, 11, 11])

# ---------------------------------------------------------------- Appendix C table (labels of the first check)
pr = pd.read_csv(os.path.join(pdir, "dictionary_precision.csv")).set_index("list")
pct = lambda x: f"{x:.0%}"
rows = []
for k, name in [("uncertainty", "Uncertainty"), ("economic weakening", "Economic weakening"),
                ("credit constraint", "Credit constraint")]:
    r = pr.loc[k]
    rows.append([name] + [int(r[c]) for c in ["sampled", "real", "false", "negated"]]
                + [pct(r["precision_before_rules"]), "–" if k == "credit constraint" else int(r["removed_by_rules"]),
                 pct(r["precision"]), f"{pct(r['ci_low'])}–{pct(r['ci_high'])}",
                 pct(r["precision_borderline_flipped"]) if r["borderline"] else "–"])
T["tC"] = pipe(["Dictionary", "Sampled", "Real", "False", "Negated", "Precision before rules", "Removed by rules",
                "Precision after rules", "95% interval", "Borderline label reversed"],
               rows, widths=[15, 7, 5, 5, 7, 9, 8, 9, 10, 9])

# ---------------------------------------------------------------- Appendix D tables
dq = r4["data_quality"]
def top_rate(f):
    k, v = max(dq[f]["rate_by_size_pct"].items(), key=lambda kv: kv[1])
    return f"{v:.1f}% ({SIZE_NAMES[k]})"
conc = {
    "zero_den": "63 class NC institutions; 82% of records in “other specialized under $1B”",
    "miss_equity": "9 class OI branches and 8 class NC institutions",
    "miss_roe": "374 records from the institutions without equity; 127 of the other 144 have negative equity",
    "neg_equity": f"Only 2022 Q2–2026 Q2, peak of 33 in 2022 Q3; top 10 institutions = {dq['neg_equity']['share_records_from_top10_banks']:.0%}",
    "neg_roa": f"Widespread; top 10 institutions = {dq['neg_roa']['share_records_from_top10_banks']:.0%}",
}
names = {"zero_den": "Zero loan denominator", "miss_equity": "Missing equity", "miss_roe": "Missing ROE",
         "neg_equity": "Negative equity", "neg_roa": "Negative ROA"}
rows = [[names[f], fmt(dq[f]["records"]), fmt(dq[f]["banks"]), fmt(dq[f]["banks_flagged_every_quarter"]),
         top_rate(f), conc[f]] for f in names]
T["t4"] = pipe(["Flag", "Records", "Institutions", "Every quarter", "Highest rate (size group)", "Where it concentrates"],
               rows, widths=[12, 7, 8, 7, 14, 36], align=["l", "r", "r", "r", "l", "l"])

srch = pd.read_csv(os.path.join(pdir, "model_search_validation.csv"))
GRID = {"Random forest": "Minimum leaf 20, 50, 100, 200, 500 × features per split 0.33, 0.5, 1.0 (150 trees in the search, 300 in the final model)",
        "Ridge": "Penalty 0.1, 1, 10, 100, 1,000",
        "Lasso": "Penalty 0.0001, 0.001, 0.01, 0.1",
        "Boosting (squared error)": "Maximum leaves 15, 31, 63 × minimum leaf 50, 200",
        "Boosting (absolute error)": "Maximum leaves 15, 31, 63 × minimum leaf 50, 200"}
rows = []
for m, grid in GRID.items():
    g = srch[srch["model"] == m]
    key = "val_MAE" if "absolute" in m else "val_RMSE"
    b = g.loc[g[key].idxmin()]
    chosen = (b["setting"].replace("max_leaf_nodes=", "maximum leaves ").replace("min_samples_leaf=", "minimum leaf ")
              .replace("max_features=", "features ").replace("leaf=", "minimum leaf ").replace("alpha=", "penalty "))
    rows.append([m, grid, chosen,
                 "MAE" if "absolute" in m else "RMSE", f"{b['val_MAE']:.4f}", f"{b['val_RMSE']:.4f}"])
T["tSearch"] = pipe(["Model", "Settings searched", "Chosen", "Chosen by", "Validation MAE", "Validation RMSE"],
                    rows, widths=[16, 34, 18, 7, 8, 8], align=["l", "l", "l", "l", "r", "r"])

# ---------------------------------------------------------------- Appendix A code
tools_src = open(os.path.join(code, "bank_text_tools.py"), encoding="utf-8").read()
tree = ast.parse(tools_src)
want = ["FDIC_URL", "HEADERS", "download_fdic_quarter"]
parts = []
for node in tree.body:
    name = node.name if isinstance(node, ast.FunctionDef) else (
        node.targets[0].id if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) else None)
    if name in want:
        parts.append(ast.get_source_segment(tools_src, node))
code_md = "```python\n# from bank_text_tools.py\n" + "\n\n".join(parts) + "\n```"

# literal word lists for Appendix C
s = pd.read_csv(os.path.join(pdir, "minutes_sentences_finbert.csv"))
sys.path.insert(0, code)


def literal_sets(path, names_):
    tree_ = ast.parse(open(path, encoding="utf-8").read())
    out = {}
    for node in tree_.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in names_:
            out[node.targets[0].id] = sorted(ast.literal_eval(node.value))
    return out


lists = literal_sets(os.path.join(code, "step2_text.py"), {"UNCERTAINTY", "WEAKENING", "PRICE_WORDS"})
lists.update(literal_sets(os.path.join(code, "bank_text_tools.py"), {"NEGATION_WORDS", "CREDIT_WORDS", "TIGHT_WORDS"}))

# ---------------------------------------------------------------- Appendix C lists
def words(k):
    return ", ".join(lists[k])
lists_md = "\n\n".join([
    f"*Uncertainty ({len(lists['UNCERTAINTY'])} terms):* {words('UNCERTAINTY')}.",
    f"*Economic weakening ({len(lists['WEAKENING'])} terms):* {words('WEAKENING')}.",
    f"*Credit constraint:* a sentence counts when it contains at least one credit word "
    f"({words('CREDIT_WORDS')}) and at least one tightness word ({words('TIGHT_WORDS')}).",
    f"*Negation rule:* a dictionary match is not counted when one of these words appears within the three words "
    f"before it: {words('NEGATION_WORDS')}.",
    f"*Price-context rule:* a weakening match is not counted when one of these words appears within four words "
    f"before or after it: {words('PRICE_WORDS')}.",
    "*Matching:* words are matched in lowercase as whole words; counts are divided by the number of words in the "
    "quarter's outlook sections and multiplied by 1,000.",
])

# ---------------------------------------------------------------- assemble
for k, v in T.items():
    body = body.replace("{{TABLE:" + k + "}}", v)
body = body.replace("{{APPENDIX_A_CODE}}", code_md).replace("{{APPENDIX_C_LISTS}}", lists_md)
left = re.findall(r"\{\{[^}]+\}\}", body)
assert set(left) <= {"{{PB}}"}, left
html_md = body.replace("{{PB}}", '```{=html}\n<div class="pb"></div>\n```').replace("FIGDIR/", "figures/")
docx_md = body.replace("{{PB}}", '```{=openxml}\n<w:p><w:r><w:br w:type="page"/></w:r></w:p>\n```') \
              .replace("FIGDIR/", "figures/").replace(".svg)", ".png)")
open(os.path.join(build, "report_html.md"), "w", encoding="utf-8").write(html_md)
open(os.path.join(build, "report_docx.md"), "w", encoding="utf-8").write(docx_md)
shutil.copy(os.path.join(src, "apa.css"), build)
shutil.copy(os.path.join(src, "template.html"), build)

PANDOC = shutil.which("pandoc") or "/opt/homebrew/bin/pandoc"
FROM = "markdown-tex_math_dollars+smart"
subprocess.run([PANDOC, "report_html.md", "-f", FROM, "-t", "html5", "-s", "--template", "template.html",
                "--css", "apa.css", "--metadata", "pagetitle=ALY 6630 Final Project Report", "-o", "report.html"],
               cwd=build, check=True)
subprocess.run([PANDOC, "report_docx.md", "-f", FROM, "-t", "docx", "-o", "report.docx"], cwd=build, check=True)
chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--no-first-run",
                f"--user-data-dir={os.path.join(build, 'chrome_profile')}",
                f"--print-to-pdf={os.path.join(build, 'report.pdf')}",
                "file://" + os.path.join(build, "report.html")], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

# ---------------------------------------------------------------- LaTeX version (apa7 document class)
TEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
               "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
TABLE_SIZE = {"t3": r"\footnotesize", "tC": r"\footnotesize", "tPrep": r"\footnotesize",
              "tModels": r"\footnotesize", "tRank": r"\footnotesize", "tTextQ": r"\footnotesize", "tSearch": r"\footnotesize",
              "tB": r"\footnotesize", "t4": r"\footnotesize"}
LATEX_WIDTHS = {"tPrep": [17, 8, 12, 7, 6, 6, 7, 7, 8, 6], "tSearch": [15, 31, 18, 7, 10, 10], "t3": [12, 10, 8, 8, 8, 8, 9, 9, 13], "t4": [12, 9, 11, 8, 14, 30], "tC": [13, 8, 5, 6, 8, 9, 9, 9, 11, 10]}   # wider numeric headers than in the HTML version


def tex(t):
    t = "".join(TEX_SPECIAL.get(ch, ch) for ch in str(t))
    return re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", t)


def latex_table(k):
    """Same rows as the markdown table, as a single-spaced tabularx with APA horizontal rules."""
    header, rows, widths, align = TABLE_DATA[T[k]]
    n = len(header)
    widths = LATEX_WIDTHS.get(k) or widths or [10] * n
    align = align or ["l"] + ["r"] * (n - 1)
    cols = "".join(r">{\hsize=%.3f\hsize%s\arraybackslash}X" % (n * w / sum(widths),
                   r"\raggedleft" if a == "r" else r"\raggedright") for w, a in zip(widths, align))
    return "\n".join([r"{%s\linespread{1}\selectfont\setlength{\tabcolsep}{4pt}" % TABLE_SIZE.get(k, r"\small"),
                      r"\begin{tabularx}{\linewidth}{@{}%s@{}}" % cols, r"\toprule",
                      " & ".join(tex(h) for h in header) + r" \\", r"\midrule",
                      *[" & ".join(tex(c) for c in r) + r" \\" for r in rows],
                      r"\bottomrule", r"\end{tabularx}}"])


raw_md = open(os.path.join(src, "final_body.md"), encoding="utf-8").read()
abstract_md = raw_md.split("::: noindent\n", 1)[1].split("\n:::", 1)[0]
keywords = raw_md.split("*Keywords:* ", 1)[1].split("\n", 1)[0]
latex_md = raw_md[raw_md.index("# Introduction"):]
for k in T:
    latex_md = latex_md.replace("{{TABLE:" + k + "}}", "```{=latex}\n" + latex_table(k) + "\n```")
latex_md = (latex_md.replace("{{APPENDIX_A_CODE}}", code_md).replace("{{APPENDIX_C_LISTS}}", lists_md)
            .replace("{{PB}}", "```{=latex}\n\\clearpage\n```").replace("FIGDIR/", "figures/"))
assert not re.findall(r"\{\{[^}]+\}\}", latex_md)
tex_dir = os.path.join(build, "latex")
os.makedirs(os.path.join(tex_dir, "figures"), exist_ok=True)
for f in os.listdir(os.path.join(project, "figures")):
    if f.endswith(".pdf"):
        shutil.copy(os.path.join(project, "figures", f), os.path.join(tex_dir, "figures", f))
open(os.path.join(tex_dir, "body.md"), "w", encoding="utf-8").write(latex_md)
open(os.path.join(tex_dir, "abstract.md"), "w", encoding="utf-8").write(abstract_md)
LFROM = FROM + "+autolink_bare_uris"
subprocess.run([PANDOC, "body.md", "-f", LFROM, "-t", "latex", "--syntax-highlighting=idiomatic",
                "--lua-filter", os.path.join(src, "apa7_filter.lua"), "-o", "body.tex"], cwd=tex_dir, check=True)
abstract_tex = subprocess.run([PANDOC, "abstract.md", "-f", LFROM, "-t", "latex"], cwd=tex_dir, check=True,
                              capture_output=True, text=True).stdout.strip()
preamble = open(os.path.join(src, "apa7_preamble_final.tex"), encoding="utf-8").read()
main_tex = (preamble.replace("%%ABSTRACT%%", abstract_tex).replace("%%KEYWORDS%%", keywords.strip())
            + "\n\\begin{document}\n\\maketitle\n\\RaggedRight\n\n"
            + open(os.path.join(tex_dir, "body.tex"), encoding="utf-8").read() + "\n\\end{document}\n")
open(os.path.join(tex_dir, "main.tex"), "w", encoding="utf-8").write(main_tex)
for f in ("body.md", "abstract.md", "body.tex"):
    os.remove(os.path.join(tex_dir, f))
LATEXMK = shutil.which("latexmk") or "/Library/TeX/texbin/latexmk"
if os.path.exists(LATEXMK):
    latexmk = subprocess.run([LATEXMK, "-pdf", "-interaction=nonstopmode", "-halt-on-error",
                              "main.tex"], cwd=tex_dir, capture_output=True, text=True)
    print("latexmk exit code:", latexmk.returncode, "->", os.path.join(tex_dir, "main.pdf"))
else:
    print("latexmk not found: main.tex written but not compiled ->", os.path.join(tex_dir, "main.tex"))

# ---------------------------------------------------------------- word count (main text)
main = body[body.index("# Introduction"):body.index("# References")]
main = re.sub(r"```.*?```", " ", main, flags=re.S)
no_tables = "\n".join(l for l in main.splitlines() if not l.startswith("|") and "![](" not in l)
count = lambda t: len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'’.,%$–-]*", t))
fig_tab = "\n".join(l for l in no_tables.splitlines() if l.startswith("*Note.*") or re.match(r"^\*[A-Z].*\*$", l))
print("main-text words (incl. figure/table titles and notes):", count(no_tables))
print("of which figure/table titles and notes:", count(fig_tab))
print("built:", os.path.join(build, "report.pdf"))
