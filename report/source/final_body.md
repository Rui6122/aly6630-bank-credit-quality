::: titlepage
**Bank Financial Health, FOMC Minutes, and Next-Quarter Credit Asset Quality: Can Analysts Tell Which Banks to Watch?**

Shiyue Qiu, Minh Tung Nguyen, Mehak Agrawal, and Rui Zhang

College of Professional Studies, Northeastern University

ALY 6630

Edwin, Vivian Clements

December 17, 2026
:::

{{PB}}

# Abstract

::: noindent
Credit-risk analysts must decide each quarter which banks deserve a closer review. We asked whether a bank's financial data, and the minutes of the Federal Open Market Committee (FOMC), help forecast a bank's noncurrent loan ratio one quarter ahead and identify the banks whose ratio will rise sharply. We used Federal Deposit Insurance Corporation (FDIC) data for 2021 Q1 to 2026 Q3 (107,268 bank-quarter records), all 44 FOMC minutes released from January 2021 to June 2026, and five macroeconomic series. The target is highly skewed: 13.7% of bank-quarters have no noncurrent loans, and in the held-out quarters 56% of next-quarter changes were smaller than 0.1 percentage point. Persistence, which assumes that the ratio will not change, had a lower mean absolute error (MAE) than ridge and lasso regression, random forests, and boosting trained on squared error in all seven held-out quarters. Only boosting trained on absolute error beat it, by 1.2% (95% interval 0.7% to 1.7%); in a rolling backtest over 18 quarters, including the 2023 banking stress, it beat persistence in 15, by 2.0% on average. The models gain on banks whose high ratios fall back but lose on stable and deteriorating banks. For finding banks whose ratio rises by 0.5 percentage point or more, a classifier trained for that event reached 3.2 times the base rate among its top 100 banks, but sorting by the current ratio did almost as well. FOMC language tracks events such as the 2023 banking stress, yet at the quarter level it added no reliable information beyond the sector's own trend and standard macroeconomic indicators, and it did not improve bank-level forecasts or rankings.
:::

*Keywords:* credit asset quality, noncurrent loans, FDIC, FOMC minutes, persistence benchmark, gradient boosting, precision at K

{{PB}}

::: papertitle
**Bank Financial Health, FOMC Minutes, and Next-Quarter Credit Asset Quality: Can Analysts Tell Which Banks to Watch?**
:::

# Introduction

When a bank's borrowers stop paying, their loans first become past due and then noncurrent, which means at least 90 days past due or no longer accruing interest (Federal Deposit Insurance Corporation [FDIC], 2026a). The noncurrent loan ratio, noncurrent loans divided by total loans, is one of the first numbers a credit-risk analyst checks when reviewing a bank. Every FDIC-insured institution reports it each quarter, so it can be compared across thousands of banks.

Bank balance sheets show what has already happened. The FOMC minutes, released about three weeks after each policy meeting, describe how policymakers see the economy, including uncertainty, signs of weakening, and conditions in credit markets (Board of Governors of the Federal Reserve System, n.d.). If that discussion contains information about where loan quality is heading, it might add something that balance sheets do not yet show. Neither data source is new: machine learning has been used to predict U.S. bank failures from financial data (Hu et al., 2025), and finance-specific dictionaries were developed for financial text (Loughran & McDonald, 2011). Our contribution lies in how the question is tested. First, we forecast a continuous measure of credit quality one quarter ahead for every insured bank and judge each model against persistence, the forecast an analyst gets for free, rather than only against other models. Second, we evaluate the models for the decision analysts actually make, choosing a limited number of banks to review, with precision and recall at *K* and a rolling backtest that includes the 2023 banking stress, and we show that forecast accuracy and ranking ability can point in opposite directions. Third, we test the FOMC text at the level at which it varies, 22 quarters, against the sector's own trend and standard macroeconomic indicators, instead of counting 100,000 bank records that share the same text as independent evidence.

This final report completes the analysis presented in our December 5 draft and responds to the instructor's feedback on it. Appendix B maps each feedback point to the section that addresses it.

## Audience and Research Questions

Our audience is credit-risk analysts at supervisors, lenders, and investors who monitor many banks and must decide each quarter which institutions to put on a watchlist. They would ask three questions, which are our research questions (RQs):

::: qlist
**RQ1.** Can a bank's own financial data forecast next quarter's noncurrent loan ratio more accurately than assuming that it will not change (persistence), and can they identify the banks whose ratio will rise substantially?

**RQ2.** How does FOMC language about uncertainty, economic weakening, and credit constraints change over time, and does it tell us anything about later sector credit quality beyond the sector's own trend and standard macroeconomic indicators?

**RQ3.** Does adding FOMC text measures to bank-level models improve forecasts or the ranking of banks for review?
:::

Our November report stated the expected results in advance, and we restate them as hypotheses. H1: models using bank financial data will have lower MAE and root mean squared error (RMSE) than persistence in each test quarter. H2: quarters with more uncertainty, weakening, and credit-constraint language will be followed by rising sector noncurrent ratios. H3: adding text measures will lower forecast errors consistently across test quarters and bank sizes. The ranking measures and the comparison with macroeconomic indicators were added after the draft at the instructor's request, so for them we did not set thresholds in advance.

# Data

*FDIC bank data.* On December 5, 2026, we downloaded all records for the 23 report dates from March 31, 2021 to September 30, 2026 from the FDIC BankFind Suite financial API (FDIC, n.d.-a), keeping 21 fields (Table 1). The target, NCLNLSR, is noncurrent loans and leases divided by adjusted total loans and leases, in percent (FDIC, n.d.-b). We recomputed it from its two parts, and it matched for every record with positive loans.

*FOMC minutes.* We collected all 44 minutes released between January 1, 2021 and June 30, 2026 (Board of Governors of the Federal Reserve System, n.d.) and extracted the section "Participants' Views on Current Conditions and the Economic Outlook" from each (about 94,800 words and 3,223 sentences in total). Assigning each document to the quarter in which it was released gives 22 quarterly text observations.

*Macroeconomic indicators.* To answer the instructor's question about conventional indicators, we downloaded five series from Federal Reserve Economic Data (Federal Reserve Bank of St. Louis, n.d.) on December 11, 2026: the unemployment rate (UNRATE), real gross domestic product (GDPC1), the effective federal funds rate (FEDFUNDS), the spread between 10-year and 2-year Treasury yields (T10Y2Y), and the spread between Baa corporate bond yields and the 10-year Treasury yield (BAA10Y). We averaged each series within each quarter and added the change in unemployment and the annualized growth of real GDP.

*Prediction point.* A forecast is useful only if it uses information available when it is made. Banks must file their Call Report within 30 days after the quarter end, or 35 days for banks with more than one foreign office (FDIC, 2026b), so we set the prediction point at 60 days after the quarter end. Text features for quarter *t* use only minutes released during quarter *t*, and the quarterly averages of the macroeconomic series are also published by then. The forecast target, the ratio at the end of the next quarter, becomes public one to two months after that quarter ends, so the forecast gives an analyst about two to three months of lead time (Appendix E, Figure E6). One limit remains: banks can amend a Call Report after filing, and the API serves the values as currently stored. We did not use the versions first published for each quarter (reporting vintages), so our results are retrospective predictions that assume the stored values were available at the prediction point.

::: {.tbl .keep}
**Table 1**

*Data Sources and Samples*

{{TABLE:t1}}
:::

# Data Preparation

## Cleaning Steps

We prepared the data in seven steps; the code for each is in our project folder, and Appendix A shows the download functions.

1. *Selecting columns.* We kept 21 of several hundred API fields: identifiers, size, credit quality, capital, and profitability.
2. *Converting types.* We converted report dates to quarters and a running quarter number, used to check whether two reports are consecutive.
3. *Setting undefined ratios to missing.* When a bank reports zero loans, the API shows the ratio as 0. We set it to missing in these 2,004 records; before this step, banks switching between zero and positive loans created artificial jumps.
4. *Building features.* Using only the current and earlier quarters, we computed the change in the ratio, its volatility (standard deviation over the last four consecutive quarters), the number of consecutive increases, ROA, quarterly growth in assets, deposits, and loans, equity, loans, and deposits as percentages of assets, and log assets. Changes and growth rates use only back-to-back quarters.
5. *Building bank pairs.* We paired each bank-quarter with the bank's report exactly one quarter later, keeping pairs with positive loans in both quarters: 69,984 training pairs (outcome quarters 2021 Q2–2024 Q4), 17,514 validation pairs (2025), and 12,664 test pairs (2026 Q1–Q3).
6. *Handling missing values.* ROE was replaced by ROA, because ROE is missing by definition when retained earnings are negative (FDIC, n.d.-b). Other missing values are filled inside each model, using statistics from the training period only.
7. *Cleaning the text.* We parsed each page with Beautiful Soup, normalized quotes and spaces, removed the section heading, and split the text into sentences.

## Distributions Before and After Preparation

Table 2 follows the main variables through the preparation steps. Setting undefined ratios to missing (step 3) removes 2,004 artificial zeros, lowering the share of zero ratios from 15.4% to 13.7%, and changes the skewness of the quarterly change from −5.1 to +4.25, so that large increases, not large decreases, form the long tail. Requiring positive loans in both quarters of a pair (step 5) removes trust companies and similar institutions without loans; because these have extreme profitability (median ROA 6.8%), the 99th percentile of ROA falls from 9.4% to 3.7%. Building features from back-to-back quarters (step 4) leaves volatility missing for 16.4% of records, and median imputation (step 6) then lowers its standard deviation from 0.46 to 0.43 points and puts 14,752 identical values at the median.

::: {.tbl .keep}
**Table 2**

*Descriptive Statistics Before and After the Main Preparation Steps*

{{TABLE:tPrep}}

*Note.* Ratios, changes, and volatility are in percent or percentage points; ROA and asset growth in percent. Stage 6 fills missing values with the training-period median, as in the draft; the alternatives are compared in Table 3.
:::

## Missing Volatility and Imputation

A missing volatility value does not mean typical volatility. Of the 14,752 pairs with missing volatility, 99.2% fall in the first three quarters of our data (2021 Q1–Q3), simply because four quarters of history do not yet exist. The other 122 pairs belong to banks that first reported after 2021 Q2; these are small (median assets of $48 million, against $344 million for all pairs). As a result, 21.0% of training pairs but only about 0.1% of validation and test pairs lack volatility.

We compared nine ways of handling these values (Table 3). To measure imputation accuracy, we took 20,000 complete training rows, hid values using missing-value patterns copied from real incomplete rows, and refilled them. K-nearest-neighbor (KNN) imputation with 10 neighbors (Troyanskaya et al., 2001) recovered the hidden volatility values best (MAE 0.086 points, against 0.182 for the median and 0.155 for iterative imputation with Bayesian ridge regression; van Buuren & Groothuis-Oudshoorn, 2011), and it kept most of the spread of the true values (Figure 1). The median puts every missing bank at one value. Iterative imputation was unreliable for the heavy-tailed growth variables: for loan growth its MAE was 559 percentage points, because a linear model extrapolates far beyond the data. Two group-based methods did not do better: the median of the bank's size and specialization group (peer-group imputation) was almost identical to the overall median (MAE 0.181), and the median of a k-means cluster of similar banks helped for volatility (0.166) but failed for loan growth (MAE 63 percentage points), because a few extreme banks form clusters of their own. We also tested a missing-value indicator, volatility from two to four available quarters plus the number of quarters (leaving 5.0% missing), training only on banks with full history, and boosting's own handling of missing values.

For forecasting, these choices made almost no difference (test MAE 0.2952 to 0.2965 points), because almost all missing values lie in the first training quarters and hardly any in the test data. We therefore kept the simpler methods in the final models: median imputation for the random forest, median imputation with missing-value indicators for the linear models, and native handling of missing values for boosting. KNN imputation is the better choice when the filled values themselves are reported.

::: fig
**Figure 1**

*Volatility of the Noncurrent Ratio: Observed Values and Values Filled by Three Imputation Methods, Training Pairs*

![](FIGDIR/fig_prep_volatility_imputation.svg){width=100%}

*Note.* Grey: 55,265 training pairs with four quarters of history. Lines: the values filled in for the 14,719 training pairs without that history. Values above 1.5 points are shown at 1.5.
:::

::: {.tbl .keep}
**Table 3**

*Imputation Choices: Accuracy on Hidden Values and Effect on Test Forecasts*

{{TABLE:tImp}}

*Note.* Accuracy columns: 20,000 complete training rows with values hidden in real missing-value patterns; SD ratio is the standard deviation of the filled values divided by that of the true values. Forecast columns: random forest with the draft settings (300 trees, minimum 200 pairs per leaf), retrained on training and validation pairs and evaluated on 12,664 test pairs. AP = average precision for identifying a rise of 0.5 percentage point (pp) or more.
:::

## Outliers and Their Causes

We checked every numerical and engineered feature with Tukey's (1977) far-out rule, which flags values more than three interquartile ranges beyond the quartiles (Table 4). Most features have 2% to 5% of records outside the fences. A rule based on the z-score, by contrast, flags almost nothing in the growth rates (0.004% of loan-growth records), because the extreme values inflate the standard deviation it relies on. The quarterly change is the exception, at 14.1%: because more than half of all changes are close to zero, the interquartile range is very narrow, and ordinary moves of half a point are flagged, so the rule is not suitable for this feature. Unusual ROA, equity, and deposit values come mainly from "other specialized" institutions under $1 billion, which make up 6.4% of all records but 47% to 59% of these outliers.

::: {.tbl .keep}
**Table 4**

*Records Outside Three Interquartile Ranges, 2021 Q1–2026 Q2*

{{TABLE:tIQR}}

*Note.* Fences are the first quartile minus three interquartile ranges and the third quartile plus three. Ratio, change, and volatility in percent or percentage points; growth rates and ROA in percent.
:::

Single features miss banks that are unusual in combination, so we also applied Isolation Forest (Liu et al., 2008) and the Local Outlier Factor (LOF; Breunig et al., 2000) to all 4,224 banks in 2026 Q2, using the 11 standardized features and flagging 2% of banks with each method. Isolation Forest flagged 85 banks and LOF 85; 50 were flagged by both and 120 by at least one. For each flagged bank, we identified the features furthest from the median and assigned a reason (Table 5). The largest group, 36 banks, has a specialized business model, such as credit-card, consumer, or trust-like institutions, which make up 30% of flagged banks but under 5% of all banks. Others had real credit problems (27), a balance sheet that jumped in one quarter, usually after a merger (20), a large loss or unusually high profit (17), or unusual funding (14). Two further methods, distance to the 10 nearest neighbors and DBSCAN, flagged 85 and 43 banks; 35 banks were flagged by all four methods and 80 by at least two, and pairs of methods overlapped only partly (Jaccard index 0.41 to 0.57; Appendix E, Figure E5). These banks are not data errors, so we kept them. They matter for monitoring: from 2026 Q2 to Q3, the average absolute change in the ratio was 0.79 points for flagged banks and 0.27 for the rest.

::: {.tbl .keep}
**Table 5**

*Banks Flagged as Multivariate Outliers in 2026 Q2, by Reason*

{{TABLE:tOut}}

*Note.* Reasons were assigned by rules applied in this order: specialized business model (FDIC specialization group or charter class), balance-sheet jump (asset growth above 25% or loan or deposit growth above 40%), unusual funding (equity above 25% or deposits below 50% of assets), credit problems (ratio above 5%, change above 2 points, or volatility above 2 points), and large loss or profit (ROA below −1% or above 4%).
:::

# Exploratory Findings

This section reports the findings that shape the models. The complete foundational analysis, with the distributions of all numerical and categorical variables, their correlations and associations, missing-value patterns, the four outlier methods, and the relevance of each feature, is in Appendix E.

## The Target Is Skewed and Depends on Bank Size

Among the 100,980 bank-quarters with positive loans, 13.7% have no noncurrent loans, the median ratio is 0.34%, and the mean is 0.74%, pulled up by a long right tail (99th percentile 6.01%, skewness 7.8; Figure 2). The quarterly change is centered near zero (standard deviation 0.62 points): the ratio fell in 51.0% of bank-quarters, rose in 38.0%, and stayed exactly the same in 11.0%, and large increases are more common than large decreases.

::: fig
**Figure 2**

*Distribution of the Noncurrent Loan Ratio (Left) and Its Quarterly Change (Right), 2021 Q1–2026 Q2*

![](FIGDIR/fig1_target_distribution.svg){width=100%}

*Note.* Left: 100,980 bank-quarters with positive loans; values above 6% are shown at 6%. Right: 95,974 changes between back-to-back quarters, clipped at ±2 percentage points for display. Statistics in the panels use unclipped data.
:::

Bank size changes this picture (Table 6). Among banks under $100 million in assets, 29.6% of bank-quarters have no noncurrent loans, against 2–4% above $1 billion, and the standard deviation of the quarterly change falls from 1.02 points for the smallest banks to 0.13 points for the largest. A small bank has few loans, so one problem loan moves its ratio a lot. Warning thresholds should therefore depend on size, and any average forecast error will be dominated by small banks.

::: {.tbl .keep}
**Table 6**

*Noncurrent Loan Ratio and Its Quarterly Change by Asset-Size Group, 2021 Q1–2026 Q2*

{{TABLE:t3}}

*Note.* Size groups follow the FDIC Quarterly Banking Profile and use each bank's assets in the same quarter. pp = percentage points.
:::

The data-quality problems are also concentrated. Zero loan denominators come from 130 institutions, mostly trust and other specialized institutions; missing equity from 9 branches of foreign banks and 8 noninsured trust or commercial institutions; and negative equity (211 records) from 42 institutions, almost all from 2022 Q2 onward, whose median noncurrent ratio, 0.27%, is below the all-bank median. Appendix D (Table D1) gives the details.

## Sector Credit Quality Diverged by Size After 2024

For the quarter-level analysis we computed a sector ratio for each quarter, total noncurrent loans divided by total loans, for all banks and three size groups (Figure 3). The all-bank ratio fell from 1.14% in 2021 Q1 to 0.72% in 2022 Q3, rose to 0.98% by 2024 Q4, and has stayed between 0.93% and 0.98% since. Since 2025 the groups have diverged: the ratio of banks under $1 billion rose from 0.67% in 2024 Q4 to 0.90% in 2026 Q3 and that of $1–10 billion banks from 0.75% to 1.04%, while the over-$10 billion group fell from 1.04% to 0.92%. Group ratios can be moved by very few banks: one institution accounted for about 70% of the increase in noncurrent loans behind the 2026 Q3 jump of the $1–10 billion group.

::: fig
**Figure 3**

*Sector Noncurrent Loan Ratio by Bank Size, 2021 Q1–2026 Q3*

![](FIGDIR/fig3_sector_ratio_by_size.svg){width=85%}

*Note.* Total noncurrent loans divided by total loans, in percent. Groups use each bank's assets in the same quarter.
:::

## FOMC Language Follows the Policy Cycle

We measured the outlook sections in three ways. *Dictionaries*, following the idea that finance text needs domain-specific word lists (Loughran & McDonald, 2011), count uncertainty terms, economic-weakening terms, and sentences that combine a credit word with a tightness word, per 1,000 words, ignoring matches after a negation word and weakening words near *inflation* or *prices* (Appendix C). *FinBERT*, a language model trained on financial text (Araci, 2019; ProsusAI, n.d.), labels each sentence, and we use the share labeled negative. *TF-IDF* weights of words and two-word phrases, fitted on the 15 training quarters only and reduced to one "tightening score," separate accommodation language (*asset purchases*, *vaccinations*) from tightening and banking language (*restrictive*, *banking sector*, *credit conditions*).

The measures follow the policy cycle and specific events (Figure 4). Credit-constraint language is almost absent except in 2023 Q2–Q4 (18, 13, and 11 sentences), after the March 2023 meeting whose minutes discuss developments at Silicon Valley Bank, Signature Bank, and Credit Suisse (Board of Governors of the Federal Reserve System, 2023). Weakening language rose from 1.3–3.6 per 1,000 words in 2021 to an average of 5.6 from 2022 Q3. Uncertainty language peaked in 2025 Q2 and Q3, when the word "tariff" appears 34 and 48 times. The TF-IDF tightening score rose through 2022 and peaked in 2023 Q3, and the all-bank noncurrent ratio rose from the second half of 2023, roughly a year behind the tightening language.

::: fig
**Figure 4**

*FOMC Text Measures by Release Quarter, 2021 Q1–2026 Q2*

![](FIGDIR/fig4_text_measures.svg){width=88%}

*Note.* Dictionary measures are counts per 1,000 words of the outlook sections released in each quarter; the dashed line shows the weakening count before the negation and price-context rules. FinBERT: share of sentences labeled negative. Grey and green shading mark the text quarters whose outcomes fall in the validation and test periods.
:::

## How Far Can the Text Measures Be Trusted?

The negation and price-context rules matter: they removed 74 of 519 weakening matches, 72 of them because the word described prices, as in "inflation slowed." In our draft, 20 sampled sentences per dictionary were labeled by Claude, the AI assistant described in Contributions and Use of AI Tools; 90% of the kept uncertainty and credit-constraint matches were real, but only 71% of weakening matches after the rules (Appendix C, Table C1). Those labels come from one reviewer that also helped write the word lists, and FinBERT's labels have not been checked at all. FinBERT was trained on financial news, so it may, for example, label a sentence about rising inflation negative even though it says nothing about loan quality.

To address this, we prepared review packets for two team members, who label the same 240 sentences independently and without AI tools: 60 sentences for checking FinBERT (20 per FinBERT label, with the label hidden), 120 dictionary matches (40 per list, including sentences from 2024 Q4–2026 Q2), and 60 sentences without any match, to find false negatives. Agreement between the reviewers will be measured with Cohen's (1960) kappa. At the time of writing, this review had not been completed, so the dictionary precision figures above remain rough estimates from one reviewer, and FinBERT's labels remain unvalidated. These limits affect the description of the text in RQ2 but not the main findings below, which hold for all five text measures.

# Does Text Add Information at the Quarter Level?

Every bank in a quarter receives the same text values, so the text features contain only 22 distinct observations, 15 of them in the training period. We therefore tested the text at the quarter level, against the change in each group's sector ratio *k* quarters ahead, rather than treating 100,000 bank records as separate evidence.

Raw correlations look promising: text levels are positively correlated with later sector changes for every measure and group, and the TF-IDF tightening score reaches 0.80 to 0.90 for all banks and for banks over $10 billion. However, text and credit quality share one slow movement, from accommodation and falling ratios in 2021–2022 to tightening and rising ratios from 2023. When we used quarter-to-quarter changes in the text instead of its level, the median absolute correlation dropped from 0.46 to 0.09.

We then asked whether the text adds anything beyond the sector's own trend (its change over the previous quarter) and two macroeconomic indicators chosen in advance, the federal funds rate and the Baa credit spread. First, we removed the part of the text measure and of the later sector change that these three variables explain and correlated what remained, using a rotation test that shifts the text series in time to keep its slow pattern. Only 1 of 40 tests (5 measures × 4 groups × horizons of one and four quarters) reached *p* < .05, about the one expected by chance, and that one has the opposite sign to H2: more weakening language was followed by a smaller rise for banks over $10 billion. The test has little power: with 21 and 18 quarters, its smallest possible *p* value is .048 one quarter ahead and .056 four quarters ahead. Second, we made out-of-sample forecasts: each quarter, small regressions were refitted on past quarters only, starting with 10 quarters, and used to predict the next change (Table 7). Adding the macroeconomic indicators to the sector trend lowered the error in all 8 group-horizon combinations, but adding a text measure lowered it further in only 10 of 40 cases and by 10% or more in only 4.

::: {.tbl .keep}
**Table 7**

*Out-of-Sample MAE of Quarter-Level Forecasts of the Sector Ratio Change (Percentage Points)*

{{TABLE:tTextQ}}

*Note.* Each forecast uses a regression fitted only on earlier quarters (expanding window, first fit on 10 quarters): 11 forecasts one quarter ahead and 5 forecasts four quarters ahead. Macro = federal funds rate and Baa credit spread. Best text = lowest MAE among the five models that add one text measure; TF-IDF = tightening score, FinBERT = negative share.
:::

# Forecasting and Ranking Banks

## Design

We compared persistence with ridge and lasso regression (Hoerl & Kennard, 1970; Tibshirani, 1996), random forests (Breiman, 2001), and gradient boosting (Friedman, 2001), all predicting the change in the ratio from the 12 financial features, with the forecast equal to the current ratio plus the predicted change. Boosting was trained once on squared error and once on absolute error. Following the instructor's suggestions, we also tried predicting the logarithm of one plus the next ratio, and a two-part model that first predicts whether the next ratio will be zero and then, if not, its size. Settings were chosen on the 2025 validation year from a grid (15 random forest settings, 9 for ridge and lasso, and 12 for boosting; Appendix D, Table D2), using RMSE for squared-error models and MAE for the absolute-error model. Final models were retrained on training and validation pairs and evaluated once on 2026 Q1–Q3. To judge whether differences are real, we resampled banks with replacement 2,000 times and recomputed the difference from persistence.

## Results: Complexity Did Not Beat Persistence

Table 8 and Figure 5 show the results. Every model trained on squared error had a higher MAE than persistence in all seven held-out quarters: in the test period, by 4.8% for boosting, 5.6% for the random forest, and 7.2% for ridge regression. Their RMSE was slightly lower than that of persistence in validation (by 1.4% to 2.3%), but in the test period the gain shrank to under 0.5% and was within the range expected by chance. The log target and the two-part model were worse on both measures, by 11% to 12% in test MAE. Only boosting trained on absolute error beat persistence on MAE, in six of seven quarters, by 1.3% in validation and 1.2% in the test (95% interval 0.7% to 1.7%). More model complexity therefore bought little: the best result came not from a more flexible model but from matching the training loss to the measure that matters for the typical bank.

::: {.tbl .keep}
**Table 8**

*Forecast Errors on Held-Out Data (Percentage Points)*

{{TABLE:tModels}}

*Note.* Validation: trained on outcomes 2021 Q2–2024 Q4 and evaluated on 2025 (17,514 pairs). Test: retrained on outcomes through 2025 Q4 and evaluated on 2026 Q1–Q3 (12,664 pairs). The last two columns count the seven held-out quarters in which the model's error was lower than that of persistence. The lowest value in each column is in bold.
:::

::: fig
**Figure 5**

*Difference in Forecast Error From Persistence, With 95% Intervals*

![](FIGDIR/fig_models_vs_persistence.svg){width=100%}

*Note.* Percentage difference in MAE (left) and RMSE (right) from persistence; negative values mean a smaller error. Intervals come from 2,000 resamples of banks (4,444 banks in validation, 4,266 in the test).
:::

## Why Persistence Wins

The errors show where the models gain and lose (Figure 6). In the held-out data, 56% of banks changed by less than 0.1 point. For these stable banks, persistence is almost exact (MAE 0.029), while the random forest's MAE is 0.073, because it predicts some change for every bank: its predicted change averages 0.09 points in absolute value and is below 0.01 for only 7.6% of banks. The forest gains on the 21% of banks whose ratio fell by at least 0.1 point (MAE 0.435 against 0.515), because banks with high ratios tend to see them come down. It loses on the 8% whose ratio rose by 0.5 point or more (1.436 against 1.385), because for those banks it predicts a fall, not a rise. Added up, the small losses on many stable banks outweigh the gains on the improving banks. Boosting trained on absolute error predicts almost no change for most banks (below 0.01 for 46%), so it keeps most of persistence's accuracy on stable banks while capturing most of the gain on improving banks.

::: fig
**Figure 6**

*Forecast Errors by Type of Next-Quarter Change, Validation and Test Pairs*

![](FIGDIR/fig_errors_by_change_group.svg){width=100%}

*Note.* Left: MAE in each group of the 30,178 held-out pairs (log scale). Right: each group's contribution to the difference in overall MAE from persistence (MAE difference times the group's share of pairs); the bars of one model sum to its overall gap.
:::

Three further results explain why the models cannot do better. First, the information in the features is mainly mean reversion. The current ratio and the most recent change have the largest lasso coefficients, and banks with ratios above 5% saw an average fall of 0.44 points; yet even there, the random forest's MAE (1.736) equals that of persistence (1.737), because individual changes are noisy around that average. Second, the gains and losses are in the tails: the forest's median absolute error is larger than that of persistence (0.101 against 0.075 points), while its 99th percentile is smaller (2.65 against 2.76). Squared-error training rewards reducing the few large errors, and MAE rewards being exactly right for the many stable banks. Third, no model anticipated large deteriorations, which make up 40% of the total error of persistence. Their causes, such as a single large loan going bad at a small bank, are not visible in quarterly balance-sheet data.

The alternative targets did not help for the same reason. The log transformation reduced the influence of the right tail, but transforming the predictions back to percentages adds errors for the stable majority. In the two-part model, predicting whether the next ratio will be zero is easy (area under the ROC curve 0.96 in the test), but most banks at zero simply stay at zero, which persistence already predicts.

## Ranking Banks for Review

MAE and RMSE do not show whether a model helps analysts choose banks to review. We defined substantial deterioration as a rise of 0.5 percentage point or more in the next quarter, which happened to 8.2% of banks per test quarter (about 347 banks), and compared several ways of ranking banks: by the predicted change of the regression models, by the current ratio, by the most recent change, and by the probability of deterioration from a boosting classifier and a logistic regression trained for this event. This is the "occurrence" part of the instructor's suggestion to model the occurrence and size of deterioration separately. For each quarter we computed precision at *K* (the share of the top *K* banks that deteriorated), recall at *K* (the share of all deteriorating banks found in the top *K*), and average precision over the whole list, and averaged over quarters (Table 9 and Figure 7).

The classifiers trained for the event ranked best. In the test period, 27% of the boosting classifier's top 100 banks deteriorated, against 8.2% of all banks, and its average precision (0.170) was higher than that of the current ratio in all seven held-out quarters. However, a list sorted simply by the current ratio did nearly as well at the top (24% of its top 100, and 23.5% of its top 200 against the classifier's 22.7%), and the classifier beat it at the top 100 in only two of seven quarters. Recall was low for every method: the top 100 banks contained only 7.6% of the banks that deteriorated. The regression forecasts ranked worse than random (test AUC 0.43 to 0.45, below 0.5 in all seven quarters), because they expect banks with high ratios to improve, while these banks are also the most likely to jump. A model that is accurate on average can therefore be misleading for monitoring, and the ranking question needs its own model and its own measures.

*Threshold, cut-off, and size of the rise.* A rise of 0.5 point is the 95th percentile of quarterly changes in the training period, more than doubles the ratio of the median bank (0.32%), and gives about 350 banks per quarter, a list a team can still review. Under three alternative definitions the classifier kept a higher average precision than the current ratio, but its small edge in the top 100 disappeared for rarer events (Appendix D, Table D3). Because only 8% of banks deteriorate, the classifier's probabilities rarely exceed 0.5, so the default cut-off flagged no bank; the cut-off has to come from the team's review capacity, and weighting the classes equally inflated the probabilities without improving the ranking. Modeling the size of the rise separately, and ranking banks by probability times expected size, did not improve the list either.

## Backtest Across 18 Quarters and the 2023 Banking Stress

The test year, 2026, was calm. To see how the approach behaves in other conditions, we repeated it as a rolling backtest: for each outcome quarter from 2022 Q2 to 2026 Q3, the absolute-error boosting model and the deterioration classifier were refitted on the pairs whose outcome was known at the prediction point and used once (Figure 8; Appendix D, Table D4). The regression beat persistence in 15 of 18 quarters, by 2.0% on average, with its largest gains in 2022, when high ratios were still falling after the pandemic. During the 2023 banking stress it still beat persistence (by 2.6%), but the classifier was no better than sorting by the current ratio (16% of the top 100 each); the failures of 2023 came from deposit runs and interest-rate losses rather than from bad loans. Over all 18 quarters, the classifier beat the current-ratio list in average precision in every quarter and in the top 100 in 13. For the cases that matter most, no model helped: among the 5,019 bank-quarters whose ratio rose by 0.5 point or more, the regression missed by 1.44 points on average and persistence by 1.37.

::: fig
**Figure 8**

*Rolling Backtest: Forecast Gain Over Persistence and Precision of the Top 100 Banks, 2022 Q2–2026 Q3*

![](FIGDIR/fig_backtest_by_quarter.svg){width=100%}

*Note.* Each quarter uses models refitted only on outcomes known at its prediction point (4 to 21 training quarters). Shading marks the 2023 banking stress (outcome quarters 2023 Q1–Q2) and the 2025 tariff uncertainty (2025 Q2–Q3).
:::

::: fig
**Figure 7**

*Precision of the Top 50, 100, and 200 Banks by Ranking Method, Test Quarters 2026 Q1–Q3*

![](FIGDIR/fig_ranking_precision_at_k.svg){width=88%}

*Note.* Average over the three test quarters (4,188 to 4,259 banks each). The dotted line is the share of all banks whose ratio rose by 0.5 percentage point or more, which is the precision of a random list.
:::

::: {.tbl .keep}
**Table 9**

*Ranking Banks by Their Chance of Substantial Deterioration*

{{TABLE:tRank}}

*Note.* Substantial deterioration: the noncurrent ratio rises by 0.5 percentage point or more in the next quarter (7.7% of validation and 8.2% of test bank-quarters). Values are averages over quarters. AP = average precision; AUC = area under the ROC curve (0.5 = random). Precision and recall at 100 use the 100 highest-ranked banks of each quarter.
:::

## Text at the Bank Level

Finally, we added the sector features (the group ratio and its one- and four-quarter changes), the six macroeconomic features, and the five text features to the boosting model. Neither helped. In the test quarters, the financial-only model had the lowest MAE in all three quarters; the text features lowered the RMSE relative to the model with sector and macroeconomic features in four of seven quarters, about what chance would give, and relative to the financial-only model in only one. Adding text to the deterioration classifier left its test average precision unchanged (0.170).

The backtest gives 18 quarters in which to compare the financial-only model with the same model plus the five text features, by bank size, loan specialization, and period (Figure 9). In none of the 11 comparisons did text lower the forecast error or raise average precision with a 95% interval that excluded zero. In six, including all banks together, the error was slightly higher with text (by 0.05% to 0.34%), most of all in the 2025 tariff quarters, when uncertainty language peaked. These intervals resample banks, and because every bank in a quarter shares the same text values, they understate the uncertainty about the text: the sample that matters for the text is the number of quarters, not of banks.

::: fig
**Figure 9**

*Change in Forecast Error and Average Precision From Adding FOMC Text, by Group, 18 Backtest Quarters*

![](FIGDIR/fig_text_increment_subgroups.svg){width=100%}

*Note.* Financial + text minus financial only. Intervals come from 500 resamples of banks, keeping all quarters of a bank together. Loan specialization follows the FDIC specialization group; n = bank-quarters.
:::

# Discussion

## RQ1: Bank Financial Data Against Persistence

H1 is not supported. For the typical bank, the current ratio is the best forecast of next quarter's ratio: no model trained on squared error beat persistence on MAE in any held-out quarter, and their small RMSE advantage in 2025 did not hold reliably in 2026. The one model that did beat persistence, boosting trained on absolute error, did so by only 1.2%, mostly because it predicts almost no change. The useful information in the financial features is mean reversion of high ratios, and it is small relative to the noise in individual changes; profitability, growth, and capital add little.

For monitoring, the answer is more encouraging but modest. A classifier trained to recognize substantial deterioration placed about three times as many deteriorating banks in its top 100 as a random list, but most of that comes from the current ratio, which an analyst can sort for free, and the top 100 still caught fewer than one in ten deteriorating banks.

## RQ2: FOMC Language and Sector Credit Quality

H2 is supported only descriptively. The FOMC language changes in clear ways that match events, such as the 2022 tightening, the 2023 banking stress, and the 2025 tariff discussion, so the minutes describe well which phase of the cycle the sector is in. But once the sector's own trend and two standard indicators are taken into account, the text adds no reliable information about later sector credit quality, and the apparent link comes from one shared slow cycle. With 22 quarters, we cannot tell whether the minutes lead credit quality or whether both respond to the same events.

## RQ3: Text in Bank-Level Models

H3 is not supported. The text features did not lower forecast errors or improve rankings in the test quarters. Because every bank receives the same values in a quarter, a bank-level model cannot separate the text from all other conditions of that quarter, and 15 training quarters are too few to learn a stable relationship.

## What We Learned From the Baseline

The main lesson of this project is that persistence is a strong benchmark when most banks barely change. Complex models did not consistently beat it for three reasons: the target is mostly noise around zero with a small, predictable mean reversion; squared-error training makes models move every forecast toward the average change, which costs accuracy on the stable majority; and the large deteriorations that analysts care about are not visible in the features. We also learned that the evaluation measure must match the decision. Forecast accuracy and ranking ability point in different directions: the regression models that were closest to persistence in RMSE were worse than random at ranking banks for review, while a simple classifier for the event of interest was useful.

# Recommendations

We recommend that credit-risk analysts:

1. Use persistence as the default forecast and as the benchmark for any model, and train models on the loss that matches the purpose: absolute error for typical-bank forecasts.
2. Build watchlists with a classifier for substantial deterioration, or at least by sorting on the current ratio, and judge them with precision and recall at the number of banks the team can actually review, not with MAE or RMSE.
3. Set warning thresholds by size group, because a one-point rise is routine for a $50 million bank but rare for a large bank.
4. Review multivariate outliers by hand: specialized institutions, recent mergers, and banks with credit problems had about three times the next-quarter change of other banks.
5. Read FOMC minutes as context about the policy environment rather than as a model input, and revisit text features only when a longer history or bank-specific text becomes available.

To make this repeatable, one script reruns the whole analysis in dependency order after a new FDIC release or new minutes are added, and an interactive dashboard built from the same outputs shows each quarter's watchlist with the banks' supporting indicators and the sentences from the minutes behind the text measures.

# Limitations

Our study has several limitations. The period is short: 22 text quarters cover roughly one credit cycle after the pandemic, and the quarter-level forecasts rest on 5 to 11 predictions each. The text is the same for every bank. The dictionary check rests on 20 sentences per list labeled by an AI assistant, the independent review by two team members was not completed in time for this report, and FinBERT's labels are unvalidated. Our FDIC and FRED data are the versions available in December 2026, not those that existed at each past prediction point, so they may include later revisions; real GDP in particular is revised after its first release. We forecast only one quarter ahead and only point values. We did not add bank-specific text such as annual reports, management discussion, or enforcement actions, which would give the bank-level variation that the minutes lack. SEC filings exist mainly for banks with publicly traded holding companies, must be matched to FDIC certificate numbers through the holding-company structure, and are published once a year, and enforcement actions concern few banks each year; we judged this beyond the scope of the course, and it is the most promising extension. Finally, our analysis describes associations in public data and cannot identify why credit quality changes.

# Conclusion

This project asked whether bank financial data and FOMC minutes help credit-risk analysts forecast bank credit quality and decide which banks to watch. For RQ1, persistence was the best forecast for the typical bank: models trained on squared error lost to it in every held-out quarter, and only boosting trained on absolute error beat it, by 1.2%. Banks likely to deteriorate can be ranked better than at random, best by a classifier trained for that event, though sorting by the current ratio did nearly as well. For RQ2, FOMC language tracks the policy cycle and events such as the 2023 banking stress, but it adds no reliable information about later sector credit quality beyond the sector's trend and standard macroeconomic indicators. For RQ3, text features did not improve bank-level forecasts or rankings. Analysts should keep persistence as the benchmark, build watchlists with models and measures designed for ranking, and read the minutes as context.

# Contributions and Use of AI Tools

*Original team contributions.* The research questions, the choice of data sources, the target variable, the persistence benchmark, and the paired comparison of models with and without text come from our project proposal and our November 20 report, which all four authors prepared.

*External methods.* We used published methods without changing them: ridge and lasso regression, random forests, gradient boosting, KNN and iterative imputation, Isolation Forest, LOF, TF-IDF, and the other scikit-learn tools cited in this report (Pedregosa et al., 2011), and the pretrained FinBERT model (Araci, 2019; ProsusAI, n.d.).

*AI-assisted implementation.* Rui Zhang used Claude (Anthropic), an AI assistant, to download the data, write and run the Python code, produce the figures and tables, and draft the text of both the December 5 draft and this final report. Claude also labeled the 60 sentences of the first dictionary check, and for this final report it carried out the additional analyses requested in the instructor's feedback and prepared the packets for the human review. No team member has checked the 60 AI labels, and because Claude also helped write the word lists, they are not an independent check. Choices made in this process, such as the 60-day prediction point, the matching rules, the model settings, and the definition of substantial deterioration, are described in the method sections so that readers can judge them. For the final submission, Shiyue Qiu used Claude to add the foundational exploratory analysis, the threshold, calibration, and drift checks, the rolling backtest and subgroup comparison, the pipeline diagrams and refresh script, the scoring script for the human review, automated tests, and the interactive dashboard, and to revise this report. All numbers in this report come from the code in our project folder.

{{PB}}

# References

::: refs
Araci, D. (2019). *FinBERT: Financial sentiment analysis with pre-trained language models* (arXiv:1908.10063). arXiv. https://doi.org/10.48550/arXiv.1908.10063

Board of Governors of the Federal Reserve System. (n.d.). *Meeting calendars, statements, and minutes (2021–2027)*. Retrieved December 5, 2026, from https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm

Board of Governors of the Federal Reserve System. (2023, April 12). *Minutes of the Federal Open Market Committee, March 21–22, 2023*. https://www.federalreserve.gov/monetarypolicy/fomcminutes20230322.htm

Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32. https://doi.org/10.1023/A:1010933404324

Breunig, M. M., Kriegel, H.-P., Ng, R. T., & Sander, J. (2000). LOF: Identifying density-based local outliers. In *Proceedings of the 2000 ACM SIGMOD International Conference on Management of Data* (pp. 93–104). Association for Computing Machinery. https://doi.org/10.1145/342009.335388

Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement, 20*(1), 37–46. https://doi.org/10.1177/001316446002000104

Federal Deposit Insurance Corporation. (n.d.-a). *BankFind Suite: API documentation*. https://api.fdic.gov/banks/docs/

Federal Deposit Insurance Corporation. (n.d.-b). *Financial API definitions* [YAML schema]. https://api.fdic.gov/banks/docs/risview_properties.yaml

Federal Deposit Insurance Corporation. (2026a). *Quarterly banking profile: Second quarter 2026*. https://www.fdic.gov/quarterly-banking-profile/quarterly-banking-profile-second-quarter-2026.pdf

Federal Deposit Insurance Corporation. (2026b, April 2). *Consolidated reports of condition and income for first quarter 2026* (FIL-10-2026). https://fdic.gov/news/financial-institution-letters/2026/consolidated-reports-condition-and-income-first-quarter

Federal Reserve Bank of St. Louis. (n.d.). *FRED, Federal Reserve Economic Data*. Retrieved December 11, 2026, from https://fred.stlouisfed.org/

Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics, 29*(5), 1189–1232. https://doi.org/10.1214/aos/1013203451

Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics, 12*(1), 55–67. https://doi.org/10.1080/00401706.1970.10488634

Hu, W., Shao, C., & Zhang, W. (2025). Predicting U.S. bank failures and stress testing with machine learning algorithms. *Finance Research Letters, 75*, Article 106802. https://doi.org/10.1016/j.frl.2025.106802

Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation forest. In *2008 Eighth IEEE International Conference on Data Mining* (pp. 413–422). IEEE. https://doi.org/10.1109/ICDM.2008.17

Loughran, T., & McDonald, B. (2011). When is a liability not a liability? Textual analysis, dictionaries, and 10-Ks. *The Journal of Finance, 66*(1), 35–65. https://doi.org/10.1111/j.1540-6261.2010.01625.x

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830. https://www.jmlr.org/papers/v12/pedregosa11a.html

ProsusAI. (n.d.). *ProsusAI/finbert* [Model card]. Hugging Face. Retrieved December 5, 2026, from https://huggingface.co/ProsusAI/finbert

Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *Journal of the Royal Statistical Society: Series B (Methodological), 58*(1), 267–288. https://doi.org/10.1111/j.2517-6161.1996.tb02080.x

Troyanskaya, O., Cantor, M., Sherlock, G., Brown, P., Hastie, T., Tibshirani, R., Botstein, D., & Altman, R. B. (2001). Missing value estimation methods for DNA microarrays. *Bioinformatics, 17*(6), 520–525. https://doi.org/10.1093/bioinformatics/17.6.520

Tukey, J. W. (1977). *Exploratory data analysis*. Addison-Wesley.

van Buuren, S., & Groothuis-Oudshoorn, K. (2011). mice: Multivariate imputation by chained equations in R. *Journal of Statistical Software, 45*(3), 1–67. https://doi.org/10.18637/jss.v045.i03
:::

{{PB}}

# Appendix A {.appendix}

::: apptitle
**Data Acquisition Code**
:::

The function below, from our helper module bank_text_tools.py, downloads one FDIC report date in pages of 10,000 records and stops with an error if the number of rows received differs from the total that the API reports. The script step1_download.py calls it for all 23 report dates, step1b_download_macro.py downloads the five FRED series, and the notebook final_project_walkthrough.ipynb imports our helper functions and shows each step.

{{APPENDIX_A_CODE}}

{{PB}}

# Appendix B {.appendix}

::: apptitle
**Response to Instructor Feedback**
:::

::: tbl
**Table B1**

*Feedback on the December 5 Draft and Where This Report Addresses It*

{{TABLE:tB}}
:::

::: tbl
**Table B2**

*Feedback on the November 20 Report and Where This Report Addresses It*

{{TABLE:tB2}}
:::

::: tbl
**Table B3**

*Feedback on the Project Proposal and Where This Report Addresses It*

{{TABLE:tB3}}
:::

{{PB}}

# Appendix C {.appendix}

::: apptitle
**Dictionaries, Matching Rules, and the First Label Check**
:::

{{APPENDIX_C_LISTS}}

::: {.tbl .keep}
**Table C1**

*Labels of the 60 Sampled Sentences and Precision of Each Dictionary*

{{TABLE:tC}}

*Note.* Labels were assigned by Claude, an AI assistant, and have not been checked by a team member. Sentences were drawn from training-period matches (2021 Q1–2024 Q3), 20 per dictionary, before the rules were applied (random seed 6630). Removed by rules: sentences in which the rules removed every match; all were false matches. Precision is the share of real matches among the sentences that the rules keep; the intervals are Wilson score intervals. The last column counts the one borderline label in a list the other way.
:::

{{PB}}

# Appendix D {.appendix}

::: apptitle
**Supplementary Tables**
:::

::: {.tbl .keep}
**Table D1**

*Data-Quality Flags and Where They Concentrate, 2021 Q1–2026 Q2*

{{TABLE:t4}}

*Note.* "Every quarter" counts institutions flagged in every quarter in which they report. NC = noninsured nondeposit commercial bank or trust company; OI = insured U.S. branch of a foreign bank.
:::

::: {.tbl .keep}
**Table D2**

*Model Settings Searched and Chosen on the 2025 Validation Year*

{{TABLE:tSearch}}

*Note.* All models predict the change in the ratio from the 12 financial features. Ridge and lasso use features limited to their 0.5th–99.5th training percentiles, median imputation with missing-value indicators, and standardization. Boosting uses a learning rate of 0.05 with early stopping.
:::

::: {.tbl .keep}
**Table D3**

*Alternative Definitions of Substantial Deterioration, Test Quarters 2026 Q1–Q3*

{{TABLE:tThr}}

*Note.* Classifier refitted on training and validation pairs for each definition. For the 0.5 pp definition its precision at 100 is 25.3% here and 26.7% in Table 9; the run behind Table 9 used a different scikit-learn version. Standard deviations of the quarterly change by size group come from the training period. AP = average precision.
:::

::: {.tbl .keep}
**Table D4**

*Rolling Backtest by Period, 2022 Q2–2026 Q3*

{{TABLE:tBack}}

*Note.* Regression: boosting trained on absolute error. Classifier: boosting classifier for a rise of 0.5 pp or more. Values are averages over the quarters in each period.
:::

{{PB}}

# Appendix E {.appendix}

::: apptitle
**Foundational Exploratory Analysis**
:::

::: fig
**Figure E1**

*Distributions of the Target and the Numerical Features, 2021 Q1–2026 Q2*

![](FIGDIR/fig_eda_numeric_distributions.svg){width=100%}

*Note.* Each panel gives the skewness, share of zeros, and share missing. ROA and all growth rates have extreme tails (skewness above 49), so we use medians, rank correlations, and robust outlier rules throughout.
:::

::: fig
**Figure E2**

*Categorical Variables: Bank-Quarters, Median Ratio, Share of Zero Ratios, and Share of Sharp Rises*

![](FIGDIR/fig_eda_categorical.svg){width=78%}

*Note.* Asset-size group, FDIC specialization group, charter class, and community-bank status. Associations, measured on training pairs, with a rise of 0.5 pp or more are weak (Cramér's V at most 0.074, for size), and differences in the ratio between categories explain under 1% of its rank variance (Kruskal–Wallis ε² ≤ 0.009).
:::

::: fig
**Figure E3**

*Pearson and Spearman Correlations Between Features, Training Pairs*

![](FIGDIR/fig_eda_correlation.svg){width=78%}

*Note.* Asset and deposit growth are strongly related by rank (Spearman 0.81) but hardly at all linearly, because a few extreme growth rates dominate Pearson's coefficient. With the next change, the current ratio has the strongest rank correlation (−0.30).
:::

::: fig
**Figure E4**

*Share Missing by Variable and Quarter (Left) and Combinations of Missing Features in the Modeling Pairs (Right)*

![](FIGDIR/fig_eda_missing_patterns.svg){width=78%}

*Note.* 85.0% of pairs are complete; 9.7% lack only volatility and 4.9% lack all features built from the previous quarter. These gaps sit almost entirely in the first quarters of the data window, so they reflect the window, not the condition of the bank.
:::

::: fig
**Figure E5**

*Four Multivariate Outlier Methods Compared, 4,224 Banks in 2026 Q2*

![](FIGDIR/fig_eda_outlier_methods.svg){width=78%}

*Note.* Isolation Forest, LOF, and distance to the 10th nearest neighbor each flag 2% of banks (85); DBSCAN flags the 43 banks outside its dense region (minimum 22 neighbors, radius set at the 98th percentile of the distance to the 22nd neighbor). 35 banks are flagged by all four. Banks flagged by two or more methods moved 0.82 points in the next quarter on average, against 0.28 for the others.
:::

::: fig
**Figure E6**

*When Each Input Becomes Public Relative to the Prediction Point*

![](FIGDIR/fig_prediction_timeline.svg){width=78%}

*Note.* Every minutes document used for quarter *t* was released before the end of quarter *t*, at least 61 days before the prediction point. The 41 documents released after a quarter's end but before its prediction point are assigned to the quarter in which they were released, so they are used one quarter later.
:::

::: fig
**Figure E7**

*Relevance of Each Feature for the Next-Quarter Change, Training Pairs Only*

![](FIGDIR/fig7_feature_relevance.svg){width=100%}

*Note.* Dark bars: Spearman correlation with the next-quarter change. Light bars: correlation with the part of that change not explained by the current ratio. Credit-history features dominate; profitability, capital, and growth add almost nothing beyond the current ratio. The text measures take only 15 distinct values in the training period.
:::

::: fig
**Figure E8**

*Spearman Correlation Between Text Measures and Later Changes in the Sector Noncurrent Ratio, by Bank Size and Lag*

![](FIGDIR/fig6_lag_correlations.svg){width=78%}

*Note.* Each cell is the rank correlation between a text measure in quarter *t* and the change in the group's sector ratio from *t* to *t* + *k* (19 to 22 quarters). An asterisk marks a rotation-test *p* value below .05. Size differences rest mainly on 2025–2026, when uncertainty language peaked and the ratios of small and mid-size banks rose while those of large banks fell.
:::
