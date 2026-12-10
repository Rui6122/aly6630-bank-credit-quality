::: titlepage
**Bank Financial Health, FOMC Minutes, and Next-Quarter Credit Asset Quality: Exploratory and Targeted Analyses**

Shiyue Qiu, Minh Tung Nguyen, Mehak Agrawal, and Rui Zhang

College of Professional Studies, Northeastern University

ALY 6630

Edwin, Vivian Clements

December 5, 2026
:::

{{PB}}

# Abstract

::: noindent
Credit-risk analysts need to know which banks' loan quality is likely to worsen. We ask whether Federal Open Market Committee (FOMC) minutes add information to bank financial data when forecasting a bank's noncurrent loan ratio one quarter ahead. We used Federal Deposit Insurance Corporation (FDIC) data for 2021 Q1 to 2026 Q3 (107,268 bank-quarter records) and the outlook section of all 44 FOMC minutes released from January 2021 to June 2026. We measured the text with keyword dictionaries that handle negation and price context, sentence-level FinBERT sentiment, and a TF-IDF score fitted on training quarters only. The target is highly skewed: 13.7% of bank-quarters have no noncurrent loans, the median is 0.34%, and small banks show both more zeros and larger swings. Zero loan denominators and missing equity or ROE are concentrated in trust companies, foreign-bank branches, and a small group of other institutions. The text measures follow the policy cycle closely; for example, credit-constraint language appears almost only after the March 2023 banking stress. However, the 22 quarterly text observations move with sector credit quality as one slow cycle, and the relationship disappears when quarter-to-quarter changes are used. In forecasting, persistence (next ratio equals current ratio) had the lowest mean absolute error in all seven held-out quarters; random forests lowered root mean squared error slightly, and adding text helped in 2025 but hurt in all three 2026 test quarters. A bank's own credit history is the useful signal, and FOMC text is better used as context.
:::

*Keywords:* credit asset quality, noncurrent loans, FDIC, FOMC minutes, text analysis, FinBERT, TF-IDF, random forest

{{PB}}

::: papertitle
**Bank Financial Health, FOMC Minutes, and Next-Quarter Credit Asset Quality: Exploratory and Targeted Analyses**
:::

# Introduction

When a bank's borrowers stop paying, their loans first become past due and then noncurrent, which means at least 90 days past due or no longer accruing interest (Federal Deposit Insurance Corporation [FDIC], 2026a). The noncurrent loan ratio, noncurrent loans divided by total loans, is one of the first numbers a credit-risk analyst checks when reviewing a bank. Every FDIC-insured institution reports it each quarter, so it can be compared across thousands of banks, and a reliable forecast of next quarter's ratio could help analysts decide which banks to review first.

Bank balance sheets show what has already happened. The FOMC minutes, released about three weeks after each policy meeting, describe how policymakers see the economy, including uncertainty, signs of weakening, and conditions in credit markets (Board of Governors of the Federal Reserve System, n.d.). If that discussion contains information about where loan quality is heading, it might add something that balance sheets do not yet show. Prior work has used machine learning to predict U.S. bank failures (Hu et al., 2025). Our question is narrower: for a continuous measure of credit quality, does adding quantified FOMC text reduce forecast error compared with an otherwise identical model that uses financial data alone?

Our November 20 report described the data and the planned analyses. This draft replaces those plans with completed work. Following the instructor's feedback, we now (a) use all 44 minutes released during the study period instead of a four-document pilot, (b) analyze the distribution of the target and the data-quality problems in detail, (c) add bank features that describe credit history, profitability, and growth, (d) measure the text with two methods beyond keyword counts, (e) define a realistic prediction point, and (f) treat the text data as 22 quarterly observations rather than 100,000 bank records. Appendix B maps each feedback point to the section that addresses it.

## Audience and Stakeholder Questions

Our audience is credit-risk analysts who monitor many banks and must decide each quarter which institutions deserve a closer review. Their decisions are practical: which banks to put on a watchlist, which warning signs to trust, and which data are worth the cost of collecting. They would ask three questions, which are our research questions (RQs).

::: qlist
**RQ1.** Can a bank's own financial data forecast next quarter's noncurrent loan ratio more accurately than simply assuming that the ratio will not change? This assumption, called persistence, costs nothing; if a model cannot beat it, a watchlist based on current ratios is enough.

**RQ2.** How does FOMC discussion of uncertainty, economic weakening, and credit constraints change across quarters, and does it line up with later changes in sector credit quality for smaller and larger banks? If it does, analysts could read the minutes as an early-warning signal.

**RQ3.** Does adding FOMC text measures to a forecasting model reduce errors compared with the same model without text? If not, collecting and processing text is not worth the cost for this purpose.
:::

RQ2 provides an interpretable text analysis even if RQ3 finds no forecasting gain.

## Methods in Brief

All analyses were done in Python with pandas and scikit-learn (Pedregosa et al., 2011). We first describe the target, the data-quality problems, and the sector trends by bank size. We then measure the FOMC text in three ways: keyword dictionaries with negation and context rules, sentence-level sentiment from the pretrained FinBERT model (Araci, 2019; ProsusAI, n.d.), and a TF-IDF language score. Because the text has only one value per quarter, we study its link to credit quality at the quarter level, using rank correlations and a permutation test that respects the time order. Feature relevance is measured on training data only. Finally, we compare persistence with random forests (Breiman, 2001) with and without text, using chronological training (outcomes 2021 Q2–2024 Q4), validation (2025), and test (2026 Q1–Q3) periods.

## Hypotheses

Our November report stated in advance which results would answer each question. We restate those criteria here as hypotheses so that each can be checked against the figures and tables that follow.

::: qlist
**H1.** A random forest using bank financial data will have a lower mean absolute error (MAE) and a lower root mean squared error (RMSE) than persistence in each 2026 test quarter.

**H2.** FOMC text intensity will move together with later sector credit quality: quarters with more uncertainty, weakening, and credit-constraint language will be followed by rising sector noncurrent ratios.

**H3.** Adding the text measures to the financial random forest will lower forecast errors consistently across the 2026 test quarters and the bank-size groups.
:::

The November report also stated what a failed hypothesis would mean: if the forest does not beat persistence, the simpler rule is the better tool, and if the gain from text is small or appears in only one quarter, the cost of collecting text is not justified. That report did not state an expectation about differences between bank sizes, so we treat those comparisons as exploratory. When it was written, the test period was 2026 Q1–Q2; 2026 Q3 has since been published and is included.

# Data

## FDIC BankFind Financial Data

The bank data come from the FDIC BankFind Suite financial API, which provides quarterly Call Report data for each institution (FDIC, n.d.-a). On December 5, 2026, we downloaded all records for the 23 report dates from March 31, 2021 to September 30, 2026, keeping 21 fields (Table 1). The download function in Appendix A requests one report date at a time in pages of 10,000 records and stops with an error if the number of rows received differs from the total that the API reports, so a page cannot be lost without notice. Each record is identified by the FDIC certificate number (CERT) and the report date (REPDTE), and no key is duplicated.

The 22 quarters from 2021 Q1 to 2026 Q2 contain 102,984 records from 5,102 institutions. This is one record more than the October 22 snapshot used in our earlier report, a late addition in the first half of 2026, which shows that FDIC data can change after they are first published. The third quarter of 2026, which had not been published when we wrote the earlier report, adds 4,284 records and gives us one more out-of-sample quarter.

The target variable is NCLNLSR, which FDIC defines as noncurrent loans and leases (NCLNLS) divided by adjusted total loans and leases (LNLSGRJ), multiplied by 100 (FDIC, n.d.-b). Values are percentages, so 1.5 means 1.5%. We recomputed the ratio from its two parts, and it matched NCLNLSR for every record with positive loans (the largest difference was 4 × 10^−15^).

::: {.tbl .keep}
**Table 1**

*Data Sources and Samples*

{{TABLE:t1}}
:::

## FOMC Minutes

The text data are the minutes of FOMC meetings published on the Federal Reserve Board's website (Board of Governors of the Federal Reserve System, n.d.). We kept every set of minutes released between January 1, 2021 and June 30, 2026: 44 documents, from the minutes of the December 2020 meeting (released January 6, 2021) to those of the April 2026 meeting (released May 20, 2026). Appendix D lists all of them. Each page was saved together with a SHA-256 checksum, so the exact text we analyzed can be verified later.

From each document we extracted the section that starts with the heading "Participants' Views on Current Conditions and the Economic Outlook" and ends before "Committee Policy Actions." In this section participants discuss the economy, financial conditions, and risks; the rest of the minutes covers staff reports, market operations, and the policy decision. Five documents from 2021 use the slightly different heading "Participants' Views on Current Economic Conditions and the Economic Outlook," so the extraction rule accepts both versions. The section was found in all 44 documents. Together the sections contain about 94,800 words and 3,223 sentences, with a median of about 2,150 words per document (range 1,510 to 3,132).

Each document is assigned to the calendar quarter in which it was released, not the quarter in which the meeting took place, so that a quarter's text measures use only documents that were public by the end of that quarter. Most quarters contain two documents; 2025 Q4 contains three and 2026 Q1 contains one, simply because of how the release dates fell. This gives 22 quarterly text observations, from 2021 Q1 to 2026 Q2.

# Data Cleaning

We cleaned the data in the following steps. The code for each step is in our project folder, and Appendix A shows the download and extraction functions.

1. *Selecting relevant columns.* The API offers several hundred fields. We kept 21: identifiers (certificate number, report date, name, state, charter class, specialization group, and community-bank flag), size (total assets, deposits, and total and adjusted loans), credit quality (noncurrent loans and their ratio, loans 90 days or more past due, nonaccrual loans, and the net charge-off rate), capital (total equity), and profitability (ROA, ROE, and net income).
2. *Renaming columns and converting types.* NCLNLSR was renamed ncl_ratio. The report date arrives as text such as "20240331"; we converted it to a date and derived the calendar quarter and a running quarter number, which we use to check whether two reports are consecutive. The community-bank flag was converted from text to a number.
3. *Setting undefined ratios to missing.* When a bank reports zero loans, the ratio is undefined, but the API still shows it as 0. We set it to missing in these 2,004 records. This step matters: before it, a bank switching between zero and positive loans produced artificial jumps, and the skewness of the quarterly change was −5.1; after it, the skewness is +4.25, which means that large increases are more common than large decreases.
4. *Creating new features.* For each bank we built features that use only the current and earlier quarters: the change in the ratio since the previous quarter; its volatility (standard deviation over the last four consecutive quarters); the number of consecutive quarters in which it rose (worsening streak); quarterly growth in assets, deposits, and loans, in percent; equity, loans, and deposits as percentages of assets; the logarithm of assets; and ROA. Changes and growth rates are computed only between back-to-back quarters, so a bank with a missing quarter does not receive a misleading two-quarter change. We also assigned each record to the five asset-size groups used in the FDIC Quarterly Banking Profile (FDIC, 2026a): under $100 million, $100 million to $1 billion, $1–10 billion, $10–250 billion, and over $250 billion.
5. *Building the outcome and excluding ineligible pairs.* For each bank-quarter we looked up the bank's next report and kept the pair only if that report is exactly one quarter later and both quarters have positive loans. This gives 69,984 training pairs (outcome quarters 2021 Q2–2024 Q4), 17,514 validation pairs (2025), and 12,664 test pairs (2026 Q1–Q3). The training and validation counts are identical to those in our earlier report. The 2026 Q1–Q2 test count is 8,476, one more than before because of the added record, and 2026 Q3 adds 4,188 pairs.
6. *Handling missing values with imputation.* We did not delete banks with missing values. ROE was replaced by ROA because ROE is missing for structural reasons (see the next section). The remaining missing feature values, such as volatility in the first three quarters of the data or of a bank's history, are filled with the training-period median inside the model pipeline, so validation and test data never influence the filled values.
7. *Cleaning the text.* We parsed each HTML page with Beautiful Soup, kept the paragraph text of the article, replaced curly quotes with straight ones and non-breaking spaces with normal spaces, collapsed repeated white space, and removed the section heading. Sentences were split at a period, question mark, or exclamation mark followed by a space and a capital letter, after protecting "U.S." so that it is not treated as the end of a sentence; fragments shorter than three words were dropped.

# Realistic Prediction Point

A forecast is useful only if it relies on information that is available when it is made. Two timing issues need care. First, bank data for a quarter are not public at the quarter end. Banks must submit their Call Report no later than 30 days after the report date, and an institution with more than one foreign office has five additional calendar days (FDIC, 2026b). FDIC then processes and publishes the data, and, as the added record shows, corrections can still appear later. Second, the minutes of a meeting are released about three weeks after it, so the discussion at a meeting held late in a quarter may become public only in the next quarter.

We therefore set the prediction point at 60 days after the quarter end. By then all Call Reports for the quarter are due, even with the five extra days, and FDIC has had close to a month to publish them. The text features for quarter *t* use only the minutes released during quarter *t*. Table 2 shows the resulting timeline for all 22 feature quarters. In every quarter, the last minutes used were released before the quarter end and at least 61 days before the prediction point; the gap is 93 to 105 days in every quarter except 2025 Q4, when the minutes of the December 2025 meeting came out on December 30. Minutes released after the quarter end but before the prediction point, usually two documents, are not used. Using them would be possible in practice, but it would mix text from the following quarter with bank data from the current one.

The target, the ratio at the end of the next quarter, is not known at the prediction point. The outcome quarter ends about one month later, and its Call Reports become public one to two months after that. The forecast therefore gives an analyst roughly two to three months of lead time over the published data.

::: {.tbl .keep}
**Table 2**

*Prediction-Point Timeline by Feature Quarter*

{{TABLE:t2}}

*Note.* Call Report due dates are 30 days after the quarter end (35 days for institutions with more than one foreign office). The prediction point is 60 days after the quarter end. "Later minutes not used" counts minutes released after the quarter end but before the prediction point.
:::

# Exploratory Analysis

This section describes the parts of the data that bear directly on the three questions: the target and its data problems (RQ1 and RQ3), sector trends by bank size (RQ2), the three text measures and their validity (RQ2), and the relevance of each feature (RQ1 and RQ3).

## Distribution of the Target

The noncurrent loan ratio is far from normally distributed (Figure 1, left). Among the 100,980 bank-quarters with positive loans in 2021 Q1–2026 Q2, 13.7% have no noncurrent loans at all. The median is 0.34% but the mean is 0.74%, because a long right tail pulls the mean up: the 90th percentile is 1.82%, the 99th percentile is 6.01%, and the maximum is 61.7%. In total, 1,511 records exceed 5% and 325 exceed 10%, and the skewness is 7.8.

The quarterly change (Figure 1, right; 95,974 changes between back-to-back quarters) is centered near zero, with a median of −0.001 percentage points and a standard deviation of 0.62 points. The ratio fell in 51.0% of bank-quarters, rose in 38.0%, and stayed exactly the same in 11.0%. The tails are uneven: the 1st percentile is −1.57 points but the 99th is +1.87 points, and 1,450 changes exceed 2 points in either direction. Most banks drift slowly, while a few jump sharply, more often upward. Increases tend to come in short runs: in 22.3% of bank-quarters the ratio has risen for one quarter, and in 13.1% it has risen for two or more quarters in a row.

::: fig
**Figure 1**

*Distribution of the Noncurrent Loan Ratio (Left) and Its Quarterly Change (Right), 2021 Q1–2026 Q2*

![](FIGDIR/fig1_target_distribution.svg){width=100%}

*Note.* Left: noncurrent loan ratio for the 100,980 bank-quarters with positive loans; values above 6% are shown at 6%. Right: change from the previous quarter for 95,974 back-to-back pairs, clipped at ±2 percentage points for display. The statistics printed in the panels use the unclipped data.
:::

Bank size changes this picture (Table 3). Among banks under $100 million in assets, 29.6% of bank-quarters have no noncurrent loans, compared with 2–4% of banks above $1 billion. Larger banks have higher medians (0.53% for $10–250 billion and 0.78% for over $250 billion, against 0.31% for banks under $1 billion) but much narrower spreads. The standard deviation of the quarterly change falls from 1.02 points for the smallest banks to 0.13 points for the largest, and the range between the 1st and 99th percentiles shrinks from −3.02 to +3.09 points to −0.43 to +0.54 points. A small bank has few loans, so a single problem loan moves its ratio a lot. Two consequences follow for analysts. A rise of one percentage point is routine for a $50 million bank but very unusual for a large bank, so warning thresholds should depend on size. And any measure of forecast error will be dominated by small banks.

::: {.tbl .keep}
**Table 3**

*Noncurrent Loan Ratio and Its Quarterly Change by Asset-Size Group, 2021 Q1–2026 Q2*

{{TABLE:t3}}

*Note.* Ratio statistics use bank-quarters with positive loans. Change statistics use changes between back-to-back quarters, in percentage points (pp). Size groups follow the FDIC Quarterly Banking Profile and use each bank's assets in the same quarter.
:::

## Data-Quality Problems and Where They Concentrate

Our earlier report counted 2,004 records with zero loan denominators, 211 with negative equity, and many with missing profitability values but did not explain them. Table 4 and Figure 2 show that each problem is concentrated in particular kinds of institutions or periods.

*Zero loan denominators* (2,004 records) come from only 130 institutions, and 99 of them report zero loans in every quarter in which they appear. Sixty-three of the 130 have charter class NC (noninsured nondeposit commercial banks or trust companies), and 1,647 of the records (82%) fall in FDIC's "other specialized under $1 billion" group. The rate is 7.8% of bank-quarters among banks under $100 million and below 1% in every larger group, and the count is stable at 85–97 per quarter. These are trust and other specialized institutions that do not lend, not banks in distress. They have no loan book to forecast, so we excluded them from the target and its change but kept them in the record counts.

*Missing equity* (374 records) comes from 17 institutions, each missing in every quarter: 9 insured U.S. branches of foreign banks (charter class OI) and 8 class NC institutions. The equity field is simply never reported for them. These institutions are mostly large: 284 of the 374 records come from institutions with more than $1 billion in assets, and the missing-equity rate is highest in the $10–250 billion group (3.3%).

*Missing ROE* (518 records, 38 institutions) has two sources. Of the 518 records, 374 belong to the 17 institutions without equity. The remaining 144 records come from 21 institutions, and 127 of them have negative equity. FDIC's field definitions state that ROE is shown as NA when retained earnings are negative (FDIC, n.d.-b). Missing ROE is therefore determined by definitions, not missing at random, and imputing it would invent values. We use ROA, which is available for these banks, as the profitability measure.

*Negative equity* (211 records, 42 institutions) is a 2022–2025 phenomenon: there were no cases before 2022 Q2, a peak of 33 records in 2022 Q3, and then a decline to one or two per quarter in 2025 Q3–2026 Q2 (Figure 2). No institution has negative equity in every quarter, and the 10 most affected institutions account for 58% of the records. These banks do not look like failing lenders: their median ROA is 0.41% and their median noncurrent ratio is 0.27%, below the all-bank median of 0.34%. One possible explanation is the rise in interest rates in 2022, which lowered the market value of the securities that banks hold and can reduce their reported equity, but our fields cannot confirm this. We kept these records and recommend treating negative equity as a separate flag rather than as a sign of credit distress.

*Negative ROA* (5,103 records, 1,050 institutions) is common and widely spread; the 10 most affected institutions account for only 4% of the records. It is most frequent among the smallest banks (12.9% of bank-quarters under $100 million, compared with 2–4% in larger groups) and varies over time, from 150 records in 2021 Q4 to 321 in 2024 Q1. These are genuine losses, so we kept them.

::: {.tbl .keep}
**Table 4**

*Data-Quality Flags and Where They Concentrate, 2021 Q1–2026 Q2*

{{TABLE:t4}}

*Note.* "Every quarter" counts institutions flagged in every quarter in which they report. NC = noninsured nondeposit commercial bank or trust company; OI = insured U.S. branch of a foreign bank.
:::

::: fig
**Figure 2**

*Data-Quality Flags by Quarter, 2021 Q1–2026 Q2*

![](FIGDIR/fig2_data_quality_by_quarter.svg){width=100%}

*Note.* Number of bank-quarter records with each flag. Missing equity is constant at 17 records per quarter, one for each of the same 17 institutions.
:::

## Sector Credit Quality by Bank Size

For the quarter-level analysis we need a sector measure. For each quarter and group, we divided total noncurrent loans by total loans, so the sector ratio is weighted by loan size (Figure 3). To keep enough banks in each group, we merged the five FDIC size groups into three: under $1 billion (3,247 institutions in 2026 Q2), $1–10 billion (902), and over $10 billion (165).

The all-bank ratio fell from 1.14% in 2021 Q1 to a low of 0.72% in 2022 Q3, rose to 0.98% in 2024 Q4 and 2025 Q1, and has stayed between 0.93% and 0.98% since. Because large banks hold most loans, the all-bank line almost coincides with the over-$10 billion line. Until 2024 the three groups moved together, and the largest banks had the highest ratio in every quarter up to 2026 Q2. Since 2025 the groups have diverged. The ratio of banks under $1 billion rose from 0.67% in 2024 Q4 to 0.90% in 2026 Q3 and that of $1–10 billion banks from 0.75% to 1.04%, while the over-$10 billion group fell from 1.04% to 0.92%. In 2026 Q3 the $1–10 billion group's ratio exceeded the large-bank ratio for the first time in our period.

Group ratios can be driven by very few banks. The 2026 Q3 jump of the $1–10 billion group, from 0.88% to 1.04%, came mostly from one institution, which accounted for about 70% of the increase in noncurrent loans among the 886 banks that were in the group in both quarters. Five institutions accounted for 81%, and only 437 of the 886 banks had any increase. For analysts, this means that the all-bank ratio hides diverging trends by size, and that a change in a group ratio should be checked at the bank level before it is read as a broad trend.

::: fig
**Figure 3**

*Sector Noncurrent Loan Ratio by Bank Size, 2021 Q1–2026 Q3*

![](FIGDIR/fig3_sector_ratio_by_size.svg){width=100%}

*Note.* Total noncurrent loans divided by total loans, in percent, for all banks and three asset-size groups. Groups use each bank's assets in the same quarter.
:::

## FOMC Text Measures

### Three Ways to Measure the Text

*Dictionaries.* We counted words from three short lists (Appendix C): uncertainty (8 terms, such as *uncertain* and *unpredictable*), economic weakening (27 terms, such as *slowing*, *decline*, and *deteriorate*), and credit constraint, which counts sentences that contain both a credit word (*credit*, *lending*, *loan*, or *loans*) and a tightness word (such as *tight*, *tightened*, *restrictive*, or *constrained*). Counts are expressed per 1,000 words of the outlook section. Two rules remove matches that do not mean what we intend. A match is ignored if a negation word, such as *not*, *no*, *less*, or *eased*, appears within the three preceding words. A weakening word is also ignored if it appears within four words of *inflation*, *price*, or *prices*, because a phrase like "inflation slowed" describes prices, not economic weakness. The general approach follows finance research showing that general-purpose word lists misread financial text (Loughran & McDonald, 2011); the lists and rules themselves are ours.

*FinBERT.* We applied FinBERT, a BERT language model further trained on financial text to classify sentiment (Araci, 2019; ProsusAI, n.d.), to each of the 3,223 sentences without any retraining. Each sentence receives the label with the highest probability: positive, negative, or neutral. The quarterly measure is the share of sentences labeled negative. Unlike a dictionary, FinBERT reads each word in the context of the whole sentence.

*TF-IDF.* We combined the sections released in each quarter into one document and computed TF-IDF weights for single words and two-word phrases, after removing English stop words and keeping terms that appear in at least two documents and in no more than 90% of them. The vocabulary and the weights were fitted on the 15 training quarters only (2021 Q1–2024 Q3), giving 5,323 terms, and then applied to all 22 quarters. To avoid feeding thousands of word columns into a model, we reduced the TF-IDF matrix to two components with truncated singular value decomposition, also fitted on the training quarters. The first component hardly changes across quarters (0.4% of the variation), while the second explains 21% of the variation across training quarters. The second component separates accommodation and pandemic language (*asset purchases*, *accommodative*, *vaccinations*, *recovery*, *maximum employment*) from tightening and banking language (*restrictive*, *tightening*, *banking sector*, *credit conditions*, *tighter*). We reversed its sign and call it the TF-IDF tightening score, so higher values mean more tightening language.

### What the Text Shows

Figure 4 shows the three dictionary measures and the FinBERT measure, and Table 5 summarizes the dictionary matches. The measures follow the policy cycle and specific events:

- Credit-constraint language is almost absent except in 2023 Q2–Q4, with 18, 13, and 11 sentences (3.68, 3.21, and 2.48 per 1,000 words). These quarters follow the March 2023 meeting, whose minutes report an update on developments in the banking sector, including those at Silicon Valley Bank, Signature Bank, and Credit Suisse (Board of Governors of the Federal Reserve System, 2023). This is the clearest link between the text and bank credit conditions in our data.
- Weakening language, after the two rules, rose from 1.3–3.6 per 1,000 words in 2021 to an average of 5.6 from 2022 Q3 onward (range 3.4–7.5), as monetary policy tightened.
- Uncertainty language peaked in 2025 Q2 and Q3 (6.89 and 5.07 per 1,000 words, against 0.89–4.09 before 2025). In those two quarters the word "tariff" (with its plural) appears 34 and 48 times in the outlook sections; it never appears in the training quarters.
- The FinBERT negative share was highest in 2022 Q3 (0.56) and 2023 Q1 (0.57) and lowest in 2024 Q2 (0.37).

The automated checks show how much the rules matter (Table 5). Only 1 of the 253 uncertainty matches was negated, so that list works almost unchanged. For weakening, 74 of 519 matches (14%) were removed: 72 because they referred to prices and 4 because they were negated, with 2 matches meeting both rules. The removals cluster in periods when inflation was falling; in 2023 Q4, for example, 11 of 26 weakening matches were removed. Without the price rule, the weakening measure would partly track good news about inflation.

::: fig
**Figure 4**

*FOMC Text Measures by Release Quarter, 2021 Q1–2026 Q2*

![](FIGDIR/fig4_text_measures.svg){width=100%}

*Note.* Dictionary measures are counts per 1,000 words of the outlook sections released in each quarter; the dashed line shows the weakening count before the negation and price-context rules. FinBERT: share of sentences labeled negative. Grey shading marks text quarters whose outcomes fall in the validation year (2025), and green shading marks those whose outcomes fall in the test period (2026 Q1–Q3).
:::

::: {.tbl .keep}
**Table 5**

*Dictionary Matches and the Effect of the Negation and Price-Context Rules, 2021 Q1–2026 Q2*

{{TABLE:t5}}

*Note.* Two weakening matches met both rules, so 74 matches were removed in total. The credit-constraint measure counts sentences, not words, and the rules are not applied to it. The review pool is the set of training-period sentences (2021 Q1–2024 Q3) with at least one match, from which the review sample was drawn.
:::

The TF-IDF results are the easiest to interpret. Table 6 lists the six most distinctive terms in each quarter, and they read like a timeline of the period: vaccinations (2021 Q2), Omicron (2022 Q1), Russia's invasion of Ukraine and lockdowns in China (2022 Q2), firming and tightening (2022 Q3), the banking sector and credit conditions (2023 Q2), stablecoins (2025 Q3), and conflict, energy, and oil (2026 Q2). The tightening score (Figure 5) rose steeply during 2022, peaked in 2023 Q3, and has eased since. The all-bank noncurrent ratio bottomed in 2022 Q3 and rose from the second half of 2023, roughly a year behind the tightening language; the lag analysis below tests this pattern.

::: {.tbl .keep}
**Table 6**

*Most Distinctive TF-IDF Terms by Release Quarter*

{{TABLE:t6}}

*Note.* Terms with the highest TF-IDF weight in each quarter's combined outlook sections. The vocabulary was fitted on 2021 Q1–2024 Q3 only, so words that became common later, such as "tariff," cannot appear.
:::

::: fig
**Figure 5**

*TF-IDF Tightening Score and the All-Bank Noncurrent Ratio, 2021 Q1–2026 Q2*

![](FIGDIR/fig5_tfidf_regime_vs_sector.svg){width=100%}

*Note.* Both series are standardized (z-scores) over the 22 quarters. The tightening score is the second TF-IDF component with its sign reversed; the vocabulary and the component were fitted on 2021 Q1–2024 Q3 only.
:::

### Comparing the Three Methods

The three methods differ in interpretability. Dictionary counts are the most transparent, because every count can be traced to a sentence, but they ignore context beyond our two simple rules. FinBERT reads context within a sentence, but it works as a black box, and it was trained on financial news rather than central-bank minutes; for example, a sentence saying that inflation rose may be labeled negative even though it says nothing about loan quality. TF-IDF shows directly which words distinguish each quarter, but its vocabulary is fixed in the training quarters, so words that became common only later, such as "tariff," are invisible to it. Each method is summarized as one number per quarter, so the models receive five text features in total instead of thousands of word columns. Across the 22 quarters, the five measures are only weakly to moderately related to each other (Spearman correlations between −0.23 and 0.59), so they capture different aspects of the discussion. The strongest relations are between the tightening score and weakening language (0.59) and between the tightening score and credit-constraint language (0.54).

### Checking the Dictionaries on Sampled Sentences

Automated rules cannot catch every false match, so we checked a random sample of matches sentence by sentence. From the training period (2021 Q1–2024 Q3), we drew 20 sentences from each dictionary's matches (random seed 6630): from 151 sentences with an uncertainty match, 310 with a weakening match, and 49 credit-constraint sentences. The samples were drawn before the rules were applied, so they also show whether the rules remove the right matches. Each sentence was labeled as a real match (the word is used in the intended sense: uncertainty about the outlook, a weaker economy or labor market, or tighter bank credit), a false match (the word is used in another sense, such as slowing inflation or tighter monetary policy), or negated (the sentence says that the condition is smaller or absent). Labels that could reasonably go either way were marked as borderline. Precision is the share of real matches among the sentences that the rules keep. The labels were assigned by Claude, the AI assistant described in Contributions and Use of AI Tools, and have not been checked by a team member; each label and its reason are saved in our project folder.

Table C1 in Appendix C gives the results. The uncertainty and credit-constraint lists each had 18 real matches out of 20 (90%). Each had one negated sentence that no rule caught: "would reduce business-sector uncertainty," because our negation list contains *reduced* but not *reduce*, and "credit conditions had not appeared to have tightened significantly," because no negation rule is applied to credit sentences. Each also had one false match: *volatile* describing noisy parts of GDP, and a sentence in which *tightening* referred to monetary policy rather than bank lending. The weakening list depends on its rules. Before them, only 10 of the 20 sampled sentences were real matches, and all 10 false matches described prices, inflation, or policy actions rather than economic activity. The rules removed 6 sentences, all of them false matches, and of the 14 sentences that remained, 10 were real (71%). The 4 false matches that remained were about inflation that had not slowed (the word *inflation* was six words before the match, outside the four-word window), falling rents, and the Committee slowing the pace of its rate increases or of its balance sheet runoff.

These estimates are rough. With 20 sentences, a precision of 90% has a 95% interval of about 70% to 97%, and the interval for the weakening list after the rules is 45% to 88%. The weakening and credit-constraint lists each have one borderline label; counting it the other way gives 64% (9 of 14) for weakening and 95% for credit constraint.

The results bear on the stakeholder questions as follows. The uncertainty and credit-constraint lists pass our 70% threshold, so the RQ2 description of these measures stands. In particular, the 2023 spike in credit-constraint language reflects real statements about tighter credit, several of which were repeated word for word in later minutes. The weakening list passes only after its rules and only narrowly, and it falls below the threshold if its borderline label is counted the other way. Our rule set in advance does not require a revision in this case, but we checked whether the remaining false matches matter. We applied broader rules to all sentences: adding *rents* to the price words, widening the price window to six words, and ignoring a weakening word followed by "the pace." These rules remove 40 more matches, some of them real, yet the quarterly weakening series keeps a Spearman correlation of 0.98 with the original, and its average correlation with later sector changes moves by at most 0.03 in any size group. The remaining false matches therefore do not change the pattern in Figures 4 and 6. The answer to RQ3 does not change either, because the main limit on the text features is the small number of distinct quarters, not the word lists.

## Only 22 Text Observations: Lagged Analysis by Bank Size

Every bank in a given quarter receives the same text values, so the text features contain only 22 distinct observations (15 in the training period), not 100,000. A test that treats bank-quarters as independent would greatly overstate the evidence. We therefore analyzed the text at the quarter level. For each text measure, each group (all banks and the three size groups), and each lag *k* of one to four quarters, we computed the Spearman rank correlation between the text measure in quarter *t* and the change in the group's sector ratio from quarter *t* to quarter *t* + *k*. Each correlation uses 19 to 22 quarters.

Two significance tests give very different answers. A naive permutation test, which shuffles the quarters at random, finds *p* < .05 in 43 of the 80 tests. However, both series move slowly over time, and shuffling destroys that slow pattern, so the naive test compares the real data with unrealistically noisy alternatives. We therefore also used a rotation test: the text series is shifted in time as a block, with the end wrapped around to the start, so it keeps its slow pattern, and we count how often a shifted series correlates as strongly as the real one. With *n* quarters there are only *n* possible shifts, so the smallest possible *p*-value is 1/*n* (.045 to .053). Eleven of the 80 correlations reached that floor, compared with about four expected by chance (Figure 6), but these tests reuse the same few series and are not independent. The decisive check uses the quarter-to-quarter change in each text measure instead of its level. If the minutes carried new information each quarter, changes in the text should line up with later changes in credit quality. They do not: the median absolute correlation drops from 0.46 for levels to 0.09 for changes, and only 2 of the 80 change-based correlations exceed 0.44 in absolute value, about the size needed for significance at the 5% level with 20 observations.

The level correlations are positive for every measure in every group (Figure 6), and they are strongest for the TF-IDF tightening score (0.80 to 0.90 for all banks and for banks over $10 billion). Figure 5 shows why: tightening language rose during 2022, and the noncurrent ratio started rising about a year later. The text and the credit cycle share one slow movement, from accommodation and falling noncurrent ratios in 2021–2022 to tightening and rising ratios from 2023. With 22 quarters this is essentially one cycle, so we cannot tell whether the minutes lead credit quality or whether both respond to the same events.

The differences between size groups are modest and tied to one episode. FinBERT negativity relates to later changes for large banks (average correlation over the four lags 0.42) but hardly at all for banks under $1 billion (0.08), and credit-constraint language shows a similar but smaller gap (0.44 against 0.31). Uncertainty language goes the other way (0.32 for banks over $10 billion against 0.45 for banks under $1 billion and 0.52 for $1–10 billion banks), while weakening language relates equally to all groups (about 0.50). The uncertainty result reflects 2025–2026, when uncertainty language peaked and the ratios of small and mid-size banks rose while those of large banks fell. One episode is not enough to establish a size-specific mechanism.

::: fig
**Figure 6**

*Spearman Correlation Between Text Measures and Later Changes in the Sector Noncurrent Ratio, by Bank Size and Lag*

![](FIGDIR/fig6_lag_correlations.svg){width=100%}

*Note.* Each cell is the rank correlation between a text measure in quarter *t* and the change in the group's sector ratio from *t* to *t* + *k* (19 to 22 quarters). An asterisk marks a rotation-test *p*-value below .05. At three and four quarters ahead the smallest possible *p*-value is .050 and .053, so no cell there can be marked.
:::

## Feature Relevance on Training Data

To see which features carry information about the next-quarter change, we used three measures, all computed with training pairs only (outcomes 2021 Q2–2024 Q4), so validation and test data play no part in them (Figure 7). The Spearman correlation captures monotonic relationships; mutual information, estimated on a random sample of 20,000 training pairs, also captures nonlinear ones; and permutation importance measures how much a random forest trained on the training pairs loses in validation accuracy when one feature is shuffled. No feature was removed because of these results. They describe the data, and the models below use all features in their group.

Credit-history features dominate. The current ratio has the strongest relationship with the next change (Spearman −0.30): banks with high ratios tend to see them fall, a pattern of mean reversion. Volatility (−0.17), the worsening streak (−0.10), and the most recent change (−0.07) follow. Because the current ratio is so strong, we also asked what each feature adds beyond it, by correlating each feature with the part of the next change that the current ratio does not explain (the next change minus its average within the same decile of the current ratio). Beyond the current ratio, volatility (+0.11) and the most recent change (−0.08) still carry information: among banks with similar ratios, those with volatile histories tend to see larger increases, and recent increases tend to partly reverse. ROA, the equity ratio, and the growth rates of assets, deposits, and loans stay close to zero (|ρ| ≤ 0.02 beyond the current ratio), while bank size and the shares of loans and deposits in assets add a little (|ρ| of about 0.05 to 0.06).

Mutual information gives the same ranking: 0.57 for the current ratio, 0.29 for the recent change, 0.24 for volatility, 0.06 for the worsening streak, 0.04 for bank size, and 0.02 or less for everything else. In the permutation test, shuffling the current ratio raised the validation mean absolute error by 0.023 points, the recent change by 0.006, and volatility by 0.004. Every other feature, including all five text features, changed it by 0.0002 points or less.

The text features have Spearman correlations of 0.04 to 0.10 with the next change, comparable to the worsening streak. But these correlations come from only 15 distinct training quarters, with the same value repeated for every bank, and both their mutual information and their permutation importance are close to zero.

::: fig
**Figure 7**

*Relevance of Each Feature for the Next-Quarter Change, Training Pairs Only*

![](FIGDIR/fig7_feature_relevance.svg){width=100%}

*Note.* Dark bars: Spearman correlation with the next-quarter change in the noncurrent ratio. Light bars: correlation with the part of that change not explained by the current ratio. The text measures take only 15 distinct values in the training period.
:::

# Targeted Analysis: Forecasting Next-Quarter Credit Quality

## Design

The targeted analysis answers RQ1 and RQ3 by comparing four forecasts of the next-quarter ratio on the same bank pairs:

1. *Persistence:* the next ratio equals the current ratio.
2. *Random forest, current ratio only:* a reference that shows what a flexible model can do with no other information.
3. *Random forest, financial:* the 12 financial features (current ratio; recent change; volatility; worsening streak; ROA; asset, deposit, and loan growth; equity, loans, and deposits as percentages of assets; and log assets).
4. *Random forest, financial plus text:* the same model with the five text features added.

The random forests predict the change in the ratio, and the forecast is the current ratio plus the predicted change. Each forest has 300 trees and considers half of the features at each split. The minimum number of pairs in a leaf, which controls how smooth the forest is, was chosen between 50 and 200 using the validation MAE of the financial model (0.2757 against 0.2750, so we used 200). For validation, models were trained on the training pairs and evaluated on the four quarters of 2025. For the test, models were retrained on the training and validation pairs together and evaluated on 2026 Q1–Q3, which were not used for any choice. We report the MAE, which reflects the typical bank, and the RMSE, which is dominated by the few large errors, both in percentage points.

## Results

Table 7 and Figure 8 show the results. Persistence had the lowest MAE in every one of the seven held-out quarters. Over 2025 its MAE was 0.263 points, against 0.275 for the financial random forest, and over 2026 Q1–Q3 it was 0.282, against 0.296. In the typical case, the financial forest was therefore about 4% to 5% less accurate than doing nothing. The ranking reverses for RMSE: the financial forest had a lower RMSE than persistence in six of the seven quarters and overall (0.6894 against 0.6998 in validation and 0.9533 against 0.9585 in the test).

The two measures disagree because of the shape of the target. For most banks the ratio barely changes, so predicting no change is almost exactly right, and MAE rewards that. The random forest, trained to minimize squared error, predicts the average change for banks that look alike, and for banks with high ratios this is usually a decline. That helps with the few large moves, which dominate RMSE, but adds a small error for the many stable banks. The forest that uses only the current ratio performs almost the same as the full financial forest (validation MAE 0.276 against 0.275), which confirms that most of what the forest learns is mean reversion in the current ratio.

Adding text did not help reliably. In validation, the text model had a slightly lower MAE than the financial model in all four quarters of 2025 (by 0.001 to 0.004 points), but in the test it had a higher MAE in all three quarters of 2026 (by 0.004 to 0.006 points). For RMSE the pattern is mixed: slightly worse in all four validation quarters, slightly better in two of the three test quarters, and the same in the third. All of these differences are below 0.01 percentage points, small compared with a typical error of about 0.28 points.

::: {.tbl .keep}
**Table 7**

*Forecast Errors on Held-Out Data (Percentage Points)*

{{TABLE:t7}}

*Note.* Validation: models trained on outcomes 2021 Q2–2024 Q4 and evaluated on 2025 (17,514 pairs). Test: models retrained on outcomes up to 2025 Q4 and evaluated on 2026 Q1–Q3 (12,664 pairs). The lowest value in each column is in bold.
:::

::: fig
**Figure 8**

*Forecast Errors by Outcome Quarter*

![](FIGDIR/fig8_model_errors.svg){width=100%}

*Note.* Mean absolute error (left) and root mean squared error (right), in percentage points. Quarters to the left of the dotted line are validation quarters; those to the right are test quarters. Each quarter has 4,188 to 4,439 bank pairs.
:::

Errors depend strongly on bank size (Table 8). In the test period, the persistence MAE was 0.49 points for banks under $100 million but 0.07 points for banks over $250 billion. Persistence had the lowest MAE in four of the five size groups; only for banks over $250 billion, with 50 test pairs, was the financial forest slightly better (0.066 against 0.067). Adding text raised the MAE of the financial forest in all five size groups. The RMSE was much higher in 2026 Q3 (about 1.25 for every model) even though the MAE was similar to that of other quarters, which means that a few very large changes in that quarter were not anticipated by any model.

::: {.tbl .keep}
**Table 8**

*Test-Period MAE by Asset-Size Group (Percentage Points)*

{{TABLE:t8}}

*Note.* Test outcomes 2026 Q1–Q3. Size groups use each bank's assets in the quarter in which the forecast is made. The lowest value in each row is in bold.
:::

# Discussion

## RQ1: Do Bank Financial Data Beat Persistence?

Not for the typical bank, so H1 is not supported. Persistence had the lowest MAE in all seven held-out quarters (Figure 8, left) and in four of the five size groups (Table 8), so for a typical bank the best forecast of next quarter's ratio is this quarter's ratio. The financial features that carry information describe credit history (the level of the ratio, its volatility, and its recent change), while profitability, growth, and capital add almost nothing. The random forest's advantage is limited to large moves: its RMSE was slightly lower than that of persistence in six of seven quarters, all except 2026 Q1 (Figure 8, right), because it expects high ratios to come down. For an analyst, the choice depends on which mistake is more costly. If the task is to describe the typical bank, the current ratio is enough. If the costly mistake is missing a large change, the model's lower squared error has some value, but an improvement of 0.5% to 1.5% in RMSE does not by itself justify a complex model. A more useful role for these features is ranking: banks with high current ratios, high volatility, or several consecutive increases are the ones whose ratios move most, and they are natural candidates for review.

## RQ2: How Does FOMC Language Change, and Does It Line Up With Later Credit Quality?

The FOMC language changes in ways that are easy to interpret and closely tied to events (Figure 4 and Table 6). Credit-constraint language appears almost only in the three quarters after the March 2023 banking stress, weakening language rose with the tightening of policy from 2022, uncertainty language peaked with the tariff discussion of 2025, and the TF-IDF terms read like a timeline of the period. As a description of the environment, the minutes work well. The link to later credit quality is weaker than the naive statistics suggest, so H2 is supported only in a limited sense. Text levels are positively correlated with later sector changes for every measure and group (Figure 6), but text and credit quality share one slow cycle (Figure 5), and when we use changes in the text, the relationship disappears. The differences between small and large banks, which we did not hypothesize in advance, come mainly from the 2025–2026 divergence, a single episode. For analysts, the minutes are useful for understanding which phase of the cycle the sector is in, such as a period of restrictive policy and banking stress, but they do not provide quarter-by-quarter warnings about credit quality.

## RQ3: Does Text Improve Forecasts?

No, so H3 is not supported. Adding the five text measures reduced MAE slightly in 2025 but increased it in all three 2026 test quarters (Table 7 and Figure 8) and in all five size groups (Table 8), and the permutation importance of every text feature was close to zero. The main reason is the amount of information. The training data contain only 15 distinct text quarters, and every bank receives the same values in a quarter, so a model cannot separate the effect of the text from the general conditions of each quarter. One plausible explanation for the small gain in 2025 is that the text values marked that period's conditions rather than adding lasting information, and the pattern did not carry into 2026. For analysts, adding FOMC text to a bank-level forecasting model is not worth the cost with the data currently available.

# Recommendations

Based on these results, we recommend that credit-risk analysts:

1. Use the current ratio (persistence) as the default forecast and as the benchmark for any model, and report both MAE and RMSE, because they answer different questions.
2. Prioritize reviews using credit-history features: a high current ratio, high four-quarter volatility, and consecutive increases. Warning thresholds should be set by size group; for example, the standard deviation of quarterly changes ranges from 1.02 points for banks under $100 million to 0.13 points for banks over $250 billion (Table 3).
3. Check group-level changes at the bank level before acting on them. The 2026 Q3 jump in the $1–10 billion group came mostly from one institution.
4. Handle structural data issues explicitly: exclude institutions without loans from credit-quality monitoring, use ROA rather than ROE, and flag negative equity separately instead of reading it as credit distress.
5. Use FOMC minutes as context rather than as a model input. The three dictionary measures and the TF-IDF tightening score, with its most distinctive terms, make a short quarterly summary of the policy environment. Text features should be reconsidered only when a longer history covering more than one cycle, or text that differs by bank, becomes available.

# Limitations

Our study has several limitations. First, the period is short. The 22 text quarters cover roughly one credit cycle that began right after the pandemic, so all quarter-level conclusions rest on very few independent observations, and the rotation test cannot produce *p*-values below 1/*n*. Second, the text is the same for every bank, so it cannot explain differences between banks in the same quarter. Third, sector ratios are weighted by loans, so they mainly reflect the largest banks, and a group ratio can be moved by a single institution. Fourth, FinBERT was trained on financial news rather than central-bank minutes, and we did not validate its labels on our sentences. Fifth, the sampled sentences were labeled by an AI assistant that also helped write the word lists, not by an independent human reader, and each list was checked on only 20 sentences, so the precision estimates are rough. Sixth, the forecasting comparison is narrow: a one-quarter horizon, point forecasts only, one model family, and two candidate leaf sizes. Finally, our data are the version available on December 5, 2026, not the versions that existed at each past prediction point, so they may include later corrections, as the one added record shows. Our analysis describes associations in public data; it cannot identify the causes of changes in credit quality.

# Conclusion

This project asked whether FOMC minutes help credit-risk analysts forecast bank credit quality. Using all FDIC bank data for 2021 Q1–2026 Q3 and all 44 FOMC minutes released in the period, we reached three answers. For RQ1, bank financial data do not beat persistence for the typical bank, so H1 is not supported: the current ratio was the best forecast by MAE in every held-out quarter, and the useful information lies in a bank's credit history rather than in its profitability or growth. For RQ2, FOMC language changes in clear and interpretable ways that match events such as the 2022 tightening, the 2023 banking stress, and the 2025 tariff discussion, but its link to later sector credit quality reflects one shared slow cycle, not quarter-by-quarter information, so H2 holds only in that limited sense. In a check of 60 sampled sentences, 90% of the uncertainty and credit-constraint matches were real, while the weakening list reached 71% only after its price rule. For RQ3, adding text did not reduce forecast errors in the 2026 test quarters, so H3 is not supported. Along the way, we found that the target is highly skewed and depends strongly on bank size, and that its main data problems are structural, concentrated in trust companies, foreign-bank branches, and a group of banks with negative equity in 2022–2025. We recommend using the current ratio as the baseline, ranking banks for review with credit-history features and size-specific thresholds, and reading the FOMC minutes as context about the policy environment rather than as a forecasting input.

Before the final report, we will move the analysis into a notebook that imports our helper functions and record the presentation.

# Contributions and Use of AI Tools

*Original team contributions.* The research questions, the choice of data sources, the target variable, the persistence benchmark, and the paired comparison of financial-only and financial-plus-text models come from our project proposal and our November 20 exploratory report, which all four authors prepared.

*External methods.* We used published methods and tools without changing them: random forests (Breiman, 2001); the scikit-learn implementations of TF-IDF, truncated singular value decomposition, mutual information, permutation importance, and median imputation (Pedregosa et al., 2011); and the pretrained FinBERT sentiment model (Araci, 2019; ProsusAI, n.d.). Our word lists follow the general idea of domain-specific dictionaries from Loughran and McDonald (2011), but the lists themselves are ours.

*AI-assisted implementation.* For this draft, Rui Zhang used Claude (Anthropic), an AI assistant, to download the data, write and run the Python code, produce the figures and tables, label the 60 sentences used to check the dictionaries, and draft the text of this report. Choices made in that process, including the 60-day prediction point, the three-word negation window, the price-context rule, the rotation test, and the random forest settings, are described in the method sections so that readers can judge them. Claude labeled the sentences at Rui Zhang's request, using the definitions given in the section on checking the dictionaries, and its labels and reasons are saved in our project folder. No team member has checked these labels, and because Claude also helped write the word lists, they are not an independent check. All numbers in this report come from the code in our project folder, which will be submitted with the final project.

{{PB}}

# References

::: refs
Araci, D. (2019). *FinBERT: Financial sentiment analysis with pre-trained language models* (arXiv:1908.10063). arXiv. https://doi.org/10.48550/arXiv.1908.10063

Board of Governors of the Federal Reserve System. (n.d.). *Meeting calendars, statements, and minutes (2021–2027)*. Retrieved December 5, 2026, from https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm

Board of Governors of the Federal Reserve System. (2023, April 12). *Minutes of the Federal Open Market Committee, March 21–22, 2023*. https://www.federalreserve.gov/monetarypolicy/fomcminutes20230322.htm

Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32. https://doi.org/10.1023/A:1010933404324

Federal Deposit Insurance Corporation. (n.d.-a). *BankFind Suite: API documentation*. https://api.fdic.gov/banks/docs/

Federal Deposit Insurance Corporation. (n.d.-b). *Financial API definitions* [YAML schema]. https://api.fdic.gov/banks/docs/risview_properties.yaml

Federal Deposit Insurance Corporation. (2026a). *Quarterly banking profile: Second quarter 2026*. https://www.fdic.gov/quarterly-banking-profile/quarterly-banking-profile-second-quarter-2026.pdf

Federal Deposit Insurance Corporation. (2026b, April 2). *Consolidated reports of condition and income for first quarter 2026* (FIL-10-2026). https://fdic.gov/news/financial-institution-letters/2026/consolidated-reports-condition-and-income-first-quarter

Hu, W., Shao, C., & Zhang, W. (2025). Predicting U.S. bank failures and stress testing with machine learning algorithms. *Finance Research Letters, 75*, Article 106802. https://doi.org/10.1016/j.frl.2025.106802

Loughran, T., & McDonald, B. (2011). When is a liability not a liability? Textual analysis, dictionaries, and 10-Ks. *The Journal of Finance, 66*(1), 35–65. https://doi.org/10.1111/j.1540-6261.2010.01625.x

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830. https://www.jmlr.org/papers/v12/pedregosa11a.html

ProsusAI. (n.d.). *ProsusAI/finbert* [Model card]. Hugging Face. Retrieved December 5, 2026, from https://huggingface.co/ProsusAI/finbert
:::

{{PB}}

# Appendix A {.appendix}

::: apptitle
**Data Acquisition and Extraction Code**
:::

The functions below are copied without changes from our helper module, bank_text_tools.py. The first downloads one FDIC report date with pagination and checks the row count against the total reported by the API. The second saves one minutes page and returns its SHA-256 checksum. The third extracts the outlook section from a minutes page. The last block, from our download script, calls the first function for all 23 report dates.

{{APPENDIX_A_CODE}}

{{PB}}

# Appendix B {.appendix}

::: apptitle
**Response to Instructor Feedback on the November 20 Report**
:::

::: tbl
**Table B1**

*Feedback Points and Where This Draft Addresses Them*

{{TABLE:tB}}
:::

{{PB}}

# Appendix C {.appendix}

::: apptitle
**Dictionaries, Matching Rules, and Sample Labels**
:::

{{APPENDIX_C_LISTS}}

::: {.tbl .keep}
**Table C1**

*Labels of the 60 Sampled Sentences and Precision of Each Dictionary*

{{TABLE:tC}}

*Note.* Labels were assigned by Claude, an AI assistant, and have not been checked by a team member. Sentences were drawn from the review pool in Table 5, 20 per dictionary, before the rules were applied. Removed by rules: sentences in which the negation and price-context rules removed every match; all were false matches. The rules are not applied to credit-constraint sentences. Precision is the share of real matches among the sentences that the rules keep; the intervals are Wilson score intervals. The last column counts the one borderline label in a list the other way; the uncertainty list had none.
:::

{{PB}}

# Appendix D {.appendix}

::: apptitle
**FOMC Minutes Used in the Analysis**
:::

Each document's address is https://www.federalreserve.gov/monetarypolicy/fomcminutesYYYYMMDD.htm, where YYYYMMDD is the last day of the meeting. Words are counted in the extracted outlook section.

::: tbl
**Table D1**

*The 44 FOMC Minutes, by Meeting and Release Date*

{{TABLE:tD}}
:::
