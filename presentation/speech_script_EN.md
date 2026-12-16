# Final presentation script (English)

ALY 6630 · Group 4 · Bank Financial Health, FOMC Minutes, and Next-Quarter Credit Quality

This script matches the speaker notes in `ALY6630_Group4_Final_Presentation.pptx` slide by slide.
The deck has four parts; each part can be presented by one team member (Part 1: slides 1–6, Part 2: slides 7–12,
Part 3: slides 13–17, Part 4: slides 18–24). Speaking time at a calm pace (about 130 words per minute):
about 25 minutes. If the time limit is shorter, see "If we have less time" at the end.

---

### Slide 1 · Title slide
*Part 1 · about 20 seconds*

Good afternoon. We are Group 4: Shiyue, Minh Tung, Mehak, and Rui.

Our project asks a practical question: can credit-risk analysts tell, one quarter ahead, which banks to watch?

We used public bank data from the FDIC, the minutes of the Federal Reserve's FOMC meetings, and five macroeconomic series.

We will present in four parts and take questions at the end.

### Slide 2 · The bottom line in three numbers
*Part 1 · about 1 minute*

Here is our answer in three numbers.

1.2%: our best model improved on the simplest forecast, "next quarter equals this quarter", which we call persistence, by only 1.2%. Every model trained on squared error lost to persistence. When we replayed the method over 18 quarters back to 2022, it won in 15 of them, by about 2% on average: small but steady.

27% vs 8.2%: if we rank banks with a classifier and take the top 100, 27% really deteriorate; a random list gives 8.2%. But simply sorting by the current ratio already gives 24%.

1 of 40: after controlling for the sector trend and two macro indicators, only 1 of 40 tests of the FOMC text was significant, about what chance alone would give.

So: keep persistence as the benchmark, use a ranking model for watchlists, and read the minutes as context.

### Slide 3 · The question analysts face every quarter
*Part 1 · about 1 minute*

Our audience is credit-risk analysts at supervisors, lenders, and investors. Each quarter they must choose which banks to review more closely.

The number they check first is the noncurrent loan ratio: loans that are at least 90 days past due or no longer paying interest, divided by total loans. Example: 0.5 million dollars of noncurrent loans on 100 million of loans is 0.5%.

Three research questions:

RQ1: can a bank's own financial data beat persistence, and can it flag banks whose ratio will jump?

RQ2: does FOMC language about uncertainty, weakening, and credit add information beyond the sector trend and macro data?

RQ3: does adding the text to bank-level models help?

What is new compared with earlier work: we judge every model against the free "no change" forecast, we evaluate for the real decision (a limited watchlist, precision at K), and we test the Fed text at the level where it varies, 22 quarters, instead of treating 100,000 bank records as independent evidence.

### Slide 4 · Data: three public sources, 2021–2026
*Part 1 · about 1 minute*

We combined three public sources.

FDIC: all banks for 23 report dates, 2021 Q1 to 2026 Q3, from the BankFind Suite API: 107,268 bank-quarter records and 21 fields. We recomputed the target from its two parts and it matched.

FOMC minutes: all 44 minutes from January 2021 to June 2026. We used only the section on participants' views of the economy, about 95,000 words. Grouped by release quarter, that is only 22 text observations, 15 in the training period.

FRED: five series: unemployment, real GDP, the fed funds rate, and two interest-rate spreads, averaged by quarter.

Our download functions are in bank_text_tools.py, which our notebook imports.

### Slide 5 · Prediction point and time-based split
*Part 1 · about 1 minute*

A forecast is only fair if it uses data that existed at that time.

Banks must file their Call Report within 30 days after the quarter ends, or 35 days for banks with more than one foreign office. So we make the forecast 60 days after the quarter ends. Text features use only minutes released during that quarter.

The target is the ratio at the end of the next quarter, so an analyst gets about two to three months of lead time.

We split by time, never at random: train on outcomes from 2021 Q2 to 2024 Q4 (69,984 pairs), choose settings on 2025 (17,514), and test once on 2026 Q1 to Q3 (12,664). For uncertainty, we resampled banks 2,000 times.

### Slide 6 · From raw downloads to a watchlist
*Part 1 · about 45 seconds*

This is how the data flow. We follow the Medallion idea from class.

Bronze: the raw downloads, kept exactly as received: the FDIC API, the 44 minutes, and the FRED files. We never edit them, so everything can be rebuilt.

Silver: cleaned and standardized tables, for example dates turned into quarters and the zero-loan ratios set to missing. The cleaned bank panel is saved as Parquet.

Gold: the modeling tables, one row per bank and quarter, with features built only from past quarters.

Outputs: the watchlist, the report, and an interactive dashboard.

The scripts form a directed acyclic graph; one command runs them in that order, and 28 automated tests check things like row counts and that no feature uses future data.

### Slide 7 · Cleaning removed 2,004 artificial zeros
*Part 2 · about 1 minute*

We prepared the data in seven steps, shown on the left. The one that mattered most was step 3.

When a bank has zero loans, the API reports its ratio as 0, but the ratio is really undefined. That happened in 2,004 records, and banks switching between zero and positive loans created fake jumps. We set these values to missing.

This lowered the share of zero ratios from 15.4% to 13.7% and flipped the skew of the quarterly change from minus 5.1 to plus 4.25. Now the long tail is large increases, which is what we expect for credit problems.

Requiring loans in both quarters of a pair (step 5) also removed trust companies with extreme profitability, so the 99th percentile of ROA fell from 9.4% to 3.7%.

### Slide 8 · What the foundational EDA showed
*Part 2 · about 1 minute*

Before modeling we did a full exploratory analysis of every variable. The left side shows the distribution of every numerical feature.

Four findings shaped our choices.

One: the data are very skewed. The target has skewness 7.8, and ROA about 50. So we used medians, rank correlations, and robust outlier rules, not means and z-scores.

Two: Pearson and Spearman can disagree. Asset growth and deposit growth have a Spearman correlation of 0.81 but a Pearson correlation near zero, because a few extreme banks dominate Pearson.

Three: 85% of modeling pairs are complete. The gaps are almost all at the start of our data window, when the previous quarter did not exist, so they say nothing about the bank's condition.

Four: categorical variables such as size and loan specialization are only weakly associated with a sharp rise: Cramér's V at most 0.07.

Everything else is in the report's Appendix E and the dashboard.

### Slide 9 · Missing volatility: KNN fills it best
*Part 2 · about 1 minute*

Volatility, the standard deviation of the ratio over the last four quarters, is missing for 16.4% of records. This is not random: 99.2% of those are in 2021 Q1 to Q3, simply because four quarters of history do not exist yet.

We compared nine ways to handle it, including KNN, iterative imputation, a peer-group median, and k-means clusters, and a missing-value indicator. To test accuracy, we hid known values using real missing-value patterns and filled them back in. KNN with 10 neighbors was best: error 0.086 points, against 0.182 for the median and 0.155 for iterative imputation. The charts show why: the median puts every bank at one value (the orange line), while KNN keeps the spread.

But for forecasting, the choice made almost no difference (test MAE 0.2952 to 0.2965), because the test data have almost no missing values. So we kept the simple methods in the final models.

### Slide 10 · Outliers are real banks that move more
*Part 2 · about 1 minute*

We checked outliers in two ways.

First, Tukey's rule of three interquartile ranges. It flags 2% to 5% of most features, but 14.1% of quarterly changes, because most changes are close to zero and the range is tiny. So that rule does not suit our target.

Second, for unusual combinations of features, we ran Isolation Forest and Local Outlier Factor on all 4,224 banks in 2026 Q2, flagging 2% with each. Together they flagged 120 banks, 50 by both.

We looked at why. The largest group, 36 banks, has a specialized business model, like credit-card or trust-like banks. 27 have real credit problems, and 20 grew suddenly, usually after a merger.

We also checked them with two more methods, distance to the nearest neighbors and DBSCAN: 35 banks were flagged by all four methods.

These are real banks, not data errors, so we kept them. And they matter for monitoring: next quarter their ratio moved 0.79 points on average, against 0.27 for the other banks.

### Slide 11 · Most banks barely move; small ones swing
*Part 2 · about 1 minute*

Now the target itself. It is very skewed: 13.7% of bank-quarters have no noncurrent loans at all, the median ratio is 0.34%, and the mean is 0.74%, pulled up by a long right tail.

Most banks barely move: in the held-out quarters, 56% changed by less than 0.1 percentage point. Please remember this number; it explains our main result.

Size matters a lot. For banks under 100 million dollars, 29.6% have no noncurrent loans, and the quarterly change has a standard deviation of 1.02 points. For the largest banks it is 0.13. A small bank has few loans, so one bad loan moves its ratio a lot.

So warning thresholds should depend on bank size, and any average error is dominated by small banks.

### Slide 12 · Sector credit quality split by size
*Part 2 · about 1 minute*

For the quarter-level part we computed one sector ratio per quarter: total noncurrent loans divided by total loans, for all banks and three size groups.

The all-bank ratio fell from 1.14% in 2021 Q1 to 0.72% in 2022 Q3, then rose to 0.98% by the end of 2024.

Since 2025 the groups have split. Smaller banks rose: under 1 billion from 0.67% to 0.90%, and 1 to 10 billion from 0.75% to 1.04%. The largest banks fell from 1.04% to 0.92%.

One caution: a single institution caused about 70% of the 2026 Q3 jump in the 1 to 10 billion group. Group ratios can be moved by very few banks.

This sector series is what we try to explain with the FOMC text next.

### Slide 13 · FOMC language follows the policy cycle
*Part 3 · about 1 minute*

We measured the FOMC outlook sections in three ways.

Dictionaries count uncertainty words, economic-weakening words, and sentences about tight credit, per 1,000 words, with rules for negation and for words about prices, like "inflation slowed".

FinBERT, a Hugging Face model trained on financial text, labels each sentence, and we use the share labeled negative.

TF-IDF gives one "tightening score", fitted on the 15 training quarters only.

The measures clearly follow events. Credit-constraint language is almost zero, except right after the March 2023 meeting, which discussed Silicon Valley Bank, Signature Bank, and Credit Suisse. Uncertainty peaked in 2025 Q2 and Q3, when the word "tariff" appears 34 and 48 times.

So the minutes describe the cycle well. The question is whether they predict anything.

### Slide 14 · At the quarter level, text adds little
*Part 3 · about 1 minute 15 seconds*

Every bank gets the same text in a quarter, so we really have only 22 observations, not 100,000. So we tested the text at the quarter level, in four steps.

Step 1: raw correlations look strong: median 0.46, and 0.80 to 0.90 for the TF-IDF score.

Step 2: but text and credit quality share one slow movement: easy policy and falling ratios in 2021 and 2022, then tightening and rising ratios. When we use quarter-to-quarter changes, the median correlation drops to 0.09.

Step 3: after removing the sector trend, the fed funds rate, and the Baa credit spread, only 1 of 40 tests was significant. That is about what chance alone would give, and it had the opposite sign to our hypothesis.

Step 4: in out-of-sample forecasts, the macro indicators improved all 8 group-horizon cases, but text improved only 10 of 40, and by 10% or more in only 4.

We also checked at the bank level over 18 backtest quarters, by size, loan type, and period: text never helped significantly (backup slide).

### Slide 15 · Only one model beat persistence: by 1.2%
*Part 3 · about 1 minute 15 seconds*

Now RQ1. All models predict the change in the ratio from 12 financial features; the forecast is the current ratio plus that change. Settings were chosen on 2025, and the final models were tested once on 2026.

The chart shows how much worse or better each model's test MAE is than persistence. Grey bars are worse. Ridge, lasso, random forest, and boosting trained on squared error were 4.8% to 7.3% worse, and they lost in all seven held-out quarters. The log target and the two-part model, which the instructor suggested, were 11% to 12% worse.

Only boosting trained on absolute error beat persistence: MAE 0.2786 against 0.2819, which is 1.2% better, with a 95% interval of 0.7% to 1.7%, and better in 6 of 7 quarters.

The lesson: matching the training loss to the measure mattered more than model complexity.

### Slide 16 · Why persistence is so hard to beat
*Part 3 · about 1 minute*

Why is persistence so hard to beat? The bar shows all 30,178 held-out bank pairs.

56% are stable. For them persistence is almost exact, error 0.029, while the random forest predicts a little change for every bank and gets 0.073.

21% improved. Here the models win, 0.435 against 0.515, because high ratios tend to come back down. That mean reversion is the main information in the features.

8% deteriorated by half a point or more. Nobody predicted them: these big jumps are 40% of persistence's total error, and their causes, like one large loan going bad at a small bank, are not visible in quarterly balance sheets.

Add it up: many small losses on stable banks outweigh the gains on improving banks. Boosting with absolute error predicts almost no change for 46% of banks, so it keeps persistence's accuracy on stable banks and still gets most of the gain on improving ones.

### Slide 17 · Not a lucky year: an 18-quarter backtest
*Part 3 · about 1 minute*

Was 2026 just a lucky test year? To check, we did a rolling backtest, which we learned about in class: for every quarter from 2022 to 2026, we retrained the models using only what was known at that time and predicted the next quarter. That gives 18 out-of-sample quarters instead of 7, including the 2023 banking stress, shaded orange.

Left: the model beat "no change" in 15 of 18 quarters, by 2% on average. The gains were biggest in 2022, when high ratios were still falling after the pandemic.

Right: the watchlist classifier usually beat sorting by the current ratio, but not in the 2023 stress: 16% each. The 2023 failures came from deposit runs and interest-rate losses, not from bad loans.

And for the banks that matter most, the ones that jumped by half a point or more, the model was not better than "no change": error 1.44 against 1.37. No model sees those jumps coming.

### Slide 18 · A classifier ranks best, but barely
*Part 4 · about 1 minute 15 seconds*

MAE does not tell an analyst which banks to review. So we defined substantial deterioration as a rise of 0.5 points or more next quarter. That is 8.2% of banks, about 347 per quarter. Then we ranked banks in several ways.

The chart shows precision at 100: the share of the top 100 banks that really deteriorated. The two classifiers trained for this event did best, about 27%, more than three times the base rate. But sorting by the current ratio, which any analyst can do for free, got 24%, and the classifier beat it at the top 100 in only 2 of 7 quarters.

Recall is low for everyone: the top 100 contain only 7.6% of the deteriorating banks.

The regression forecasts rank worse than random (AUC 0.43 to 0.45), because they expect high-ratio banks to improve, but those are also the banks most likely to jump.

Adding FOMC text to the classifier did not change its average precision, 0.170 either way. That is our answer to RQ3 for ranking.

### Slide 19 · How long should the watchlist be?
*Part 4 · about 1 minute*

A classifier gives each bank a probability. Where do we draw the line?

Only 8% of banks deteriorate, so the model almost never says "more likely than not". At the usual 50% cut-off it flags zero banks. That is the class-imbalance problem from class.

The two confusion matrices show the trade-off. If the team can review 100 banks a quarter, one in four flagged banks really deteriorates, but we catch only 7% of them: few false alarms, which are Type I errors, but many missed banks, Type II errors. With a screening cut-off we catch 63%, but we flag about 1,500 banks a quarter.

For bank monitoring a missed problem bank usually costs more than an extra review, so the cut-off should come from the team's capacity and costs. Weighting the classes during training did not improve the ranking.

Why 0.5 percentage point as "substantial"? It is the 95th percentile of quarterly changes, it more than doubles the ratio of the median bank, and it gives a list of about 350 banks a quarter.

### Slide 20 · Answers to our research questions
*Part 4 · about 1 minute*

To sum up our research questions.

RQ1: H1, that models beat persistence in every quarter, is not supported. Only one model won, by 1.2%. For ranking, a classifier helps, but modestly.

RQ2: H2 is supported only descriptively. The language matches the 2022 tightening, the 2023 bank stress, and the 2025 tariff discussion, but it adds nothing reliable beyond the trend and macro data. With 22 quarters we cannot say whether the minutes lead credit quality or both react to the same events.

RQ3: H3 is not supported. Every bank gets the same text in a quarter, and 15 training quarters are too few.

Main lesson: when most banks barely change, persistence is a strong benchmark, and the evaluation measure must match the decision.

### Slide 21 · Recommendations for credit-risk analysts
*Part 4 · about 1 minute*

Five recommendations for credit-risk analysts.

One: use persistence as the default forecast and as the benchmark for any model, and train on the loss that matches the purpose: absolute error for typical-bank forecasts.

Two: build watchlists with a classifier for substantial deterioration, or at least by sorting on the current ratio, and judge the list by precision and recall at the number of banks the team can actually review, not by MAE or RMSE.

Three: set warning thresholds by size group.

Four: review multivariate outliers by hand; they moved about three times as much as other banks next quarter.

Five: read FOMC minutes as context about the policy environment, not as a model input, until a longer history or bank-specific text is available.

### Slide 22 · Keeping it running each quarter
*Part 4 · about 1 minute · you can switch to the live dashboard here*

How would an analyst team use this every quarter?

One command reruns the whole pipeline when the FDIC publishes new data, about 30 to 35 days after quarter end, or when new minutes come out.

28 automated tests run first: they check row counts, that the target can be recomputed, that no feature uses future data, and that the splits are in time order.

Then we check for drift. Data drift is low: only the equity-to-assets ratio shifted, with a population stability index of 0.13. But there is concept drift: the share of banks with a sharp rise doubled from 3.8% in 2021 to 8.2% in 2026, and the classifier under-predicts it, so it should be retrained and recalibrated every quarter.

The result is shown in this interactive dashboard: the watchlist for each quarter, each bank's supporting indicators, and the sentences from the Fed minutes behind our text measures.

### Slide 23 · Limitations and our use of AI
*Part 4 · about 1 minute*

Our limitations. The period is short: 22 quarters, about one credit cycle, and the quarter-level forecasts rest on 5 to 11 predictions each. The text is the same for every bank. The dictionary check rests on labels from an AI assistant, the independent review by two team members was not finished for the report, and FinBERT's labels are not validated. We used today's data versions, which may include later revisions. We forecast only one quarter ahead and only point values, and we describe associations, not causes.

We also did not use the data versions first published at each date, so our results are retrospective, and we have no bank-specific text yet; annual reports or enforcement actions would be the next step.

How we used AI: our team set the research questions, the data sources, the target, the persistence benchmark, and the with/without-text comparison in our proposal and November report. Rui used Claude, an AI assistant from Anthropic, to download the data, write and run the code, make the figures and tables, and draft the report. For the final version, Shiyue used Claude to add the foundational EDA, the backtest, the tests, the dashboard, and this deck. Every number comes from the code in our project folder.

### Slide 24 · Thank you / Questions
*Q&A · 5 to 8 minutes*



---

## If we have less time

- **15 minutes:** skip slide 9 (imputation; say one sentence: "KNN filled missing values best, but forecasts barely changed") and slide 12 (sector by size), and shorten slide 4 to two sentences.
- **12 minutes:** also skip slide 5 (prediction point; mention "60 days after quarter end" on slide 4) and slide 22 (keeping it running; mention the dashboard in one sentence on slide 21).
- Never skip slides 2, 15, 16, 17, 18, 20: they carry the main story the instructor asked for (why complex models did not beat the baseline, and what we learned).

## Short answers the speakers can use (from the slide notes)

- (slide 2) If asked "Is 1.2% useful?": it is real (95% interval 0.7% to 1.7%, better in 6 of 7 quarters) but small in practice. The bigger lesson is about matching the loss to the measure.
- (slide 3) If asked "Why this ratio?": every FDIC-insured bank reports it every quarter, so it is comparable across thousands of banks.
- (slide 4) If asked "Why start in 2021?": that was the period in our proposal. It covers about one post-pandemic credit cycle, which is also a limitation.
- (slide 5) If asked "Why not random cross-validation?": a random split lets the model learn from the future, and banks in the same quarter share the same conditions.
- (slide 6) If asked "ETL or ELT?": ETL. We transform in Python before loading into the modeling tables; the raw layer is kept so we could also work ELT-style.
- (slide 7) If asked about ROE: ROE is missing by definition when retained earnings are negative, so we used ROA instead.
- (slide 9) If asked: iterative imputation was unreliable for growth variables; for loan growth its error was 559 points, because a linear model extrapolates far outside the data.
- (slide 13) If asked about validation: the first dictionary check was 60 sentences labeled by an AI assistant (precision 90% for uncertainty and credit, 71% for weakening). A human review of 240 sentences by two team members was prepared but not finished when we wrote the report, and FinBERT's labels are not validated yet.
- (slide 14) If asked "What are the 40 tests?": 5 text measures times 4 bank groups times 2 horizons (one and four quarters ahead). We used a rotation test that shifts the text series in time to keep its slow pattern.
- (slide 15) If asked about RMSE: squared-error models had a slightly lower RMSE, but in the test the gain was under 0.5% and within chance.
- (slide 19) Note: these numbers come from a refit of the classifier, so precision at 100 is 25% here and 27% on the previous slide; the difference is the scikit-learn version.
- (slide 23) If asked "What did you do yourself?": answer honestly for your own part.
- (Q&A) "Is 1.2% worth it?" It is real (interval 0.7% to 1.7%, 6 of 7 quarters) but small. The useful part is the lesson: train on the loss you are judged on.
- (Q&A) "Why did squared-error models lose?" Squared error rewards fixing the few large errors, so the models predict some change for every bank. MAE rewards being exactly right for the many stable banks.
- (Q&A) "Only 22 quarters, can you conclude anything?" We can say the text added nothing reliable in this period. We cannot say it never helps; that needs a longer history.
- (Q&A) "FinBERT was not validated?" Correct. Our main text result holds for all five measures, including the dictionaries and TF-IDF.
- (Q&A) "Why not predict bank failures?" Failures are very rare in 2021 to 2026; the ratio is continuous and reported by every bank every quarter.
- (Q&A) "Which features mattered?" The current ratio and the most recent change: mean reversion. Profitability, growth, and capital added little.
- (Q&A) "Did you try advanced imputation?" Yes, nine methods: KNN was most accurate on hidden values, but forecasts barely changed because the test data have almost no missing values.
- (Q&A) "How did you avoid data leakage?" Time-based splits, features from past quarters only, TF-IDF fitted on training quarters only, prediction point 60 days after quarter end; automated tests check this.
- (Q&A) "Why not more complex models, like deep learning?" Complexity was not the bottleneck: most banks barely move, and the big jumps are not in the data. Even boosting beat a no-change forecast by only 1 to 2%.
