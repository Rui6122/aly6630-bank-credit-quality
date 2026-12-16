# 问答准备：老师可能会问的问题（按课程模块）

用法：每题先读「大白话」弄懂意思，再背「英文回答」。英文回答都很短（2–4 句），上台能说出来就够。
⭐ = 最可能被问到，优先背。所有数字都来自项目代码的输出，和 PPT、报告一致。

回答万能结构（不会的时候也能用）：**先直接回答 → 给一个我们项目里的数字 → 说局限或下一步。**
听不清问题时说：*"Sorry, could you repeat the question?"*
不知道时说：*"That's a good question. We did not test that directly, but our expectation is … and it would be a good next step."*

---

## A. 项目主线（最核心，一定会问）

### ⭐ A1. 为什么你们的复杂模型打不过最简单的预测？
**大白话：** 56% 的银行一个季度几乎不变，「不变」这个预测对它们几乎完全正确。复杂模型对每家银行都猜一点变化，每家错一点，加起来就输了。真正大跳升的 8% 银行，原因（比如一笔大贷款坏掉）不在财报里，谁都预测不到。
**English:** Because most banks barely move. 56% changed by less than 0.1 point, so "no change" is almost exact for them. Squared-error models predict a little change for every bank and lose a little on each one. The big jumps, 8% of banks, come from things like one large loan going bad, which quarterly balance sheets do not show.

### ⭐ A2. 1.2% 的改进有意义吗？
**大白话：** 是真的（置信区间 0.7%–1.7% 不包含 0，7 个季度赢 6 个，回测 18 个季度赢 15 个），但实际用处小。更重要的是学到的东西：训练用的损失函数要和评估指标一致。
**English:** It is real: the 95% interval is 0.7% to 1.7%, it won 6 of 7 test quarters and 15 of 18 backtest quarters. But it is small in practice. The more useful lesson is to train on the loss you are judged on.

### ⭐ A3. 为什么用绝对误差（MAE）训练的模型赢了，平方误差的输了？
**大白话：** 平方误差特别惩罚大错误，所以模型会为了少数大跳升的银行，给所有银行都预测一点变化。绝对误差相当于预测「中位数」，对大多数不动的银行就预测「不动」。
**English:** Squared error punishes big errors most, so the model predicts some change for everyone to reduce the few large misses. Absolute error targets the median, so for the many stable banks it predicts almost no change: 46% of banks get a near-zero forecast.

### ⭐ A4. 你们怎么防止数据泄漏（用到未来的数据）？
**大白话：** 四件事：按时间切分不随机切；特征只用过去的季度；TF-IDF 只在训练季度上拟合；预测时点设在季度结束后 60 天（这时报表已公开）。还有自动测试检查。
**English:** Four things. We split by time, never at random. Features use only past quarters. TF-IDF is fitted on training quarters only. And we forecast 60 days after quarter end, when the Call Reports are public. Automated tests check the time order.

### ⭐ A5. 只有 22 个季度，能得出什么结论？
**大白话：** 只能说「在这段时期，文本没有带来可靠的额外信息」，不能说「文本永远没用」，需要更长的历史。
**English:** We can say the text added nothing reliable in this period. We cannot say it never helps; that needs a longer history or bank-specific text.

### A6. 为什么选不良贷款率当目标？为什么不预测银行倒闭？
**English:** Every FDIC-insured bank reports it every quarter, so it is comparable across thousands of banks. Bank failures are very rare in 2021 to 2026, so there would be almost nothing to learn from.

### A7. 哪些特征最重要？
**大白话：** 当前比率和最近一次变化，也就是「均值回归」：高的会往回落。盈利、增长、资本几乎没贡献。
**English:** The current ratio and the most recent change. That is mean reversion: high ratios tend to come back down. Profitability, growth, and capital added little.

### A8. 为什么不用深度学习等更复杂的模型？
**English:** Complexity was not the bottleneck. Most banks barely move, and the big jumps are not visible in the data. Even boosting beat "no change" by only 1 to 2%, so a bigger model would mostly fit noise.

### A9. 你们自己做了什么？AI 做了什么？（如实回答自己的部分）
**大白话：** 研究问题、数据源、目标变量、基准、有无文本的对比，是团队在提案和 11 月报告里定的。Rui 用 Claude 写代码和起草报告；Shiyue 在最终版用 Claude 加了 EDA、回测、测试、仪表盘和 PPT。每个数字都能用代码复现。**说你自己真实做的事**，比如：检查结果、决定加哪些内容、准备演讲。
**English:** Our team chose the questions, data, target, benchmark, and the with/without-text comparison. We used Claude to write and run code and to draft text, and we disclosed that in the report. Every number can be reproduced from the code. My own part was … (say what you really did: checking results, deciding which feedback to address, preparing this talk).

---

## B. Python 编程与工程（Modules 1–3：OOP、虚拟环境、测试、API）

### B1. 你们代码用了面向对象（OOP）吗？
**大白话：** 用了。我们写了几个类，比如 `Clipper`（截断极端值，符合 scikit-learn 的 fit/transform 接口）和 `PeerGroupImputer`（按同类银行中位数填缺失）。
**English:** Yes. For example, `Clipper` in step 8 is a scikit-learn transformer with `fit` and `transform`, so it can sit inside a pipeline. `PeerGroupImputer` in step 11 fills missing values with the median of similar banks.

### B2. `if __name__ == "__main__":` 有什么用？
**大白话：** 文件被直接运行时才执行下面的代码；被别的文件 import 时不执行。这样 `bank_text_tools.py` 里的函数可以被 notebook 导入，而不会自动跑一遍。
**English:** Code under it runs only when the file is executed directly, not when it is imported. That lets our notebook import functions from `bank_text_tools.py` without running the whole script.

### B3. 别人怎么复现你们的环境？
**English:** We list the packages in `requirements.txt`. You create a virtual environment, run `pip install -r requirements.txt`, and then `python code/run_pipeline.py` runs every step in order.

### ⭐ B4. 你们怎么测试代码？
**大白话：** 28 个 pytest 自动测试：行数对不对、目标变量能不能从两个组成部分重新算出来、特征有没有用到未来数据、训练/验证/测试是不是按时间顺序。
**English:** We have 28 automated tests with pytest. They check row counts, that the target can be recomputed from its two parts, that no feature uses future data, and that the splits are in time order. The pipeline runs them first each quarter.

### B5. 数据怎么获取的？用了 API 吗？
**English:** Yes. The FDIC data come from the BankFind Suite API, the macro series from FRED, and the FOMC minutes from the Federal Reserve website. The download functions are in `bank_text_tools.py`.

### B6. 为什么用 Parquet？
**大白话：** Parquet 是列式存储，文件小、读得快、保留数据类型（CSV 会把日期变成字符串）。
**English:** Parquet is a columnar format: smaller files, faster reads, and it keeps data types, unlike CSV. We save the cleaned bank panel as Parquet.

### B7. 仪表盘用什么做的？
**English:** Plotly, in one self-contained HTML file. It shows the watchlist for each quarter, each bank's supporting indicators, the backtest, and the FOMC sentences behind the text measures.

---

## C. 数据准备（Modules 4–6：数据剖析、缺失值、异常值）

### ⭐ C1. 你们怎么处理缺失值？试了高级方法吗？
**大白话：** 试了九种：中位数、KNN、迭代插补（MICE 类）、同组中位数、k-means 聚类、缺失指示变量等。方法：把已知值藏起来，再填回去，看谁最准。KNN 最准（误差 0.086，中位数 0.182），但对预测几乎没影响，因为测试数据几乎没有缺失。
**English:** We compared nine methods, including KNN, iterative imputation, peer-group medians, and k-means clusters. We hid known values using the real missing pattern and filled them back. KNN was most accurate, error 0.086 versus 0.182 for the median. But forecasts barely changed, test MAE 0.2952 to 0.2965, because the test data have almost no missing values.

### C2. 缺失是随机的吗（MCAR / MAR / MNAR）？
**大白话：** 不是完全随机。波动率缺失的 99.2% 在 2021 年前三季度，因为还没有四个季度的历史。缺失取决于时间，不取决于银行好坏，接近 MAR（随机缺失，取决于已观测的变量）。
**English:** Not completely at random. 99.2% of missing volatility is in 2021 Q1 to Q3, because four quarters of history did not exist yet. It depends on time, which we observe, not on the bank's condition, so it is closest to missing at random.

### ⭐ C3. 「伪装的零」（disguised zeros）是什么？
**大白话：** 贷款为 0 的银行，API 把不良率显示成 0，但其实是「没法算」（0÷0）。2,004 条，我们设成缺失。修正后季度变化的偏度从 −5.1 变成 +4.25。
**English:** When a bank has zero loans, the API reports the ratio as 0, but it is really undefined. That happened in 2,004 records. We set them to missing, and the skew of the quarterly change flipped from minus 5.1 to plus 4.25.

### ⭐ C4. 异常值你们删了吗？为什么？
**大白话：** 没删。我们查了原因：都是真实银行（特殊业务模式、真实的信贷问题、并购后扩张），不是数据错误。而且它们下季度变化 0.79 个点，其他银行 0.27，对监控很重要。
**English:** No. We checked why they were flagged: specialized business models, real credit problems, or sudden growth after a merger. They are real banks, not errors. And they matter: next quarter they moved 0.79 points on average versus 0.27 for others.

### C5. 用了哪些异常值方法？区别？
**大白话：** 单变量：Z 分数（假设正态，我们数据太偏不适合）、IQR（看四分位距）。多变量：Isolation Forest（随机切分，越容易被孤立越异常）、LOF（和邻居比密度）、KNN 距离、DBSCAN（密度聚类，不属于任何簇的是噪声）。
**English:** For single variables, IQR rather than z-scores, because z-scores assume roughly normal data and ours is very skewed. For combinations of features, Isolation Forest, Local Outlier Factor, distance to the nearest neighbors, and DBSCAN. 35 banks were flagged by all four.

### C6. 异常值（outlier）和有影响力的观测（influential observation）有什么区别？
**大白话：** 异常值是「值很奇怪」；有影响力的点是「删掉它模型会明显变」。不一定是一回事。我们用树模型和绝对误差，对单个极端点不敏感，还对特征做了截断（Clipper）。
**English:** An outlier has an unusual value; an influential observation changes the fitted model a lot if removed. They are not always the same. We reduced influence by clipping features and using tree models and absolute error, which are robust to extreme points.

### C7. 你们做数据缩放（scaling）或对数变换了吗？
**English:** Yes. Linear models used standardized features. We also tried a log target, as suggested in feedback, but it was 11 to 12% worse than persistence, because it changes what the model optimizes. Tree models do not need scaling.

---

## D. 探索性分析与统计（Modules 6–8：相关、关联、假设检验）

### ⭐ D1. Pearson 和 Spearman 有什么区别？为什么你们用 Spearman？
**大白话：** Pearson 看直线关系，容易被极端值带偏；Spearman 看排名，更稳健。资产增长和存款增长 Spearman 0.81，Pearson 接近 0，就是少数极端银行把 Pearson 拉坏了。
**English:** Pearson measures linear association and is driven by extreme values. Spearman uses ranks, so it is robust. Asset growth and deposit growth have a Spearman of 0.81 but a Pearson near zero, because a few extreme banks dominate Pearson.

### D2. 相关（correlation）、关联（association）、协方差（covariance）区别？
**English:** Covariance shows the direction of joint movement but depends on units. Correlation scales it to minus 1 to 1. Association is the broader idea, also for categorical variables; we used Cramér's V for those, and it was at most 0.07.

### D3. Cramér's V 和 Kruskal–Wallis 是干什么的？
**大白话：** Cramér's V：两个分类变量的关联强度（0 到 1）。Kruskal–Wallis：比较多组的中位数是否不同，不要求正态，适合我们偏态的数据（比如不同规模组的变化是否不同）。
**English:** Cramér's V measures association between categorical variables, from 0 to 1. Kruskal–Wallis compares groups without assuming normality, which suits our skewed data, for example changes across size groups.

### ⭐ D4. 40 次检验只有 1 次显著，怎么解释？「不显著」等于「没有关系」吗？
**大白话：** 5% 显著性水平下，40 次随机检验本来就会有约 2 次偶然显著，所以 1 次等于运气。我们说的是「无法拒绝原假设」，不是「证明没有关系」。40 = 5 个文本指标 × 4 个银行组 × 2 个预测期。
**English:** At the 5% level, 40 tests would give about two significant results by chance alone, so one is what luck gives, and its sign was opposite to our hypothesis. We "fail to reject" the null; that does not prove there is no relationship. The 40 tests are 5 text measures times 4 bank groups times 2 horizons.

### D5. 什么是伪相关？你们怎么处理？
**大白话：** 两个变量都跟着同一个慢趋势走，看起来高度相关，其实没因果。原始相关中位数 0.46，改用季度变化后降到 0.09；再控制行业趋势和宏观变量。还用「旋转检验」（把文本序列在时间上平移）保留慢趋势来算 p 值。
**English:** Both series followed the same slow cycle, so raw correlations looked strong, median 0.46. Using quarter-to-quarter changes dropped it to 0.09. We also controlled for the sector trend and macro data, and used a rotation test that shifts the text series in time to keep its slow pattern.

### D6. 置信区间怎么来的？
**English:** By bootstrap: we resampled banks 2,000 times and recomputed the MAE difference each time. Resampling banks, not rows, keeps each bank's quarters together.

### D7. 关联还是因果？
**English:** Association only. We did not run an experiment or a causal design, so we say the text is associated with the cycle, not that it causes credit changes.

---

## E. 建模（Modules 8–11：监督/无监督、树模型、GLM、梯度下降、评估）

### E1. 你们用了监督学习还是无监督学习？
**English:** Both. Supervised for the forecasts and the classifier. Unsupervised for outlier detection, Isolation Forest, LOF, DBSCAN, and for k-means clusters in imputation.

### E2. 为什么用基准（baseline）？persistence 是什么？
**English:** Persistence says next quarter equals this quarter. It is free, so any model must beat it to be useful. In our data it is very strong because most banks barely move.

### ⭐ E3. 为什么按时间切分而不是随机交叉验证？
**大白话：** 随机切分会让模型「看到未来」，而且同一季度的银行面对相同的经济环境，会互相泄漏信息。
**English:** A random split lets the model learn from the future, and banks in the same quarter share the same conditions, which leaks information. So we train on 2021 to 2024, tune on 2025, and test once on 2026.

### ⭐ E4. 什么是回测（backtesting）？你们怎么做的？
**大白话：** 滚动窗口：在过去每个季度，只用当时已知的数据训练，预测下一季度，看模型在不同时期是否稳定。18 个季度赢 15 个，平均 +2%。2023 年危机期间分类器和按比率排序一样（都是 16%）。
**English:** A rolling-origin backtest: for every quarter from 2022 to 2026 we retrained with only the data known then and predicted the next quarter. That gives 18 out-of-sample quarters. The model beat "no change" in 15, by 2% on average.

### E5. 树模型和线性模型的区别？
**English:** Trees split the data by thresholds, capture nonlinear effects and interactions, and need no scaling. Linear models like ridge and lasso assume additive linear effects; ridge shrinks coefficients, lasso can set some to zero.

### E6. GLM / 两段式模型是什么？
**大白话：** 两段式：第一段预测「会不会有不良贷款」（0 还是正数），第二段预测「有的话多少」。适合有很多 0 的数据。我们试了，比 persistence 差 11%–12%。
**English:** A two-part model first predicts whether the ratio is zero, then how large it is if positive. It suits data with many zeros. We tried it, but it was 11 to 12% worse than persistence.

### E7. 梯度下降 / boosting 是什么？
**大白话：** 梯度下降：沿着误差下降最快的方向一步步调参数。Gradient boosting：一棵棵加小树，每棵树修正之前的错误（拟合损失函数的负梯度）。损失函数选平方误差还是绝对误差，决定了它往哪个方向修。
**English:** Gradient descent updates parameters step by step in the direction that reduces the loss fastest. Gradient boosting adds small trees one at a time, each fitting the errors of the previous ones. The loss we choose, squared or absolute error, decides what it corrects, and that choice made the difference for us.

### E8. 怎么调参？
**English:** On the 2025 validation quarters only, then we tested once on 2026. The test set was never used to choose settings.

### ⭐ E9. 混淆矩阵、第一类和第二类错误？
**大白话：** 第一类错误 = 误报（标了但没恶化）；第二类错误 = 漏报（没标但恶化了）。前 100 名：精确率 25%，召回率 7%，误报少漏报多。筛查阈值：召回率 63%，但每季度要标约 1,500 家。银行监控里漏报通常代价更大。
**English:** A Type I error is a false alarm, a flagged bank that did not deteriorate. A Type II error is a missed bank. With a top-100 list, a quarter of flagged banks deteriorate, but we catch only 7%. A screening cut-off catches 63% but flags about 1,500 banks. Missing a problem bank usually costs more, so the cut-off should come from review capacity and costs.

### ⭐ E10. 为什么 50% 阈值一家都不标？类别不平衡怎么处理？
**English:** Only 8% of banks deteriorate, so predicted probabilities rarely pass 50%. We chose cut-offs by capacity, top 100, or by F1, and evaluated with precision at K and average precision. Class weights in training did not improve the ranking.

### E11. 为什么用 precision@K 而不是准确率（accuracy）？
**English:** With 8% positives, predicting "no" for every bank gives 92% accuracy and is useless. Analysts review a fixed number of banks, so the share of real problems in the top K is what matters.

### E12. AUC 低于 0.5 是什么意思？
**English:** The regression forecasts ranked worse than random, AUC 0.43 to 0.45, because they expect high-ratio banks to improve, but those are also the banks most likely to jump. That is why we built a separate classifier for the event.

### E13. 为什么「大幅恶化」定义成上升 0.5 个百分点？
**English:** It is the 95th percentile of quarterly changes, it more than doubles the median bank's ratio of 0.32%, and it gives a list of about 350 banks a quarter, which is a realistic review load.

### E14. 模型校准（calibration）检查了吗？
**English:** Yes. The classifier under-predicts the event rate in recent quarters because the rate doubled from 3.8% to 8.2%. That is concept drift, so it should be recalibrated every quarter.

---

## F. 文本分析（Module 12：BoW、TF-IDF、词向量、Transformer、RAG）

### ⭐ F1. 你们用了哪些文本方法？为什么三种？
**大白话：** 词典计数（透明、可解释）、FinBERT（理解上下文的 transformer 模型）、TF-IDF（数据驱动，不需要人定词表）。三种结论一致，结果更可信。
**English:** Dictionaries, which are transparent; FinBERT, a transformer that reads context; and TF-IDF, which is data-driven. All three gave the same conclusion, so the result does not depend on one method.

### F2. BoW、TF-IDF、词向量（embedding）、transformer 区别？
**English:** Bag of words counts words. TF-IDF down-weights words common in every document. Embeddings map words to vectors so similar words are close. Transformers like FinBERT read the whole sentence, so "not weak" is handled in context.

### F3. 词典方法怎么处理否定和语境？
**English:** We added a negation rule, so "not uncertain" is not counted, and a price rule, so "inflation slowed" is not counted as economic weakening.

### F4. 文本标签验证了吗？
**大白话：** 第一次检查是 AI 助手标的 60 句（不确定性和信贷的精确率 90%，经济走弱 71%）。两名组员独立人工审核 240 句的材料已准备好，但写报告时没完成；FinBERT 标签没验证。主要结论对五个指标都成立。
**English:** Partly. The first check used 60 sentences labeled by an AI assistant: 90% precision for uncertainty and credit, 71% for weakening. A human review of 240 sentences was prepared but not finished, and FinBERT is not validated. Our main result holds for all five text measures.

### F5. 为什么只用纪要里的「经济展望」那一节？
**English:** That section is where participants discuss the economy and credit. Other sections describe procedures or market operations, which would add noise.

### F6. 你们考虑过 RAG 或大语言模型吗？
**English:** Not for the main analysis. With only 22 quarterly observations, a richer text model cannot fix the small sample. The next step would be bank-specific text, like annual reports or enforcement actions, where an LLM or RAG could help extract signals per bank.

### F7. TF-IDF 分数怎么避免泄漏？
**English:** It was fitted on the 15 training quarters only, then applied to later quarters.

---

## G. 数据工程与部署（Modules 13–14：ETL/ELT、Medallion、漂移、DAG、CI/CD）

### ⭐ G1. ETL 还是 ELT？
**English:** ETL. We transform in Python before loading into the modeling tables. Because we keep the raw Bronze layer, we could also work ELT-style and re-transform later.

### ⭐ G2. Medallion 架构是什么？你们怎么用的？
**English:** Bronze is raw data kept as received. Silver is cleaned and standardized, our cleaned bank panel saved as Parquet. Gold is the modeling table, one row per bank and quarter with features from past quarters. Outputs are the watchlist, report, and dashboard.

### G3. DAG 是什么？
**English:** A directed acyclic graph: each step depends on earlier steps and there are no loops. `run_pipeline.py` runs the steps in that order, and `--from` restarts from a given step.

### ⭐ G4. 数据漂移和概念漂移？你们发现了吗？
**大白话：** 数据漂移 = 输入特征的分布变了；概念漂移 = 输入和输出的关系变了。数据漂移低：只有权益/资产比 PSI 0.13（0.1–0.25 属于中等）。概念漂移有：大幅上升比例从 3.8% 翻倍到 8.2%。
**English:** Data drift is a change in the inputs; concept drift is a change in how inputs relate to the outcome. Data drift was low: only equity to assets shifted, PSI 0.13. But there is concept drift: the sharp-rise rate doubled from 3.8% to 8.2%, so we recommend retraining and recalibrating every quarter.

### G5. 批处理还是流处理？
**English:** Batch. The FDIC publishes once a quarter, so a quarterly batch run is enough; streaming would add cost without benefit.

### G6. 用了 Docker 或 CI/CD 吗？
**大白话：** 没用 Docker。我们有 requirements.txt + 一条命令的管道 + 自动测试，这是 CI/CD 的基础；下一步可以加 GitHub Actions 每次提交自动跑测试，或打包成 Docker。
**English:** Not Docker yet. We have pinned requirements, a one-command pipeline, and automated tests, which are the base for CI/CD. The next step would be GitHub Actions to run the tests on every push, and a Docker image for the scheduled quarterly run.

### G7. 数据融合（data fusion）是什么？你们怎么合并三个来源的？
**English:** We joined data at different levels: bank-quarter FDIC records, quarterly macro averages, and minutes grouped by release quarter. All were aligned to the prediction point, so each row only uses information available 60 days after quarter end.

### G8. 季度运行时具体怎么做？
**English:** When new FDIC data come out, about 30 to 35 days after quarter end, one command reruns the pipeline: tests first, then drift checks, retraining, the new watchlist, and the updated dashboard.

---

## H. 难题 / 挑战性问题

- **"你们的结果是负面的，这个项目有什么价值？"**
  *A negative result is useful: it tells analysts not to pay for complex models or text features that do not beat a free benchmark, and it shows how to evaluate a watchlist properly.*
- **"如果重做，你们会改什么？"**
  *Use a longer history, the data versions first published at each date, and bank-specific text such as annual reports.*
- **"老师建议的对数目标和两段式模型为什么更差？"**
  *They change what the model optimizes. Back on the original scale they predict changes for stable banks, which persistence gets exactly right. We report them honestly.*
- **"PPT 上 27% 和 25% 为什么不同？"**
  *The 25% comes from a refit of the same classifier under a different scikit-learn version; the conclusion is the same.*
- **"2023 年硅谷银行倒闭，你们模型为什么没预警？"**
  *Those failures came from deposit runs and interest-rate losses, not bad loans, so our target, the noncurrent loan ratio, did not show them.*
