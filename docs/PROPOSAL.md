# Project proposal: predicting the popularity band of GitHub repositories

Written on 2026-12-24 and committed before any repository data were collected.
The target, the thresholds, the sampling plan and the stopping rule below are fixed from this point on.

> **Amended six times.** The sample is now a fixed 60 days, see [Amendment 1](#amendment-1-2026-12-24). Rules for the split, cleaning and inference are in [Amendment 2](#amendment-2-2026-12-24). Rules for clustering and classification are in [Amendment 3](#amendment-3-2026-12-25), with a correction of the repeated folds in [Amendment 4](#amendment-4-2026-12-25). Rules for the anomaly detection are in [Amendment 5](#amendment-5-2026-12-25). [Amendment 6](#amendment-6-2026-12-28) comes from a final review after all results were known. The original text below is unchanged.

## 1. Research question

Can the characteristics of a GitHub repository predict its popularity band?

**Unit of analysis:** one repository. Each row describes one repository, observed once, at collection time.

## 2. Target

`popularity_band` is derived from the repository's star count (`stargazers_count`).

| Band | Stars at collection time |
|---|---|
| low | 10 to 99 |
| medium | 100 to 999 |
| high | 1,000 or more |

**How and when it is known.** The star count arrives in the same API response as the predictors, so the target is known at collection time. The task is therefore to classify the current state of a repository from its current characteristics. It is not a forecast of future stars.

**Why these thresholds**

- Star counts are expected to be strongly right-skewed. Powers of ten put each boundary one order of magnitude above the last, which matches a logarithmic scale and is easy to interpret.
- The boundaries are round numbers chosen in advance, so they cannot be tuned to the sample.
- The floor of 10 stars defines the population. Below it, a few people can change the count, and most GitHub projects are personal and inactive [1].
- Stars are a meaningful signal of popularity: in a survey of 791 developers, three out of four said they consider stars before using or contributing to a project [2].
- The known cost is class imbalance. We expect few repositories in the high band. This is why the stopping rule includes a minimum number of high repositories and why macro F1 is the main metric.

## 3. Population and time window

Public repositories that are not forks, were created from 2019-01-01 to 2025-12-31 (UTC), and have at least 10 stars when collected.

Archived repositories, templates and mirrors belong to the population. Private, deleted and hidden repositories cannot be observed.

## 4. Sampling plan

The design is a cluster sample. The sampling unit is a calendar day in UTC, and the window contains 2,557 days.

1. **Draw.** Sixty distinct days are drawn at random with seed 42, in blocks of seven. Each block holds one random day from every year, in random order. All sixty days are listed in Appendix A.
2. **Order.** Days are collected in the drawn order.
3. **Complete days.** Every matching repository created on a sampled day is requested, not only the first page or the most starred ones.
4. **Stopping rule.** The rule is checked only after a day is complete. Collection stops as soon as the sample holds at least 5,000 distinct repositories **and** at least 150 high repositories. It also stops after 60 days, whatever the counts are.
5. **Shortfall.** If 60 days do not meet both minimums, the shortfall is reported. The thresholds do not change.

**Why whole days.** The Search API returns at most 1,000 results per query, so the population cannot be listed directly. Lists of the most starred or most recently updated repositories would be biased. Taking every match on random days gives each repository a nearly equal chance of selection.

**Why one day per year in each block.** We expect the minimums to be met well before 60 days. With so few days, a simple random draw can miss a whole year. Balancing by year prevents this and keeps selection chances nearly equal, because all years have almost the same length.

**Why these minimums.** Five thousand records is five times the course minimum. With 150 high repositories, a 20% test set holds about 30 of them and each validation fold about 24.

**Known side effects**

- Repositories created on the same day share the same age and are not independent. Section 7 handles this in validation.
- Stopping depends partly on the number of high repositories, which can slightly inflate their estimated share.

## 5. Source and collection

- **Source:** GitHub REST API, `GET https://api.github.com/search/repositories`, API version `2026-03-10`.
- **Query:** `is:public stars:>=10 created:<day>T00:00:00Z..<day>T23:59:59Z`. Search excludes forks by default, and the collector also checks the `fork` field.
- **Large days:** if a query matches more than 1,000 repositories, the day is split into shorter hour ranges.
- **Pacing:** one request at a time and at most 25 searches per minute. The documented limit is 30.
- **Blocking:** the collector stops on HTTP 403 or 429 and records the earliest time it may resume.
- **Terms, privacy and robots.txt:** see `docs/ETHICS.md`.

**Feasibility.** If all sixty days were needed and each filled ten pages, the plan would take 600 requests, or about 24 minutes at this pace.

## 6. Expected fields

| Field | Type | Role |
|---|---|---|
| `age_days` (from creation and collection time) | numeric | predictor |
| `size_kb` | numeric | predictor |
| `days_since_push` | numeric | predictor, tested for leakage |
| `n_topics` | numeric | predictor |
| `description_length` | numeric | predictor |
| `language` | categorical | predictor |
| `license` | categorical | predictor |
| `owner_type` | categorical | predictor |
| `has_homepage` | categorical | predictor |
| `has_wiki` | categorical | predictor |
| `stars` | numeric | source of the target, never a predictor |
| `forks`, `open_issues` | numeric | excluded from the main model, used in the anomaly extension |
| `archived` | categorical | description only |
| `repo_id` | identifier | duplicate removal only |
| `collected_at`, `query` | metadata | provenance |

Repository names, owner names and description text are never stored.

## 7. Analysis plan

- **Hypothesis test.** H0: organization-owned and user-owned repositories have the same star distribution. H1: the distributions differ. Two-sided Mann-Whitney U test, alpha 0.05, with the rank-biserial correlation as effect size.
- **Confidence interval.** 95% interval for the difference between the shares of high repositories owned by organizations and by users.
- **Clustering.** K-means and Ward hierarchical clustering, without the target or stars.
- **Classification.** A baseline, logistic regression, random forest and histogram gradient boosting. Models are chosen by cross-validated macro F1, and the test set is used once.
- **Validation.** An 80/20 split and five folds, both stratified by band and grouped by creation day. Repositories created on the same day always stay on the same side.
- **Extension.** Anomaly detection with Isolation Forest and Local Outlier Factor.

## 8. Risks and limitations

| Risk | Response |
|---|---|
| **Leakage.** Forks and open issues reflect the same attention as stars. | They are excluded from the main model. |
| **Reverse causality.** A popular repository may be updated more often, and its topics, description, homepage, license or owner may change after it becomes popular. | Results are reported as associations. Cross-validation is repeated without `days_since_push`. |
| **Few distinct ages.** The number of sampled days limits the number of distinct ages. | Validation is grouped by day, and the number of days is reported with every result about age. |
| **Unequal exposure.** Older repositories had more time to collect stars. | Age is a predictor and is discussed as a confounder. |
| **Class imbalance.** | Macro F1, per-class metrics and a baseline. |
| **Survivorship.** Deleted repositories are missing. | Stated as a limit on generalization. |
| **Imperfect popularity measure.** Research has found large numbers of suspected fake stars [3]. | Stars are treated as a noisy signal. No repository is accused of having fake stars. |
| **Incomplete search results.** The API may time out or omit matches. | Reported totals are compared with received records, and gaps are logged. |
| **Repeated owners.** One owner may appear on several sampled days. | Owner identity is not stored for privacy, so this cannot be measured. |

## Appendix A. The sixty days in collection order

Drawn with Python's `random.Random(42)`; see `draw_days` in `src/sampling.py`.

```text
 1-7   2019-11-24 2024-06-25 2020-10-06 2021-09-16 2025-10-10 2022-04-23 2023-05-23
 8-14  2022-08-18 2021-11-05 2025-05-31 2024-11-05 2019-02-27 2020-02-14 2023-03-21
15-21  2020-10-29 2024-05-15 2021-01-14 2019-01-13 2023-04-21 2022-10-29 2025-11-18
22-28  2020-08-04 2022-05-23 2024-01-23 2021-10-15 2023-06-22 2019-05-21 2025-11-13
29-35  2025-07-05 2019-05-06 2020-01-17 2024-08-23 2023-02-22 2021-04-12 2022-01-04
36-42  2019-04-25 2020-01-16 2023-02-17 2021-11-29 2025-10-23 2024-10-01 2022-03-23
43-49  2024-03-04 2022-12-24 2020-02-17 2021-12-26 2019-03-13 2025-04-09 2023-07-14
50-56  2024-07-12 2023-02-19 2022-08-05 2025-12-27 2020-04-21 2019-02-22 2021-10-07
57-60  2023-07-03 2022-06-24 2019-12-13 2025-02-05
```

## References

1. E. Kalliamvakou et al. "The promises and perils of mining GitHub." MSR 2014, pp. 92-101. https://doi.org/10.1145/2597073.2597074
2. H. Borges and M. T. Valente. "What's in a GitHub Star? Understanding Repository Starring Practices in a Social Coding Platform." Journal of Systems and Software 146, 2018, pp. 112-129. https://doi.org/10.1016/j.jss.2018.09.016
3. H. He et al. "Six Million (Suspected) Fake Stars in GitHub: A Growing Spiral of Popularity Contests, Spams, and Malware." ICSE 2026. https://arxiv.org/abs/2412.13459
4. GitHub. "REST API endpoints for search." https://docs.github.com/en/rest/search/search (accessed 2026-12-24)

## Amendment 1 (2026-12-24)

Committed before any repository from days 15 to 60 was requested. The sections above are the original plan and stay unchanged, so both versions can be compared.

**Status before this change.** The original stopping rule was met after 14 days. The sample held 8,605 repositories: 7,345 low, 1,110 medium and 150 high.

### What changes

| Topic | Original plan | Amended plan |
|---|---|---|
| Sample size | Stop once 5,000 repositories and 150 high repositories are reached, after at most 60 days | All 60 days of Appendix A, whatever the counts are |
| Confidence interval | No method named | Cluster bootstrap that resamples whole days, not single repositories |
| Cross-validation | Stratified folds grouped by creation day | The same, and results from plain stratified folds are reported next to it |
| Ward clustering and silhouette | All rows | A random subsample of 5,000 rows, drawn with seed 42, if all rows need too much memory. The report will say where it is used |

The question, population, target, thresholds, seed, order of days, predictors and hypothesis test stay the same. The first 14 days are kept and are not downloaded again.

### Why

1. **Too few clusters for age.** Repositories created on the same day have the same age, so 14 days give only 14 distinct ages.
2. **A small high band.** With 150 high repositories, a 20% test set holds only about 30 of them.
3. **A stopping rule tied to the target.** Collection stopped on the day that brought the number of high repositories to the minimum, which can inflate their estimated share. A fixed number of days avoids this.

### What was known at this point

- The decision was based on the number of days and on the class counts, and on nothing else.
- _Clarification added after this amendment was committed:_ the class counts were also visible per day, because the collection log listed the number of high repositories for each of the 14 days.
- The raw table had also been checked for validity: row counts, missing values, value ranges, description lengths, and counts by year, owner type and license.
- No relationship between a predictor and the target had been examined. No exploratory analysis, statistical test or model had been run.
- Sixty days was already the upper limit of the original plan, and the list of days was already public. The new days could not be chosen to favour a result.

### Added limitation: repositories form clusters by day

Repositories created on the same day share their age and the events of that day, and some may share an owner. They are not independent, so the data hold less information than the number of rows suggests. Intervals and validation therefore work with whole days.

## Amendment 2 (2026-12-24)

Committed before the cleaned table, the train/test split and any exploratory analysis exist. The sections above stay unchanged.

The question, population, target, thresholds, sample, predictors, hypothesis test and main metric stay the same. This amendment fixes details that the plan left open.

### Split

| Topic | Rule |
|---|---|
| Timing | The split is made before exploratory analysis, and the list of days is stored in `data/processed/split_days.csv` |
| Method | `StratifiedGroupKFold` with five folds, shuffling and seed 42, grouped by creation day. The first fold is the test set, whatever it looks like |
| Decisions that learn from data | Feature selection, transformations and merging of categories use the training days only |
| Whole sample | Descriptive statistics, the planned hypothesis test and the planned confidence interval use all 60 days |

### Cleaning

| Topic | Rule |
|---|---|
| `age_days`, `days_since_push` | Difference between UTC calendar dates, in whole days. With fractions of a day, almost every repository would have its own age, and the 60 day clusters would be hidden |
| Empty license | Becomes `No license`. GitHub found no license file, which is an observation and not a missing value. `NOASSERTION` stays separate, because there a license exists |
| Empty language | Becomes `None detected`, for the same reason |
| `Vim script`, `Vim Script` | Unified as `Vim Script`, the current name |
| `pushed_at` before `created_at` | The row stays and is marked with `pushed_before_created` |
| Repositories that look empty | Marked with `is_empty_like`: at most 1 KB, no language, license, topic or description, and owned by a user. They stay in the data. The main results are given with and without them. The mark is never a predictor |
| Extreme values | Kept. No row is removed because a value is unusual |

### Preparation for models

| Topic | Rule |
|---|---|
| `size_kb`, `description_length` | `log1p` |
| Other numeric predictors | `log1p` if it brings the skewness on the training days closer to zero, otherwise unchanged |
| Rare levels of `language` and `license` | Levels with less than 1% of the training rows are merged. The encoder learns them inside each training fold |
| Predictors without variation | Dropped if one value covers more than 99% of the training rows |

**Why 1%.** The high band holds 1.7% of the repositories. A level with 1% of about 30,000 training rows has about 300 rows and is expected to hold about five high repositories. Below that, the band shares of a level are mostly noise.

### Inference

The p-value of the Mann-Whitney U test assumes independent rows, and repositories created on the same day are not independent. Two things are added:

- A 95% interval for the rank-biserial correlation from a cluster bootstrap that resamples whole days: 10,000 resamples, seed 42, percentile method. The interval for the difference in high shares uses the same resamples.
- The conclusion rests on the size of the effect and its interval, not on the p-value.

### What was known at this point

- These rules come from checks of validity: value ranges, empty cells, spelling of categories, order of dates, and groups of rows that look alike.
- Band counts by year and by day were known from the collection log.
- At this commit, the repository contains no plot, test or model that relates a predictor to the target.

## Amendment 3 (2026-12-25)

Committed before any clustering or classification result exists. The sections above stay unchanged.

The question, population, target, thresholds, sample, split, predictors, transformations and main metric stay the same. This amendment fixes how clusters and models are chosen and reported.

### The split stays as it is

The test set has no day from 2019 and five of the nine days from 2025. We keep it and do not draw a new one:

- The exploratory analysis has already looked at relationships between the predictors and the target on the training days. A new split would move some of these days into the test set, which would then no longer be unseen.
- The rule "first fold, whatever it looks like" was fixed in advance. Drawing again after seeing the result would be a choice.

The cost is that the test result says little about 2019. Results by year therefore come from cross-validation on the training days, which cover every year.

### Clustering

| Topic | Rule |
|---|---|
| Rows | The 48 training days, so that the test days stay unseen until the final evaluation |
| Features | The five numeric predictors with the transformations of Amendment 2, then standardised. Distance: Euclidean |
| Categories | Used only to describe finished clusters |
| Popularity | Clusters are **not** compared with the popularity band, stars, forks or open issues. The course handout requires the instructor's approval for such a comparison |
| K-means | k = 2 to 10, ten starts, seed 42 |
| Choice of k | The highest mean silhouette over all training rows. If several values of k lie within 0.01 of the highest, the smallest of them is used. The elbow curve is shown and discussed, but it does not decide |
| Second method | Ward linkage on a random subsample of 5,000 training rows (seed 42), because the distances between all rows need several gigabytes of memory. The dendrogram is cut at the same k and compared with K-means through the adjusted Rand index (ARI) |
| PCA | Two components, fitted on the standardised features. For display only |
| Profiles | Medians and quartiles on the original scale, and shares of the categories |
| Stability | For every k: ARI between the main result and 20 runs with other seeds and a single start each, and ARI between the main result and 100 bootstrap resamples of whole days. The scaler and K-means are fitted on each resample and then applied to all training rows |
| Sensitivity, at the chosen k | ARI with the main result after (1) adding `owner_type`, `has_homepage` and `has_wiki` as standardised 0/1 columns, (2) scaling by median and IQR instead of mean and standard deviation, (3) leaving out each feature in turn, (4) leaving out the empty-like rows |

**Zero or not zero.** Many repositories have no topic or no description, so clusters could simply repeat this fact. We compare the clusters with the four groups formed by "has topics" and "has a description". A rule that knows only these two facts assigns each group to its most frequent cluster. If this rule places at least 90% of the repositories in their cluster, we write that the clusters are only a division into zero and not zero. The result is reported in any case, next to the share of the largest cluster.

### Classification

| Topic | Rule |
|---|---|
| Rows | The 48 training days until the model is chosen and committed |
| Baselines | `most_frequent` and `stratified` |
| Preparation | The pipeline of Amendment 2 for all models, fitted inside each training fold |
| Search | Every combination of the grid below, `StratifiedGroupKFold` with five folds grouped by day, seed 42. The highest mean macro F1 wins. The grid is not extended afterwards. If the best value lies at the edge of the grid, the report says so |
| Final comparison | The best setting of each model and both baselines, `StratifiedGroupKFold` with five folds, repeated with seeds 1, 2 and 3. The folds are not balanced by year, so one repetition could be a lucky draw. The years in each fold are reported |
| Choice of the model | The highest mean macro F1 over these 15 folds |
| Next to it | Plain `StratifiedKFold` with the same settings and seeds. It is reported and never used for a choice |

| Model | Grid |
|---|---|
| Logistic regression | `alpha` 0.1, 1, 10, 100, 1000 (the inverse of `C`); `class_weight` none or balanced |
| Random forest, 300 trees | `min_samples_leaf` 1, 5, 20; `max_features` "sqrt" or 0.3; `class_weight` none or balanced |
| Histogram gradient boosting | `learning_rate` 0.03 or 0.1; `max_iter` 100 or 300; `max_leaf_nodes` 15 or 31; `class_weight` none or balanced |

Early stopping of the gradient boosting is switched off. It would set aside random validation rows from the same days as the training rows.

**What is reported**

- Accuracy, macro F1, weighted F1, and precision, recall and F1 for each band, as mean and standard deviation over the folds. A band that is never predicted gets a precision of 0.
- Precision-recall curve and average precision for the high band against the other two, with the share of high repositories as the reference line.
- Training time: median of five fits on one training fold, measured while nothing else is running.
- The final comparison repeated without `days_since_push`, with the same settings and seeds. This shows how much the models depend on it. It does not change the list of predictors.
- For the chosen model, predictions for the held-out folds by creation year, and without the empty-like rows.
- Permutation importance of the chosen model on the held-out folds: drop in macro F1 when one raw column is shuffled, ten shuffles in each of the 15 folds. It describes the model and shows no causes.
- Error patterns: which bands are confused, and how far wrong predictions are from a band limit. Stars are used here only after the prediction, to describe errors.

The settings are searched and compared on the same training days, so the cross-validation scores of the chosen model are slightly optimistic. The test set is there to check this.

### Final test

1. The chosen model and its settings are written to `reports/model/selected_model.json` and committed.
2. Only then is the model fitted on all 48 training days and applied **once** to the 12 test days. The predictions are stored, and every test number is computed from the stored file. The script refuses to run if the choice is not committed or if stored predictions exist.
3. Nothing is changed because of the test result.
4. Every test metric gets a 95% interval from a bootstrap that resamples the 12 test days (10,000 resamples, seed 42, percentile method). With only 12 days, these intervals are rough and may be too narrow.

### What was known at this point

- The exploratory analysis of the training days, including medians and shares by band.
- The planned comparison of owner types used all 60 days, so the relationship between `owner_type` and stars is also known for the test days. No rule above rests on it.
- Run times of the models, measured with a randomly permuted target. No score was computed.
- No clustering has been run on the data, and no model has been fitted to the real target.

## Amendment 4 (2026-12-25)

Committed after the settings search and a first run of the final comparison, and before the comparison is run again. The test days have not been used. This amendment corrects one rule of Amendment 3 that did not do what it was meant to do.

### What went wrong

Amendment 3 repeats the final comparison with seeds 1, 2 and 3, so that one lucky division of the days cannot decide. The first run showed that all three repetitions had **exactly the same folds**.

The reason is the method and not the data. `StratifiedGroupKFold` sorts the days by the spread of their band counts and assigns them one after the other. Its option `shuffle` only changes the order of days with equal spread, and we have no such days. We checked 21 seeds: all give the same division of the 48 training days. The three "repetitions" were one and the same result, copied three times.

The same holds for the train/test split of Amendment 2: all 21 seeds give the same 12 test days. The split stays valid, because its rule was fixed in advance and does not use any result. But it was not a random draw, and the seed had no part in it.

### What changes

| Topic | Amendment 3 | Now |
|---|---|---|
| Folds of the three repetitions | `StratifiedGroupKFold`, seeds 1, 2, 3 | `GroupKFold` with shuffling, seeds 1, 2, 3. Whole days are assigned to the folds at random, so the repetitions really differ |
| Balance of the bands | Enforced by the method | Not enforced. The share of high repositories in each fold is reported. It lies between 1.3% and 2.0% |
| `StratifiedGroupKFold` | Basis of the choice | Reported next to it as a single division of five folds |

Everything else stays: the settings found by the search, the models and baselines, the seeds, the plain stratified folds, and the rule for the choice. The model with the highest mean macro F1 over the 15 folds is chosen, now over 15 folds that differ. Permutation importance, the results by year and the results without `days_since_push` use the new folds too.

### What was known at this point

- The results of the search, which used the same single division.
- From the first run: mean macro F1 of the logistic regression (0.361), the random forest (0.429) and the gradient boosting (0.423), and their confusion matrices. The random forest was ahead by 0.007. The new folds can change this order, and the rule decides whatever comes out.
- The number of days, repositories and high repositories in the new folds. No model has been fitted on them.

## Amendment 5 (2026-12-25)

Committed before any anomaly score exists. The sections above stay unchanged.

The proposal names the extension (anomaly detection with Isolation Forest and Local Outlier Factor) but not its question or its settings. This amendment fixes both. The classification is finished and its test set has been used. Nothing found here changes it.

### Question

**Which repositories have a combination of stars, forks and open issues that is unusual for their age?**

**What "unusual" means here.** Every repository is a point with four coordinates: stars, forks, open issues and age. A repository is unusual if few other repositories lie near that point. The two methods measure this in different ways:

- **Isolation Forest** asks how few random cuts separate the point from all others. It looks at the whole sample.
- **Local Outlier Factor (LOF)** asks how much emptier the surroundings of the point are than the surroundings of its nearest neighbours. It looks at the neighbourhood.

"Unusual" is a statement about position and nothing else. It does not mean wrong, bad, manipulated or especially good. **No repository is said to have fake stars or to cheat.** If the reason for a flag is unknown, the report says that it is unknown.

### Rules

| Topic | Rule |
|---|---|
| Rows | All 60 days. Nothing is predicted, so no rows have to be held back |
| Features | `log1p` of `stars`, `forks` and `open_issues`, and `age_days`, all four standardised. Distance: Euclidean |
| Forks per star | Not a feature, because it repeats two of them. Used only to interpret flagged repositories |
| Isolation Forest | 500 trees, 256 rows per tree (the default), seed 42 |
| LOF | 100 neighbours. Up to 43 repositories agree in all four values, so the number of neighbours has to be clearly larger than 43. Otherwise a repository could have only its own copies as neighbours |
| Flag | The 1% with the highest score of each method, which is 378 repositories. Repositories with the same score as the last one are flagged too. The 1% is a convention and no estimate of how many anomalies exist |
| Main result | Both methods are reported next to each other. Neither is declared the right one |

### Sensitivity and agreement

| Topic | Rule |
|---|---|
| Threshold | 0.5% and 2% next to 1%. The three sets of one method contain each other, so the agreement **between the methods** is compared at each threshold |
| Random seeds | Isolation Forest with seeds 1 to 10. LOF has no random part |
| Neighbours | LOF with 50 and 200 neighbours |
| Measure | Jaccard index of two flagged sets: shared repositories divided by all repositories in either set |
| Chance | Two random sets of sizes a and b out of N rows are expected to share ab/N rows. The Jaccard index that follows from this number is shown next to every observed one |

### Check with artificial anomalies

There are no labels that say which repositories are unusual, so precision and recall cannot be computed. Instead, we break the relationship between stars and the other fields on purpose and see whether the methods notice:

1. Draw 1% of the rows at random (378). Replace the stars of each with the stars of another random repository. Forks, open issues and age stay.
2. Fit both methods again on the changed table, with the main settings, and flag the top 1%.
3. Repeat with 20 seeds.

Reported are the share of changed rows that is flagged, the share of the same rows that was flagged **before** the change, and the area under the ROC curve for changed against unchanged rows (0.5 is chance). Most repositories have few stars, so many exchanges change almost nothing and cannot be found by any method. The results are therefore also given by the size of the change (stars differ by a factor below 3, from 3 to 10, or above 10) and by its direction (more or fewer stars).

This check covers one kind of anomaly that we made ourselves. It does not show that the real flags are correct.

### Review of the flagged repositories

- **All flagged repositories** are described by medians, forks per star, popularity band, owner type and creation year, next to the repositories that are not flagged.
- **Extreme value or unusual combination?** A flagged repository counts as extreme in a single value if its stars, forks or open issues lie in the top 1% of that column. The others were flagged for their combination. Both shares are reported.
- **Empty-like repositories:** the share of the 261 marked rows that is flagged, for each method.
- **Examples**, chosen by rule: for each method the three highest scores, and the three highest scores among the repositories that are not extreme in a single value.
- **Only metadata is used.** No repository is looked up by its ID. The examples show no ID and no creation day, and their values are rounded.

### What was known at this point

- Counts of identical rows in the four fields: 30,512 distinct combinations, and a largest group of 43 rows. 13% of the repositories have no forks and 45% have no open issues.
- From the exploratory analysis: distributions and outlier counts of the single fields, and Spearman correlations of stars with forks (0.63) and open issues (0.35) on the training days.
- Run times of both methods, measured on random numbers.
- No score of either method has been computed on the data.

## Amendment 6 (2026-12-28)

**Written after all results were known, including the final test.** Unlike Amendments 1, 2, 3 and 5, nothing here was planned before the results existed. It records the corrections and additions of a final methodological review.

### What stays the same

The question, population, sample, thresholds, train/test split, preprocessing code (`src/features.py`, `src/modelling.py`), settings, chosen model and stored predictions are unchanged. No model was tuned or fitted again, and the final test was not repeated. Its scores were computed again from the stored predictions and are the same as before.

### Additions (post hoc)

| Topic | What was added | Why |
|---|---|---|
| Comparison of owner types, one vote per day | For every day: the share of high repositories among organizations minus the share among users, and the rank-biserial correlation within the day. A two-sided exact sign test for each. All 60 days, and the 48 training days alone | The p-value of the Mann-Whitney test assumes independent rows. A sign test with one vote per day needs independent days, but not independent rows. Its null hypothesis is that both groups are equally likely to lead on a day |
| Transformations in every fold | The `log1p` rule of Amendment 2 is applied again inside each of the 35 training folds (5 of the search, 15 with whole days, 15 plain stratified), `python -m src.log_rule` | The list was decided once on all 48 training days, so held-out folds were part of the rows behind it. All 35 folds give the same list and the same prepared data |
| Copy for sharing | `data/shared/`, without repository IDs and with dates instead of times, `python -m src.share` | It gives exactly the same analysis table and holds less identifying detail |
| Mix of years, pooled | Macro F1 of the stored held-out predictions, weighted by the years of the test days (0.416, compared with 0.430 without weights) | The averages by year (0.415 and 0.428) are means of yearly scores and in general not the macro F1 of all predictions. Both are descriptive checks and no exact decomposition of the test result |

The sign test of the shares looks at the direction of the daily differences. It does not test the same hypothesis as the Mann-Whitney test, which compares the star distributions of all repositories. The planned test, its p-value, the effect size and both intervals are still reported.

### Corrections

| Topic | Before | Now |
|---|---|---|
| Conclusion of the owner comparison | H₀ was called rejected because of p < 0.001 | The p-value alone is not used to reject H₀. As Amendment 2 says, the conclusion rests on the effect and its interval over days. The assumption of independent days is stated |
| Check with artificial anomalies (Amendment 5) | All 7,560 selected rows were counted as changed | 199 of them received the number of stars that they already had. Shares and ROC areas are now given for the 7,361 rows that changed, next to the planned version. Seeds, exchanges and flags are the same |
| Test days | Called “unseen” | They were not used to fit, tune or choose a model, but the descriptive statistics and the owner comparison include them, as fixed in Amendment 2 |
| Comparison of models | “Practically equal”, “equally good” | The means are described as close or very similar. No equivalence and no general advantage is claimed |
| Repository IDs | GitHub IDs in `data/raw/repositories_raw.csv` | Local keys (1, 2, 3, …). The original table is not handed in, and its checksum is in `collection_metadata.json`. The public repository (commit `e73f21d` and older ones) still contains it |
| Mix of years | “Could explain” the lower test score | May contribute to it. This is not proven |
| Normality tests | Read in the report without their assumption | The p-values need independent observations, which cannot be assumed within a day, so they are read with caution |
| Pushes before the creation | “No point can lie far above the diagonal” | Counted by timestamp and by calendar day. All rows are kept, and the cause is unknown |
| Empty-like repositories | “Not unusual” in the anomaly detection | Isolation Forest flagged none of them and LOF four, under the selected settings |

Amendment 5 is not rewritten. Its description “the share of changed rows that is flagged” is what the corrected version now computes.
