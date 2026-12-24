# Project proposal: predicting the popularity band of GitHub repositories

Written on 2026-12-24 and committed before any repository data were collected.
The target, the thresholds, the sampling plan and the stopping rule below are fixed from this point on.

> **Amended twice on 2026-12-24.** The sample is now a fixed 60 days, see [Amendment 1](#amendment-1-2026-12-24). Rules for the split, cleaning and inference are in [Amendment 2](#amendment-2-2026-12-24). The original text below is unchanged.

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
