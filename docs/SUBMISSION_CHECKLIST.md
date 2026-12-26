# Submission checklist

Every requirement of the course handout and the file that shows how it is met. Sections, tables and figures refer to `report/report.pdf`. This file and the slides are handed in through the course system and are not in the repository. The [README](../README.md) explains how to build them.

**Status:** ✅ met · ⚠️ met with a remark · ❌ open

## Open points

These need a decision, information or an action from me.

| Status | Point | What is missing |
|---|---|---|
| ❌ | Cover information | The report and the first slide have a place for course, instructor, author, section and due date, but the values are still missing. They go into `report/cover.json`, which Git ignores ([cover.py](../src/cover.py)). Then repeat steps 8 and 9 of the [README](../README.md) |
| ❌ | Hand-in | Upload the report, the slides, the code and the data to the course system |
| ❌ | "Proposal and source approval" (milestone, week 1) | The repository contains the proposal, but no record of an approval by the instructor |
| ⚠️ | Suggested schedule of eight weeks | The Git history shows that the work was done on 24 and 25 December 2026. The order of the phases was kept |
| ⚠️ | Individual understanding | I must be able to explain every step of the project. No file can show this |
| ⚠️ | Length of the talk | The notes were counted (about 9 minutes at 125 words per minute), but the talk has not been rehearsed |
| ⚠️ | Sharing the raw table | GitHub's terms neither clearly allow nor forbid it. See [ETHICS.md](ETHICS.md), section 7 |

## Final submission checklist of the handout

| Status | Requirement | Evidence |
|---|---|---|
| ✅ | Research question, unit of analysis and target are explicit | [PROPOSAL.md](PROPOSAL.md), sections 1 and 2; report, section 1 |
| ✅ | Data collected by myself from a documented public API | [collect.py](../src/collect.py), [request_log.csv](../data/raw/request_log.csv), [COLLECTION_LOG.md](COLLECTION_LOG.md) |
| ✅ | Terms and robots.txt checked, no restriction bypassed | [ETHICS.md](ETHICS.md). No scraping was done |
| ✅ | At least 1,000 usable records | 37,793 repositories, [CLEANING_LOG.md](CLEANING_LOG.md), section 1 |
| ✅ | At least 4 numeric predictors, 3 categorical predictors and a target | 5 numeric, 5 categorical, [modelling_features.csv](../reports/tables/modelling_features.csv) |
| ✅ | Raw data preserved; cleaning, missing values, duplicates and exclusions documented | [data/raw/](../data/raw/) with a checksum test in [test_raw_data.py](../tests/test_raw_data.py); [CLEANING_LOG.md](CLEANING_LOG.md) |
| ✅ | Descriptive statistics, distributions, outliers, correlations | [eda.ipynb](../notebooks/eda.ipynb), sections 1 to 6; report, section 4 |
| ✅ | One hypothesis test and one confidence interval, interpreted | [eda.ipynb](../notebooks/eda.ipynb), section 8; [owner_type_comparison.csv](../reports/tables/owner_type_comparison.csv) |
| ✅ | K-means and hierarchical clustering, elbow, silhouette, PCA | [clustering.ipynb](../notebooks/clustering.ipynb); report, section 5 |
| ✅ | Baseline, at least three classifiers, cross-validation, tuning, feature importance | [classification.ipynb](../notebooks/classification.ipynb); report, section 6 |
| ✅ | One extension, evaluated | [anomaly_detection.ipynb](../notebooks/anomaly_detection.ipynb); report, section 7 |
| ⚠️ | Test set not used for preprocessing or model selection | Not used for either. But the descriptive statistics and the planned hypothesis test cover all 60 days, as fixed in Amendment 2. [final_test.py](../src/final_test.py) runs only after the choice is committed; [test_run.json](../reports/model/test_run.json) |
| ⚠️ | Code, README, figures, references and report complete and reproducible | Complete except for the cover information above. [README.md](../README.md) |

## Phase 1: collection

| Status | Requirement | Evidence |
|---|---|---|
| ✅ | Question, unit, population, time window, target | [PROPOSAL.md](PROPOSAL.md), sections 1 to 3 |
| ✅ | Repeatable collector with pagination, retries, timeouts, rate limits | [github_client.py](../src/github_client.py), [collect.py](../src/collect.py), [test_github_client.py](../tests/test_github_client.py) |
| ✅ | Stop on 403 and 429, no parallel requests, descriptive User-Agent | [github_client.py](../src/github_client.py); [ETHICS.md](ETHICS.md), section 4 |
| ✅ | Raw table with timestamps, query, versions | [repositories_raw.csv](../data/raw/repositories_raw.csv), [collection_metadata.json](../data/raw/collection_metadata.json) |
| ⚠️ | Raw data untouched | The raw table holds the received values. Names, links and texts were dropped before saving to protect personal data, so full API responses are not available |
| ✅ | Data dictionary | [DATA_DICTIONARY.md](DATA_DICTIONARY.md); report, Appendix B |
| ✅ | Source and ethics log, collection summary | [ETHICS.md](ETHICS.md), [COLLECTION_LOG.md](COLLECTION_LOG.md) |
| ✅ | Token kept out of code, notebooks and Git | `read_token` in [github_client.py](../src/github_client.py), [.gitignore](../.gitignore) |

## Phase 2: cleaning and preparation

| Status | Requirement | Evidence |
|---|---|---|
| ✅ | Shape, types, unique and impossible values, missing cells | [CLEANING_LOG.md](CLEANING_LOG.md), sections 1 to 4 |
| ✅ | Exact and near-duplicates | [CLEANING_LOG.md](CLEANING_LOG.md), sections 1 and 5 |
| ✅ | Missing values | Explicit categories such as `No license`. No numeric value was missing, so nothing was imputed |
| ✅ | One-hot encoding with reference level and unknown categories | [features.py](../src/features.py); report, Appendix B |
| ✅ | Scaling and rare languages learned on training folds only | [features.py](../src/features.py), [test_features.py](../tests/test_features.py) |
| ✅ | Meaningful engineered features | `age_days`, `days_since_push` and `log1p`; report, section 3 |
| ✅ | Identifiers and leakage-prone fields separated | [DATA_DICTIONARY.md](DATA_DICTIONARY.md), column "Role" |
| ✅ | Group-based split defined before modelling | [split.py](../src/split.py), [split_days.csv](../data/processed/split_days.csv); [PROPOSAL.md](PROPOSAL.md), Amendment 2 |

## Phase 3: exploratory analysis and inference

| Status | Requirement | Evidence |
|---|---|---|
| ✅ | All required statistics, sample formulas stated | [descriptives_all.csv](../reports/tables/descriptives_all.csv); report, section 4 |
| ✅ | Frequency tables | [frequencies.csv](../reports/tables/frequencies.csv); report, Appendix C |
| ✅ | Histograms, box plots, Q-Q plots, normality test and its limits | [normality.csv](../reports/tables/normality.csv); report, section 4 and Appendix C |
| ✅ | Outliers counted, decision explained | [outliers.csv](../reports/tables/outliers.csv); all were kept |
| ✅ | Correlation heatmap and scatter plot | [spearman_training_days.csv](../reports/tables/spearman_training_days.csv); report, section 4 and Appendix C |
| ⚠️ | Hypothesis test with all parts and an effect size | Mann-Whitney U with rank-biserial correlation. Its assumption of independent rows is not met, because the sample consists of whole days. The report says so and relies on the interval |
| ✅ | 95% confidence interval | Bootstrap over days, [inference.py](../src/inference.py) |

## Phase 4: clustering

| Status | Requirement | Evidence |
|---|---|---|
| ✅ | Features, scaling and distance explained | [PROPOSAL.md](PROPOSAL.md), Amendment 3; report, section 5 |
| ✅ | K-means for k = 2 to 10, elbow and silhouette | [clustering_k.csv](../reports/tables/clustering_k.csv) |
| ✅ | Ward clustering with dendrogram | [cluster_dendrogram.png](../reports/figures/cluster_dendrogram.png) |
| ✅ | PCA with explained variance on the axes | [cluster_pca.png](../reports/figures/cluster_pca.png) |
| ✅ | Profiles on the original scale and category shares | [cluster_profiles.csv](../reports/tables/cluster_profiles.csv), [cluster_categories.csv](../reports/tables/cluster_categories.csv) |
| ✅ | Stability: seeds, resampled days, scaling, features | [clustering_sensitivity.csv](../reports/tables/clustering_sensitivity.csv) |
| ✅ | Target not used | Clusters were not compared with popularity, because the handout requires approval for that |

## Phase 5: classification

| Status | Requirement | Evidence |
|---|---|---|
| ✅ | Class balance and its consequences | [bands.csv](../reports/tables/bands.csv); report, section 6 |
| ✅ | Two baselines and three models | [modelling.py](../src/modelling.py), [cv_summary.csv](../reports/tables/cv_summary.csv) |
| ⚠️ | Group-aware, stratified 5-fold cross-validation | [cv_folds.csv](../reports/tables/cv_folds.csv). The search used folds that keep days together and balance the bands. The final comparison used random folds of whole days that are not balanced (Amendment 4). Balanced and plain stratified folds are reported next to it |
| ⚠️ | Tuning of every model | [search_results.csv](../reports/tables/search_results.csv). Some best settings lie at the edge of the grid, so a wider search might find better ones |
| ✅ | Comparison with the baseline on the test days | [test_scores_always_low.csv](../reports/tables/test_scores_always_low.csv). The model wins in macro F1 and loses in accuracy and weighted F1 |
| ✅ | Per-class results, macro and weighted F1, confusion matrix, precision-recall curves | [test_scores.csv](../reports/tables/test_scores.csv), [test_confusion.csv](../reports/tables/test_confusion.csv), [cv_precision_recall.png](../reports/figures/cv_precision_recall.png) |
| ⚠️ | ROC-AUC | Not reported. The handout asks for it in binary tasks. This project has three classes and reports average precision for the rare high band |
| ✅ | Variance across folds, training cost, interpretability | [cv_fold_scores.csv](../reports/tables/cv_fold_scores.csv), [training_time.csv](../reports/tables/training_time.csv) |
| ✅ | False positives and false negatives explained | [test_high_band_errors.csv](../reports/tables/test_high_band_errors.csv); report, section 6 |
| ✅ | Feature importance without causal claims | [permutation_importance.csv](../reports/tables/permutation_importance.csv) |
| ⚠️ | Final test | 12 days, none of them from 2019, so the intervals are rough |

## Phase 6: extension (anomaly detection)

| Status | Requirement | Evidence |
|---|---|---|
| ✅ | Definition of "unusual", fixed before the results | [PROPOSAL.md](PROPOSAL.md), Amendment 5 |
| ✅ | Two methods compared | Isolation Forest and Local Outlier Factor, [anomaly_agreement.csv](../reports/tables/anomaly_agreement.csv) |
| ✅ | Sensitivity | [anomaly_sensitivity.csv](../reports/tables/anomaly_sensitivity.csv) |
| ⚠️ | Validation | There are no labels. I used artificial anomalies, [anomaly_check.csv](../reports/tables/anomaly_check.csv), and a review of metadata. Both methods find few of the artificial anomalies |
| ✅ | Score plot and review of flagged cases | [anomaly_scores.png](../reports/figures/anomaly_scores.png), [anomaly_examples.csv](../reports/tables/anomaly_examples.csv) |

## Final deliverables

| Status | Deliverable | Evidence |
|---|---|---|
| ✅ | Report: 8 to 15 pages without appendices, all sections, captions | `report/report.pdf`, built from [report.typ](../report/report.typ). [check_report.py](../src/check_report.py) counts the pages and checks that every figure and table is mentioned |
| ✅ | Ethics note | Report, section 2 |
| ✅ | References and appendices | [references.bib](../report/references.bib); Appendices A to F |
| ✅ | Code with environment and execution order | [requirements.txt](../requirements.txt), [README.md](../README.md) |
| ✅ | Raw data, cleaned data and data dictionary | [data/](../data/), [DATA_DICTIONARY.md](DATA_DICTIONARY.md) |
| ✅ | README: installation, token, stages, seeds, access date | [README.md](../README.md) |
| ✅ | Presentation of 8 to 10 minutes with all requested parts | `report/presentation.pptx`, built by [build_slides.py](../src/build_slides.py) |
