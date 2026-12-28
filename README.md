# Popularity of GitHub repositories

A data mining course project. **Question:** can the characteristics of a GitHub repository predict its popularity band (low: 10 to 99 stars, medium: 100 to 999, high: 1,000 or more)?

**Answer in short:** only to a limited degree. On 12 test days, the chosen random forest reaches a macro F1 of 0.421, compared with 0.308 for always answering "low". It finds 22% of the highly popular repositories. In cross-validation, a simple logistic regression has a very similar average precision for them. All results are associations and not causes. They describe public repositories with 10 or more stars on one day and are no forecast.

**Use of the test days:** I reserved 12 creation days for the final evaluation. The planned descriptive statistics, the comparison of owner types and the anomaly detection used all 60 days. Only the 48 training days were used to fit, tune and choose a model.

| Read this | For |
|---|---|
| [report/report.typ](report/report.typ) | the source text of the report |
| [docs/PROPOSAL.md](docs/PROPOSAL.md) | the plan and its six dated amendments |
| [docs/ETHICS.md](docs/ETHICS.md) | terms, personal data and request behaviour |
| [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md) | every field of every data file |

The finished report (PDF) and the slides (PPTX) are handed in as two separate files next to this project folder. They are not stored inside it, because they carry personal details. Step 8 below builds both again from the files in this folder, without these details.

## Data

- **Source:** GitHub REST API, `GET https://api.github.com/search/repositories`
- **Accessed on 24 December 2026**, 15:21 to 15:56 UTC, with 407 requests
- **Sample:** all public repositories that are not forks, have 10 or more stars and were created on 60 random days between 2019 and 2025 (37,793 after cleaning)
- **Raw data** (`data/raw/`) hold the received values. Only the GitHub IDs were replaced by local keys in the final review. `collection_metadata.json` has the SHA-256 checksums of this table and of the original, which is not included here. A test compares the first one.
- **Copy for sharing** (`data/shared/`) has dates instead of exact times and no key. It gives the same analysis table.
- **Repository history.** Commits up to and including `e73f21d` retain the original GitHub IDs in the same row order.

Names, links, topic names and descriptions were never stored. **The data are still not anonymous:** many combinations of values are unique ([docs/ETHICS.md](docs/ETHICS.md), section 8). Please do not use them to look up repositories or owners.

## Install

You need Python 3.12. Git is only needed for tests that check the repository history and for `src.final_test`. The project was developed on Windows 11.

Open a terminal in the submitted project folder or in a clone of the [GitHub project](https://github.com/beratkrmn7/github-popularity-mining).

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On macOS or Linux, use `python3.12 -m venv .venv` and `source .venv/bin/activate`. The tests were also run on Ubuntu 24.04. macOS was not tested.

## GitHub token

**You only need a token to collect new data.** Everything else works with the files in this folder.

Use one of these two ways. A token without any extra permission is enough, because only public data are read.

1. Log in with the [GitHub CLI](https://cli.github.com/): `gh auth login`. The collector then asks the CLI for the token.
2. Set the variable `GITHUB_TOKEN` for the current terminal only. In PowerShell 7, this hides what you type:

   ```powershell
   $env:GITHUB_TOKEN = Read-Host "Token" -MaskInput
   ```

Never write a token into a file of this project, a notebook or a command that is saved in your history. The code does not print, log or store it, and `.gitignore` excludes `.env` files.

## Rebuild the results

All results are already in this folder. To rebuild them, run these commands from the project root in this order. Each step reads the files of the steps before it.

| Step | Command | Writes |
|---|---|---|
| 1. Collect | `python -m src.collect` | `data/raw/`. Stops if raw data exist, see below |
| | `python -m src.collection_log` | `docs/COLLECTION_LOG.md` |
| 2. Clean and split | `python -m src.prepare` | `data/processed/repositories_clean.csv`, `split_days.csv` |
| | `python -m src.cleaning_log` | `docs/CLEANING_LOG.md` |
| | `python -m src.share` | `data/shared/`. With `--rebuild` it writes `data/processed/` from this copy instead |
| | `python -m src.log_rule` | `log_rule_by_fold.csv`, read by `eda.ipynb` |
| 3. Explore | run `notebooks/eda.ipynb` | tables and figures of the exploratory analysis |
| 4. Cluster | `python -m src.run_clustering` | `reports/tables/clustering_*.csv`, `cluster_*.csv` |
| | run `notebooks/clustering.ipynb` | cluster figures |
| 5. Classify | `python -m src.tune` | `search_results.csv`, `reports/model/best_settings.json` |
| | `python -m src.compare` | `cv_fold_scores.csv`, `reports/model/selected_model.json` |
| | `python -m src.explain` | `permutation_importance.csv`, `training_time.csv` |
| | `python -m src.evaluation held-out` | `cv_by_year.csv`, `cv_high_band_errors.csv` and others |
| 6. Final test | `python -m src.final_test` | `test_predictions.csv`. **Refuses a second run** |
| | `python -m src.evaluation test` | `test_scores.csv`, `test_confusion.csv`, `test_high_band_errors.csv` |
| | run `notebooks/classification.ipynb` | model figures |
| 7. Anomalies | `python -m src.run_anomaly` | `anomaly_*.csv`, `anomaly_summary.json` |
| | run `notebooks/anomaly_detection.ipynb` | anomaly figures |
| 8. Report and slides | `python -m src.summary_tables` | `report_facts.csv`, `cv_summary.csv` and two others |
| | `python -m src.build_report` | `report/figures/`, `report/report.pdf` |
| | `python -m src.build_slides` | `report/presentation.pptx` |
| 9. Check the numbers | `python -m src.check_report` | `report/number_check.csv` |
| | `python -m src.check_slides` | `report/slides_number_check.csv` |

Run a notebook with:

```powershell
jupyter nbconvert --to notebook --execute --inplace notebooks/eda.ipynb
```

The longest steps took about 10 minutes (`run_clustering`), 8 minutes (`tune`) and 4 minutes each (`compare` and `explain`) on my computer.

**To rebuild only the summary tables, figures and text of the report**, steps 8 and 9 are enough.

Two steps are protected on purpose:

- **Collection.** Raw data are never overwritten. A new collection in an empty `data/raw/` gives other numbers, because stars and pushes change every day.
- **Final test.** The model was applied to the test days once, after it was committed. The script refuses to run while its results exist.

### Cover details

The name, the student number and the course are read from `report/cover.json`. The file holds personal details, so Git ignores it and it is not in this folder. To show them, create the file, fill in the fields and repeat steps 8 and 9. `Instructor`, `Section` and `Due date` are possible, too. Without the file, or for an empty field, nothing is shown.

```json
{"Course": "", "Prepared by": "", "Student Number": ""}
```

### Where the numbers of the report come from

No result is typed into the report or the slides. Both quote cells of `reports/tables/`, for example `test_scores:macro_f1:value`. The checks in step 9 read every quoted number again, compare every table cell with the stored value that belongs in its row and column, and allow other numbers only if `report/fixed_numbers.csv` or `report/slides_fixed_numbers.csv` lists them (dates, seeds and limits). They cannot judge the words around a number. The tests cover some of these statements, and the rest was read by hand.

## Seeds

| Use | Seed |
|---|---|
| Random days, train/test split, confidence intervals, K-means, Ward subsample, model search, final model, Isolation Forest | 42 |
| Repeated cross-validation | 1, 2, 3 |
| Stability of K-means: other random starts | 0 to 19 |
| Stability of K-means: resampled days | 0 to 99 |
| Other runs of Isolation Forest | 1 to 10 |
| Check with exchanged stars | 1 to 20 |
| Subsamples for the Shapiro-Wilk test | 0 to 199 |

For the train/test split, `StratifiedGroupKFold` ignores the seed for these data (Amendment 4 in the proposal). The sign tests and `src.log_rule` have no random part of their own. On 25 December I ran the steps from step 2 on again in a fresh clone on the same computer, except for the final test, and got the same tables. Only the measured training times and the last digits of two inertia values of K-means differed. Figures may use another font on other systems.

## Tests

```powershell
pytest
```

The tests cover the code and also compare stored results with a new computation. No test uses the network. Some tests are skipped if their files are missing: the tests of the finished report and slides until step 8 has built them, one test of the original raw table, and the test of `.gitignore` outside a Git repository.

**LOF on Linux.** The stored scores were computed on Windows. On Linux, the LOF scores of 222 of the 37,793 repositories differ from them by at most 0.001. The likely reason is the order of equally distant neighbours. The same repositories are flagged. The test therefore allows a difference of 0.02 for LOF, and a second test requires that exactly the same repositories are flagged.

## Folders

| Folder | Content |
|---|---|
| `data/raw/`, `data/processed/` | raw table with request log; analysis table, split and predictions |
| `data/shared/` | copy of the raw table for sharing |
| `src/` | all scripts and functions |
| `notebooks/` | executed notebooks: exploration, clustering, classification, anomaly detection |
| `reports/` | result tables, notebook figures and the chosen model |
| `report/` | source and figures of the report, and the number checks of report and slides |
| `docs/` | proposal, ethics, logs and data dictionary |
| `tests/` | automated tests |
