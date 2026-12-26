# Popularity of GitHub repositories

A data mining course project. **Question:** can the characteristics of a GitHub repository predict its popularity band (low: 10 to 99 stars, medium: 100 to 999, high: 1,000 or more)?

**Answer in short:** only to a limited degree. On 12 unseen days, the chosen random forest reaches a macro F1 of 0.421, compared with 0.308 for always answering "low". It finds 22% of the highly popular repositories. In cross-validation, a simple logistic regression ranks them equally well. All results are associations and not causes.

| Read this | For |
|---|---|
| [report/report.typ](report/report.typ) | the source text of the report |
| [docs/PROPOSAL.md](docs/PROPOSAL.md) | the plan and its five dated amendments |
| [docs/ETHICS.md](docs/ETHICS.md) | terms, personal data and request behaviour |
| [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md) | every field of every data file |
| [docs/SUBMISSION_CHECKLIST.md](docs/SUBMISSION_CHECKLIST.md) | where each requirement is met, and what is missing |

The finished report (`report/report.pdf`) and the slides (`report/presentation.pptx`) are handed in through the course system and are not in this repository. Step 8 below builds both.

## Data

- **Source:** GitHub REST API, `GET https://api.github.com/search/repositories`
- **Accessed on 24 December 2026**, 15:21 to 15:56 UTC, with 407 requests
- **Sample:** all public repositories with 10 or more stars from 60 random days between 2019 and 2025 (37,793 after cleaning)
- **Raw data** (`data/raw/`) are kept unchanged. Their SHA-256 checksum is in `collection_metadata.json`, and a test compares it.

Names, links, topic names and descriptions were never stored. Please do not use the repository ID in the raw table to look up owners.

## Install

You need Python 3.12 and Git. The project was developed on Windows 11.

```powershell
git clone https://github.com/beratkrmn7/github-popularity-mining.git
cd github-popularity-mining
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On macOS or Linux, use `python3.12 -m venv .venv` and `source .venv/bin/activate`. The tests were also run on Ubuntu 24.04. macOS was not tested.

## GitHub token

**You only need a token to collect new data.** Everything else works with the files in this repository.

Use one of these two ways. A token without any extra permission is enough, because only public data are read.

1. Log in with the [GitHub CLI](https://cli.github.com/): `gh auth login`. The collector then asks the CLI for the token.
2. Set the variable `GITHUB_TOKEN` for the current terminal only. In PowerShell 7, this hides what you type:

   ```powershell
   $env:GITHUB_TOKEN = Read-Host "Token" -MaskInput
   ```

Never write a token into a file of this project, a notebook or a command that is saved in your history. The code does not print, log or store it, and `.gitignore` excludes `.env` files.

## Rebuild the results

All results are already in the repository. To rebuild them, run these commands from the project root in this order. Each step reads the files of the steps before it.

| Step | Command | Writes |
|---|---|---|
| 1. Collect | `python -m src.collect` | `data/raw/`. Stops if raw data exist, see below |
| | `python -m src.collection_log` | `docs/COLLECTION_LOG.md` |
| 2. Clean and split | `python -m src.prepare` | `data/processed/repositories_clean.csv`, `split_days.csv` |
| | `python -m src.cleaning_log` | `docs/CLEANING_LOG.md` |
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

Course, instructor, author, section and due date are personal, so they are read from `report/cover.json`, which Git ignores. Create the file, fill in the fields and repeat steps 8 and 9. Without the file, or for an empty field, nothing is shown.

```json
{"Course": "", "Instructor": "", "Prepared by": "", "Section": "", "Due date": ""}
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

For the train/test split, `StratifiedGroupKFold` ignores the seed for these data (Amendment 4 in the proposal). I ran the steps from step 2 on again in a fresh clone on the same computer, except for the final test, and got the same tables. Only the measured training times and the last digits of two inertia values of K-means differed. Figures may use another font on other systems.

## Tests

```powershell
pytest
```

The tests cover the code and also compare stored results with a new computation. No test uses the network. The tests of the finished report and slides are skipped until step 8 has built these two files.

**LOF on Linux.** The stored scores were computed on Windows. On Linux, the LOF scores of 222 of the 37,793 repositories differ from them by at most 0.001. The likely reason is the order of equally distant neighbours. The same repositories are flagged. The test therefore allows a difference of 0.02 for LOF, and a second test requires that exactly the same repositories are flagged.

## Folders

| Folder | Content |
|---|---|
| `data/raw/`, `data/processed/` | untouched raw table with request log; analysis table, split and predictions |
| `src/` | all scripts and functions |
| `notebooks/` | executed notebooks: exploration, clustering, classification, anomaly detection |
| `reports/` | result tables, notebook figures and the chosen model |
| `report/` | source and figures of the report, and the number checks of report and slides |
| `docs/` | proposal, ethics, logs, data dictionary and checklist |
| `tests/` | automated tests |
