# Data dictionary

All data come from one endpoint, `GET https://api.github.com/search/repositories`.
Field names in the "API source" column refer to one element of `items` in its response.

## 1. Raw table: `data/raw/repositories_raw.csv`

One row is one repository as returned by the API. The values are kept as received, with one exception: `repo_id` holds a local key instead of the GitHub ID (final review, 2026-12-28). The rows are pseudonymous and not anonymous. [ETHICS.md](ETHICS.md), section 8, lists the five versions of the data and says which one the public GitHub repository shows. A repository would appear twice, with the same key, if the API returned it twice.
A row can also hold fewer than 10 stars, although the query asks for 10 or more. [COLLECTION_LOG.md](COLLECTION_LOG.md), section 5, lists these rows and explains the likely reason.
An empty cell means that the API returned `null`. Times are UTC in ISO 8601 format. Booleans are `True` or `False`.

| Field | Type | Unit | Meaning | API source | Role |
|---|---|---|---|---|---|
| `repo_id` | integer | none | Local key: 1, 2, 3 and so on, in the order of first appearance. It has no meaning outside this project | made from `id` | Used only to remove duplicates |
| `created_at` | datetime | UTC | When the repository was created | `created_at` | Used to derive `age_days` and the validation group |
| `pushed_at` | datetime | UTC | Last push to any branch | `pushed_at` | Used to derive `days_since_push` |
| `size_kb` | integer | kilobytes | Repository size | `size` | Predictor, numeric |
| `language` | text | none | Main programming language detected by GitHub. Empty if none was detected | `language` | Predictor, categorical |
| `license_spdx` | text | none | SPDX license ID. See the note below | `license.spdx_id` | Predictor, categorical |
| `owner_type` | text | none | Type of the owning account, such as `User` or `Organization` | `owner.type` | Predictor, categorical |
| `n_topics` | integer | topics | Number of topics. GitHub asks for no more than 20 | length of `topics` | Predictor, numeric |
| `description_length` | integer | characters | Length of the description. 0 if there is none | length of `description` | Predictor, numeric |
| `has_homepage` | boolean | none | Whether a homepage address is set | `homepage` is not blank | Predictor, categorical |
| `has_wiki` | boolean | none | Whether the wiki is enabled. GitHub enables it by default | `has_wiki` | Predictor, categorical |
| `archived` | boolean | none | Whether the owner made the repository read-only | `archived` | Description only |
| `stars` | integer | users | Number of users who starred the repository | `stargazers_count` | Source of the target, never a predictor |
| `forks` | integer | repositories | Number of forks | `forks_count` | Not in the main model. Used for anomaly detection |
| `open_issues` | integer | issues | Open issues. The REST API also treats pull requests as issues | `open_issues_count` | Not in the main model. Used for anomaly detection |
| `collected_at` | datetime | UTC | When the response with this row arrived | set by the collector | Metadata, used to derive ages |
| `query` | text | none | Exact search query that returned this row | set by the collector | Metadata |

**License values.** Three cases must stay separate:

- empty: GitHub found no license file.
- `NOASSERTION`: there is a license, but GitHub could not match it to a known one.
- any other value: the SPDX ID of the detected license.

**Language values.** GitHub renamed some languages between releases of its [language list](https://github.com/github-linguist/linguist/blob/main/lib/linguist/languages.yml), and the API returns old and new names side by side. The raw table has 15 rows with `Vim script` and 19 with `Vim Script`. The values stay as received here and are unified in the analysis table.

## 2. Analysis table: `data/processed/repositories_clean.csv`

One row is one repository of the population. The rules are in Amendment 2 of [PROPOSAL.md](PROPOSAL.md), and their effect is in [CLEANING_LOG.md](CLEANING_LOG.md). No cell is empty. `repo_id` is left out.

| Field | Definition | Role |
|---|---|---|
| `popularity_band` | low: 10 to 99 stars, medium: 100 to 999, high: 1,000 or more | Target |
| `created_day` | UTC date of `created_at` | Group for the split and for validation |
| `age_days` | UTC date of `collected_at` minus UTC date of `created_at`, in whole days. 60 distinct values, one per sampled day | Predictor, numeric |
| `days_since_push` | UTC date of `collected_at` minus UTC date of `pushed_at`, in whole days | Predictor, numeric. It may be a consequence of popularity, so results are also given without it |
| `size_kb`, `n_topics`, `description_length` | As in the raw table | Predictors, numeric, used as `log1p` |
| `language` | As in the raw table. Empty becomes `None detected`, `Vim script` becomes `Vim Script` | Predictor, categorical |
| `license` | `license_spdx`. Empty becomes `No license`, `NOASSERTION` stays separate | Predictor, categorical |
| `owner_type`, `has_homepage`, `has_wiki` | As in the raw table | Predictors, categorical |
| `archived` | As in the raw table | Description only |
| `stars` | As in the raw table | Source of the target, never a predictor |
| `forks`, `open_issues` | As in the raw table | Not in the main model. Used for anomaly detection |
| `pushed_before_created` | `pushed_at` is earlier than `created_at`. The cause is unknown | Mark, never a predictor |
| `is_empty_like` | `size_kb` at most 1, no language, license, topic or description, and owned by a user | Mark, never a predictor |
| `split` | `train` or `test` | Side of the split |

**List of days: `data/processed/split_days.csv`.** One row is one sampled day, with its side (`split`), its number of `repositories`, and the number in each band (`low`, `medium`, `high`).

**Stored predictions.** `row` is the position of the repository in `repositories_clean.csv`, counted from 0. The actual band is not repeated. `p_high` is the predicted probability of the high band, rounded to six decimals.

| File | One row is | Fields |
|---|---|---|
| `data/processed/held_out_predictions.csv` | One training repository in one repetition of the cross-validation, predicted by a model that was fitted without its day. Chosen model only | `seed`, `fold`, `row`, `predicted`, `p_high` |
| `data/processed/test_predictions.csv` | One test repository, predicted once by the final model | `row`, `predicted`, `p_high` |

**Anomaly scores: `data/processed/anomaly_scores.csv`.** One row is one repository, and `row` has the same meaning as above. `isolation_forest` and `lof` are the scores of the two methods, rounded to six decimals. A high score means that few repositories have similar stars, forks, open issues and age. It is no statement about the quality or honesty of a project.

**Model files: `reports/model/`.** `best_settings.json` holds the best settings of each model from the search. `selected_model.json` holds the chosen model and fingerprints of the data, the pipeline code and the library version. `test_run.json` records when the test was run and from which commit.

## 3. Request log: `data/raw/request_log.csv`

One row is one HTTP attempt, including failed ones.

| Field | Meaning |
|---|---|
| `sent_at` | When the request was sent (UTC) |
| `query`, `page` | Search query and page number |
| `attempt` | 1 for the first try, up to 4 |
| `outcome` | `ok`, `incomplete`, `server_error`, `invalid_json`, `blocked`, `rejected`, or the name of a network error |
| `http_status` | HTTP status code. Empty if no response arrived |
| `total_count` | Number of matches reported by the API |
| `incomplete_results` | Whether the API reported a timeout |
| `items_returned` | Number of repositories on the page |
| `rate_limit_remaining` | Searches left in the current rate-limit window |

## 4. Run metadata: `data/raw/collection_metadata.json`

Endpoint, API version, query template, seed, all drawn days, software versions, SHA-256 of the raw table (`sha256`) and of the original table with GitHub IDs (`source_sha256`, added once in the final review), the meaning of `repo_id`, sample size by band, rows received with fewer than 10 stars, and one summary per collected day.

## 5. Copy for sharing: `data/shared/repositories_shared.csv`

Written by `python -m src.share`. One row is one repository, in the order of the raw table. The table gives exactly the same analysis table as section 2, but it is **not anonymous**, see [ETHICS.md](ETHICS.md), section 8.

| Field | Definition |
|---|---|
| `created_day`, `pushed_day`, `collected_day` | UTC dates of `created_at`, `pushed_at` and `collected_at` |
| `pushed_before_created` | `pushed_at` is earlier than `created_at`. Computed before the exact times were left out |
| all other fields | As in the raw table |

`repo_id`, the exact times and `query` are left out. `shared_metadata.json` holds the checksums, the list of omitted fields and the share of rows that are unique for some combinations of values.

## 6. Result tables of the final review

| File | One row is | Fields |
|---|---|---|
| `reports/tables/owner_type_comparison.csv` | One statistic of the owner comparison | Three columns: all repositories, without empty-like ones, training days only. The rows from `days_organization_higher` on belong to the post-hoc sign tests. `rank_` marks the version with the rank-biserial correlation of each day |
| `reports/tables/log_rule_by_fold.csv` | One training fold | Predictors that get `log1p` by the rule, whether this is the same decision and the same prepared data as in the pipeline, and by how much `log1p` brings each skewness closer to zero |
| `reports/tables/anomaly_check_categories.csv` | One category of rows in the check with exchanged stars: changed, selected but identical, not selected | Number of rows and flags of each method, 20 repetitions together |
| `reports/tables/anomaly_check.csv` | One method | Results for the changed rows. The fields that start with `selected_` are the planned version, which counted all selected rows. `unchanged_draws` is the difference between the two |

## Definitions checked in the GitHub documentation

Accessed on 2026-12-24.

- [Search endpoint and response fields](https://docs.github.com/en/rest/search/search)
- [Repository search qualifiers: size in kilobytes, creation and push dates](https://docs.github.com/en/search-github/searching-on-github/searching-for-repositories)
- [Stars and `stargazers_count`](https://docs.github.com/en/rest/activity/starring)
- [License detection](https://docs.github.com/en/rest/licenses/licenses)
- [Languages](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-repository-languages)
- [Topics](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/classifying-your-repository-with-topics)
- [Pull requests as issues](https://docs.github.com/en/rest/issues/issues)
- [Wiki default](https://docs.github.com/en/rest/repos/repos)
