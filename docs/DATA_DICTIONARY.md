# Data dictionary

All data come from one endpoint, `GET https://api.github.com/search/repositories`.
Field names in the "API source" column refer to one element of `items` in its response.

## 1. Raw table: `data/raw/repositories_raw.csv`

One row is one repository as returned by the API. Rows are kept exactly as received, so a repository would appear twice if the API returned it twice.
A row can also hold fewer than 10 stars, although the query asks for 10 or more. [COLLECTION_LOG.md](COLLECTION_LOG.md), section 5, lists these rows and explains the likely reason.
An empty cell means that the API returned `null`. Times are UTC in ISO 8601 format. Booleans are `True` or `False`.

| Field | Type | Unit | Meaning | API source | Role |
|---|---|---|---|---|---|
| `repo_id` | integer | none | Numeric repository ID | `id` | Identifier, used only to remove duplicates |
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

**Language values.** GitHub renamed some languages between releases of its [language list](https://github.com/github-linguist/linguist/blob/main/lib/linguist/languages.yml), and the API returns old and new names side by side. The raw table has 15 rows with `Vim script` and 19 with `Vim Script`. The values stay as received here and are unified during cleaning.

## 2. Fields derived in later stages

| Field | Definition | Role |
|---|---|---|
| `popularity_band` | low: 10 to 99 stars, medium: 100 to 999, high: 1,000 or more | Target |
| `age_days` | `collected_at` minus `created_at`, in days | Predictor, numeric |
| `days_since_push` | `collected_at` minus `pushed_at`, in days | Predictor, numeric, tested for leakage |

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

Endpoint, API version, query template, seed, all drawn days, software versions, SHA-256 of the raw table, sample size by band, rows received with fewer than 10 stars, and one summary per collected day.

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
