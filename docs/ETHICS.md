# Source terms and collection ethics

All pages below were read on 2026-12-24, before collection started. The Acceptable Use Policies, the Terms of Service and the Privacy Statement were read again on 2026-12-28 for section 8.

## 1. Source

- **Provider:** GitHub, Inc.
- **Access:** the official REST API, `GET https://api.github.com/search/repositories`, with the student's own account token.
- **Method:** API only. No web page is scraped, and no login wall, CAPTCHA or other restriction is bypassed.

## 2. Terms that apply

| Document | What it says | What I do |
|---|---|---|
| [Acceptable Use Policies][aup], section 7 | Researchers may use public, non-personal information from the service for research, only if resulting publications are open access. This also covers information collected through the API. | Only public repository metadata is used. The public project repository includes the report source and the analysis code (section 8). |
| Acceptable Use Policies, section 7 | Information may not be used for spamming or for selling personal information. | No contact data are collected, and nobody is contacted. |
| Acceptable Use Policies, section 8 | Anyone collecting data must comply with the Privacy Statement. Misuse of personal information is prohibited. | Fields that name a person are discarded in memory (section 5). |
| Acceptable Use Policies, sections 4 and 9 | Automated activity must not place undue burden on the servers, and excessive use may be limited. | Small, bounded and slow collection (section 4). |
| Acceptable Use Policies, section 6 | No portion of the service may be reproduced, copied or sold without written permission. | See the open question in section 7. |
| [Terms of Service][tos], section H (effective 2026-04-27) | Excessively frequent API requests may lead to suspension. Tokens may not be shared to exceed rate limits. | One account, one token, below the documented limit. |
| Terms of Service, section D.9 | A reciprocity clause for training commercial AI systems. It does not apply to access solely for academic research. | This is a course project with no commercial use. |
| [Privacy Statement][privacy] (effective 2026-04-27) | Personal data is information that is directly linked or can be linked to a person. | This is why repository IDs and exact times are treated as identifying fields (sections 5 and 8). |

## 3. API documentation that shapes the collector

| Page | Rule |
|---|---|
| [Search endpoint][search] | At most 1,000 results per search and 100 per page. Thirty searches per minute when authenticated. `incomplete_results` is true when a query times out. A query searches through at most 4,000 matching repositories. |
| [Rate limits][limits] | On 403 or 429, wait for `retry-after`, or until `x-ratelimit-reset`, or at least one minute. Continuing to send requests may lead to a ban. |
| [Best practices][best] | Send requests one after another, use the `link` header to find further pages, and do not ignore repeated errors. |

## 4. Request behaviour

- One request at a time, never in parallel.
- At least 2.4 seconds between requests, which is at most 25 searches per minute.
- A timeout on every request, and at most four attempts for timeouts, server errors and incomplete results.
- **Full stop on HTTP 403 or 429.** The collector saves its progress, records the earliest permitted resume time, and refuses to send requests before it.
- Completed time ranges are cached, so an interrupted run does not download them again.
- A descriptive User-Agent that contains no personal details.
- The token is read from `GITHUB_TOKEN` or from `gh auth token`. It is never printed, logged or stored.

## 5. Personal data

The API response includes personal and identifying fields. They are dropped in memory, before anything is written to disk.

| Never stored | Stored instead |
|---|---|
| Owner login, owner ID, avatar and profile links | Owner type (`User` or `Organization`) |
| Repository name and all links | Numeric repository ID. Replaced by a local key on 2026-12-28 (section 8) |
| Description text | Description length |
| Homepage address | Whether a homepage is set |
| Topic names | Number of topics |

The raw table is **pseudonymous, not anonymous**. The original version held the repository ID, which can be looked up on GitHub. The current version holds a local key instead, but its exact creation times can still be searched (section 8). The key is used only to remove duplicates. It is not a predictor and is left out of the analysis dataset. I did not use IDs or times to identify anyone.

The query contains `is:public`, and the collector stops if a private repository ever appears in a response.

## 6. robots.txt

A robots.txt check is required for scraping, which this project does not do. I checked anyway:

- `https://api.github.com/robots.txt` returns 404, so the API host publishes no crawl rules.
- `https://github.com/robots.txt` asks crawlers to contact GitHub and points them to the API, which is the route I use.

## 7. Remaining limitations

- **Republishing the data.** Section 7 of the Acceptable Use Policies allows open-access research use, and section 6 forbids copying portions of the service. I found no clause that explicitly allows or forbids sharing a small derived metadata table. If GitHub or the instructor objects, the tables will be replaced by the collection code, the schema and a small permitted sample, which the course handout accepts.
- **Consent.** Repository owners made this metadata public but were not asked about this study. I therefore report aggregate results. The one exception is the review of anomalies, which shows a few single rows as examples: without ID and creation day, with rounded values, and without looking the repository up (Amendment 5 of [PROPOSAL.md](PROPOSAL.md)). This does not make the rows anonymous: such a combination of values may still lead to one repository.
- **Later changes.** A repository may be deleted or made private after collection, and my snapshot will not reflect that.
- **No legal review.** This is a student's reading of the terms, not legal advice.

## 8. Sharing the data (final review, 2026-12-28)

Public access to a page does not by itself mean that its data may be redistributed. I separate three kinds of information:

| Kind | Examples | Where it is |
|---|---|---|
| Identifying | Repository ID, exact creation time | IDs in two local places that Git ignores: the original table in `data/private/` and the responses saved during the collection in `data/raw/.cache/`. They are also in older versions in Git (see below). Exact times also in `data/raw/` |
| Pseudonymous | One row per repository with dates, size, language, stars | `data/raw/`, `data/processed/`, `data/shared/` |
| Aggregated | Tables, figures and scores of the report | `reports/`, `report/` |

**What I changed.** `data/raw/repositories_raw.csv` now holds local keys (1, 2, 3, …) instead of GitHub IDs. All other fields are the same, and `collection_metadata.json` keeps the checksum of the original. In addition, `python -m src.share` writes `data/shared/repositories_shared.csv`. It has no key and no query, and dates instead of times. A test shows that it gives exactly the same analysis table, so every result can be reproduced from it.

**What this does not solve.** Removing IDs does not make the data anonymous. Somebody could compare the remaining values with GitHub:

| Combination | Rows that are unique in the sample |
|---|---|
| Exact creation time (raw table) | 99.2% |
| Creation day and stars | 14.3% |
| Creation day, stars and forks | 51.6% |
| Creation day, size, language and description length | 98.9% |

The rows also keep the order of the original table, because the seeds give the same results only in this order. As long as the old table with the IDs is public (see below), every row can be matched to it by its position.

Stars, forks and size change over time, which makes a match harder, but the creation day does not. A copy that is hard to match would need coarse values, and then the results could not be reproduced. I prefer to say this openly instead of calling the copy anonymous.

**Five versions of the data.** They are easy to confuse, so I keep them apart:

| Version | IDs | Times | Where it is |
|---|---|---|---|
| 1. Original raw table | GitHub IDs | exact | `data/private/` on my computer. Not handed in, but older Git commits still contain the same table |
| 2. Raw table with local keys | local keys | exact | `data/raw/`. Pseudonymous, not anonymous |
| 3. Copy for sharing | none | dates only | `data/shared/`. Less identifying detail, but still not anonymous |
| 4. Public GitHub version | local keys (2) and none (3) | as in 2 and 3 | The current project files include both tables. Older commits retain the original IDs. |
| 5. Version that is handed in | local keys (2) and none (3) | as in 2 and 3 | A separate copy of the corrected project folder, without version 1, the saved responses, the Git history and `report/cover.json` |

**Submission and sharing.** The course requires raw data, so the submission includes version 2, which the collection log and the tests refer to. The current GitHub project includes the same files. For separate data sharing I recommend version 3. `python -m src.share --rebuild` reproduces the analysis table from it. If redistribution is restricted, the handout allows the collection code, the schema in [DATA_DICTIONARY.md](DATA_DICTIONARY.md) and a small permitted sample.

The submission excludes the private table, cached API responses and Git history.

**Older versions in Git.** Every commit from the first collection through `e73f21d` contains the raw table with GitHub IDs and exact times. Updating the current files leaves those public commits and any external copies intact.

[aup]: https://docs.github.com/en/site-policy/acceptable-use-policies/github-acceptable-use-policies
[tos]: https://docs.github.com/en/site-policy/github-terms/github-terms-of-service
[privacy]: https://docs.github.com/en/site-policy/privacy-policies/github-general-privacy-statement
[search]: https://docs.github.com/en/rest/search/search
[limits]: https://docs.github.com/en/rest/using-the-rest-api/rate-limits-for-the-rest-api
[best]: https://docs.github.com/en/rest/using-the-rest-api/best-practices-for-using-the-rest-api
