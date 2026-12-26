# Source terms and collection ethics

All pages below were read on 2026-12-24, before collection started.

## 1. Source

- **Provider:** GitHub, Inc.
- **Access:** the official REST API, `GET https://api.github.com/search/repositories`, with the student's own account token.
- **Method:** API only. No web page is scraped, and no login wall, CAPTCHA or other restriction is bypassed.

## 2. Terms that apply

| Document | What it says | What I do |
|---|---|---|
| [Acceptable Use Policies][aup], section 7 | Researchers may use public, non-personal information from the service for research, only if resulting publications are open access. This also covers information collected through the API. | Only public repository metadata is used. Code, data and the source text of the report are published in an open repository. |
| Acceptable Use Policies, section 7 | Information may not be used for spamming or for selling personal information. | No contact data are collected, and nobody is contacted. |
| Acceptable Use Policies, section 8 | Anyone collecting data must comply with the Privacy Statement. Misuse of personal information is prohibited. | Fields that name a person are discarded in memory (section 5). |
| Acceptable Use Policies, sections 4 and 9 | Automated activity must not place undue burden on the servers, and excessive use may be limited. | Small, bounded and slow collection (section 4). |
| Acceptable Use Policies, section 6 | No portion of the service may be reproduced, copied or sold without written permission. | See the open question in section 7. |
| [Terms of Service][tos], section H (effective 2026-04-27) | Excessively frequent API requests may lead to suspension. Tokens may not be shared to exceed rate limits. | One account, one token, below the documented limit. |
| Terms of Service, section D.9 | A reciprocity clause for training commercial AI systems. It does not apply to access solely for academic research. | This is a course project with no commercial use. |
| [Privacy Statement][privacy] (effective 2026-04-27) | Personal data is information that is directly linked or can be linked to a person. | This is why the repository ID is treated as a pseudonymous identifier (section 5). |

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
| Repository name and all links | Numeric repository ID |
| Description text | Description length |
| Homepage address | Whether a homepage is set |
| Topic names | Number of topics |

The repository ID can be looked up on GitHub, so the raw table is **pseudonymous, not anonymous**. The ID is used only to remove duplicates. It is not a predictor, it is left out of the analysis dataset, and I do not use it to identify anyone.

The query contains `is:public`, and the collector stops if a private repository ever appears in a response.

## 6. robots.txt

A robots.txt check is required for scraping, which this project does not do. I checked anyway:

- `https://api.github.com/robots.txt` returns 404, so the API host publishes no crawl rules.
- `https://github.com/robots.txt` asks crawlers to contact GitHub and points them to the API, which is the route I use.

## 7. Remaining limitations

- **Republishing the raw table.** Section 7 of the Acceptable Use Policies allows open-access research use, and section 6 forbids copying portions of the service. I found no clause that explicitly allows or forbids sharing a small derived metadata table. If GitHub or the instructor objects, the table will be replaced by its schema and a small sample.
- **Consent.** Repository owners made this metadata public but were not asked about this study. I therefore report aggregate results. The one exception is the review of anomalies, which shows a few single rows as examples: without ID and creation day, with rounded values, and without looking the repository up (Amendment 5 of [PROPOSAL.md](PROPOSAL.md)). This does not make the rows anonymous: anyone could compare them with the raw table and find the ID there.
- **Later changes.** A repository may be deleted or made private after collection, and my snapshot will not reflect that.
- **No legal review.** This is a student's reading of the terms, not legal advice.

[aup]: https://docs.github.com/en/site-policy/acceptable-use-policies/github-acceptable-use-policies
[tos]: https://docs.github.com/en/site-policy/github-terms/github-terms-of-service
[privacy]: https://docs.github.com/en/site-policy/privacy-policies/github-general-privacy-statement
[search]: https://docs.github.com/en/rest/search/search
[limits]: https://docs.github.com/en/rest/using-the-rest-api/rate-limits-for-the-rest-api
[best]: https://docs.github.com/en/rest/using-the-rest-api/best-practices-for-using-the-rest-api
