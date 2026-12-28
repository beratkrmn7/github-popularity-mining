// Source of report.pdf. Build it with: python -m src.build_report
// Results are never typed here. val, num and pct look up a cell of a stored table.

// The personal details come from report/cover.json, see src/cover.py. Empty fields are not shown.
#let cover = json(bytes(sys.inputs.at("cover", default: "[]"))).to-dict()
#let people = cover.pairs().filter(((label, _)) => label != "Course")
#let generated = json("generated.json")
#let typed-only = "typed-only" in sys.inputs // used by src/check_report.py: hides all results
#let val(ref, spec) = if typed-only { "" } else { generated.values.at(ref + "|" + spec) }
#let num(ref) = val(ref, ",.0f")
#let pct(ref) = val(ref, ".1f") + "%"
// Shows a value in the format ".1e", such as 7.6e−07, as a power of ten
#let sci(shown) = if shown != "" {
  let (digits, power) = shown.replace("\u{2212}", "-").split("e")
  $#digits times 10^#int(power)$
}

#let accent = rgb("#0f4a96")
#let quiet = rgb("#555555")

#set document(
  title: "Predicting the Popularity Band of GitHub Repositories",
  author: cover.at("Prepared by", default: ()),
  date: datetime(year: 2026, month: 12, day: 28), // fixed, so that two builds do not differ
)
#set page(
  paper: "a4",
  margin: (x: 2.4cm, top: 2.2cm, bottom: 2.2cm),
  footer: context [
    #set text(9pt, fill: quiet)
    Popularity of GitHub repositories #h(1fr) Page #counter(page).display() of #counter(page).final().first()
  ],
)
#set text(font: "Libertinus Serif", size: 11pt, lang: "en")
#set par(justify: true, leading: 0.62em, spacing: 0.95em)
#set heading(numbering: "1.1")
#show heading: set text(fill: accent)
#show heading.where(level: 1): set text(15pt)
#show heading.where(level: 1): set block(above: 1.5em, below: 0.8em)
#show heading.where(level: 2): set text(12pt)
#show heading.where(level: 2): set block(above: 1.2em, below: 0.7em)
#show link: set text(fill: accent)
#show raw: set text(size: 1.08em)
#show math.equation.where(block: false): box
#set list(indent: 0.4em, spacing: 0.65em)
#show figure.caption: set text(9.5pt)
#show figure.caption: set align(left)
#show figure.where(kind: table): set figure.caption(position: top)
#show figure.where(kind: table): set block(breakable: false)
#set figure(gap: 0.7em, placement: auto)
#show figure: set block(above: 1.2em, below: 1.3em)

#let stored-rows(name) = if typed-only { () } else { generated.tables.at(name) }
#let picture(name, caption, width: 100%) = figure(
  image("figures/" + name + ".png", width: width), caption: caption,
)
#let grid-table(columns, align, header, rows, size: 9pt) = {
  set text(size)
  set par(justify: false, leading: 0.5em)
  table(
    columns: columns,
    align: align,
    stroke: none,
    inset: (x: 4pt, y: 3.2pt),
    table.hline(stroke: 0.8pt),
    table.header(..header.map(cell => strong(cell))),
    table.hline(stroke: 0.5pt),
    ..rows.flatten(),
    table.hline(stroke: 0.8pt),
  )
}
#let stored-table(name, columns, align, header, caption, size: 9pt) = figure(
  grid-table(columns, align, header, stored-rows(name), size: size), caption: caption,
)

#show: it => if typed-only {
  set heading(numbering: none)
  set page(footer: none)
  set figure(numbering: none)
  show ref: none
  it
} else { it }

// ---------------------------------------------------------------------------------------------
#align(center)[
  #set par(spacing: 0.9em)
  #v(0.3em)
  #text(22pt, weight: "bold", fill: accent)[Predicting the Popularity Band \ of GitHub Repositories]

  #line(length: 30%, stroke: 1.2pt + accent)

  #text(14pt, weight: "bold")[#cover.at("Course", default: "Data Mining")] \
  #text(12pt)[Course Project]

  #if people.len() > 0 {
    v(0.4em)
    grid(
      columns: calc.min(people.len(), 4),
      column-gutter: if people.len() < 4 { 3.2em } else { 1.6em },
      row-gutter: 0.9em,
      ..people.map(((label, value)) => stack(
        spacing: 0.5em, text(10pt, fill: quiet, label), text(12pt, weight: "bold", value),
      ))
    )
  }

  #v(0.3em)
  #text(9.5pt, fill: quiet)[
    Data accessed on 24 December 2026 \
    Project on GitHub #h(0.4em) #link("https://github.com/beratkrmn7/github-popularity-mining")[github.com/beratkrmn7/github-popularity-mining]
  ]
]
#v(0.2em)

#block(fill: rgb("#f1f5fb"), inset: 11pt, radius: 3pt, width: 100%)[
  #text(12pt, weight: "bold", fill: accent)[Abstract]

  *Question.* Can the characteristics of a GitHub repository predict its popularity band (low: 10 to 99 stars, medium: 100 to 999, high: 1,000 or more)?
  *Data.* On 24 December 2026 I collected #num("facts:rows") public repositories through the official GitHub API: all repositories that are not forks, have at least 10 stars and were created on #num("facts:days") random days from 2019 to 2025. The target is the popularity on the day of collection and not a forecast.
  *Methods.* Exploratory analysis, a comparison of owner types with a bootstrap over days, K-means and Ward clustering, three classifiers against two baselines, and anomaly detection with two methods. The classifiers were fitted, tuned and compared on #num("facts:days_train") training days only. The chosen one was evaluated once on the other #num("facts:days_test") days. The descriptive statistics, the comparison of owner types and the anomaly detection use all #num("facts:days") days.

  *Findings.*
  (1) The characteristics carry a real but limited signal. On the test days, a random forest reaches a macro F1 of #val("test_scores:macro_f1:value", ".3f") (95% interval #val("test_scores:macro_f1:low", ".3f") to #val("test_scores:macro_f1:high", ".3f")). Always answering "low" gives #val("facts:always_low_macro_f1", ".3f") on the same days. Random guesses were only scored in cross-validation, where they reach #val("cv_summary:stratified:macro_f1_mean", ".3f") and the forest #val("cv_summary:random_forest:macro_f1_mean", ".3f"). The forest finds only #val("test_scores:recall_high:value", ".0%") of the highly popular test repositories, and #val("test_scores:precision_high:value", ".0%") of its "high" answers are correct.
  (2) The random forest is not clearly the best model. In cross-validation, its lead over gradient boosting is small, and a simple logistic regression has a very similar average precision for the high band. The search for the forest's settings stopped at the edge of a small grid.
  (3) The most informative characteristic is the time since the last push, which may be a result of popularity rather than a reason for it. All results are associations and not causes.
]

= Introduction and research question

GitHub users can mark a repository with a star. Stars are a visible sign of popularity: in a survey of 791 developers, three out of four said that they consider stars before they use or contribute to a project @borges2018. A popular project is easy to recognise by its stars. This report asks whether popular projects also _look_ different: are they larger, better described or more recently updated than others?

*Research question.* Can the characteristics of a GitHub repository predict its popularity band?

*Unit of analysis.* One public repository, observed once, on 24 December 2026.

*Target.* The `popularity_band` is derived from the number of stars: *low* (10 to 99), *medium* (100 to 999) and *high* (1,000 or more). The star count arrives in the same API response as the predictors. The task is therefore to classify the present state of a repository, and it is not a forecast of future stars.

*Why these limits.* Star counts are strongly skewed, so each limit is ten times the one before. The limits are round numbers and were fixed before any data were collected, so they could not be adjusted to the results. The lower limit of 10 stars defines the population: below it, a few people can change the count, and most projects on GitHub are personal and inactive @kalliamvakou2014.

*Imbalance.* #pct("facts:low_percent") of the repositories are in the low band, #pct("facts:medium_percent") in the medium band and only #pct("facts:high_percent") (#num("facts:high")) in the high band. This decides which metrics are useful (Section 6).

*How I worked.* The question, the target and the sampling plan were committed to Git before the main collection. Later rules and the additions of a final review are dated amendments (Section 2.5). Every result is read by a script from the stored tables.

= Data source, collection and ethics

== Source and collection

The data come from one endpoint of the GitHub REST API (version 2026-03-10), `GET https://api.github.com/search/repositories` @githubsearch. For each sampled day I sent this query:

#align(center)[`is:public stars:>=10 created:<day>T00:00:00Z..<day>T23:59:59Z`]

Forks are excluded by the search and checked again by the collector. The API returns at most 100 repositories per page and 1,000 per search. The largest day had #num("facts:largest_day") matches, so no day had to be divided. The collector needed #num("facts:requests") requests between 15:21 and 15:56 UTC on 24 December 2026, and none of them failed. For every day, the number of received repositories equals the total that the API reported. The received table is kept unchanged, with a checksum. The raw table that I hand in differs from it only in the repository ID (Section 2.3). Appendix A has the details.

== Sampling

A search returns at most 1,000 results, so the population cannot be listed directly, and lists of the most starred or most recent projects would be biased. I therefore drew a *cluster sample*: #num("facts:days") random days (seed 42), balanced over the seven years, and _all_ matching repositories of each day. A day holds #num("facts:smallest_day") to #num("facts:largest_day") repositories, #num("facts:rows_per_day") on average.

The price is that repositories from the same day may depend on each other, because they share their age and the events of that day. Intervals and validation therefore work with whole days.

== Ethics note

- *Source and terms.* I used only the official API with one personal access token. The Acceptable Use Policies of GitHub allow researchers to use public, non-personal information if the resulting publications are open access @githubaup. The public project repository includes the analysis code and the source of this report.
- *No scraping.* No web page was scraped, and no restriction was bypassed. A robots.txt check is only required for scraping. I looked anyway: `api.github.com` publishes no such file.
- *Request pacing.* One request at a time and at most 25 searches per minute (the limit is 30 @githublimits), with timeouts and a full stop on HTTP 403 or 429. The token was never stored.
- *Personal data.* Names, links, topic names and descriptions were dropped in memory and never written to disk. Only the length of a description and the number of topics were kept.
- *Not anonymous.* A numeric GitHub ID leads directly to a repository and its owner. The raw table that I hand in therefore has local keys instead. It is still *pseudonymous*: #pct("facts:unique_creation_time_percent") of the creation times appear only once and could be searched. A reduced copy with dates gives exactly the same analysis table, but even there #pct("facts:unique_shared_rows_percent") of the rows have a unique combination of creation day, size, language and description length. I did not look up any repository.
- *Repository history.* On 28 December 2026 I replaced GitHub IDs with local keys in the project files. Older commits retain the original IDs in the same row order, so each row can still be matched to its ID.
- *Open question.* Owners were not asked for consent. Public data may not automatically be redistributed, and I found no clause that clearly allows or forbids sharing a small derived table @githubaup @githubprivacy. It is also not certain that GitHub would call the table non-personal. If GitHub or the instructor objects, I will share only the code, the schema and a small permitted sample.

== Data dictionary

@tab-fields lists the fields of the analysis table. Appendix B gives the full definitions.

#figure(
  grid-table(
    (auto, auto, 1fr),
    (left, left, left),
    ("Field", "Type", "Meaning and role"),
    (
      [`age_days`], [numeric], [Predictor. Days from creation to collection],
      [`days_since_push`], [numeric], [Predictor. Days since the last push to any branch],
      [`size_kb`], [numeric], [Predictor. Size in kilobytes],
      [`n_topics`], [numeric], [Predictor. Number of topics (tags)],
      [`description_length`], [numeric], [Predictor. Characters in the description, 0 if there is none],
      [`language`, `license`], [categorical], [Predictors. Main language and license detected by GitHub],
      [`owner_type`], [categorical], [Predictor. User or organization],
      [`has_homepage`, `has_wiki`], [categorical], [Predictors. Homepage set, wiki enabled],
      [`stars`], [numeric], [Source of the target. Never a predictor],
      [`forks`, `open_issues`], [numeric], [Not predictors: they reflect the same attention as stars. See Section 7],
      [`created_day`], [date], [Group for splitting, validation and intervals],
    ),
  ),
  caption: [Main fields: five numeric and five categorical predictors, and the source of the target.],
) <tab-fields>

== Changes to the plan

The plan was amended six times. @tab-changes in Appendix A gives every change and its reason, and `docs/PROPOSAL.md` keeps the original text. The most important change is the first one: I collected all #num("facts:days") days instead of stopping after 150 highly popular repositories, because a stop that depends on the high band can distort its share. Amendments 1, 2, 3 and 5 were written before the results they affect existed (for the first one, the class counts of 14 days were known). *Two came later:* Amendment 4 corrects a mistake that I found in a first run, whose scores I had already seen. Amendment 6 comes from a final review after all results were known. Its additions are *post hoc*, and it changed no model and no prediction.

== Limitations of the data

- *Coverage.* The sample represents public repositories that are not forks, were created from 2019 to 2025 and have at least 10 stars. Deleted or private ones are missing.
- *Snapshot.* All fields were observed at one moment, together with the stars.
- *Unknown owners.* One owner may appear on several days. Owners are not stored for privacy, so this dependence cannot be measured.
- *Noisy popularity.* Research has found millions of suspected fake stars on GitHub @he2026. I treat stars as a noisy signal and accuse no repository.

= Cleaning and preprocessing

*Rows.* The raw table has #num("facts:rows_raw") rows and the analysis table #num("facts:rows"). There were no duplicates. The only removed row had #num("facts:stars_of_removed_row") stars and was outside the population. No row was removed for being unusual.

*Missing values.* Only two fields have empty cells: `license` (#pct("facts:empty_license_percent")) and `language` (#pct("facts:empty_language_percent")). An empty cell means that GitHub detected nothing, which is an observation in itself. Filling it with the most frequent value would invent a license. Both became a category of their own (`No license`, `None detected`), so no imputation was needed.

*Unusual values.* #num("facts:pushed_before_created") repositories have a last push before their creation. The cause is unknown, and the rows were kept and marked. #num("facts:empty_like") user-owned repositories look empty (at most 1 KB and no language, license, topic or description). They were kept and marked too, and the main results are given with and without them. Neither mark is a predictor.

*Features.* The predictors describe age and activity, size, how easily a project can be found and understood (topics, description, homepage), and its community (language, license, owner). The dates were turned into `age_days` and `days_since_push`: the time since the creation and since the last push, in whole calendar days, are interpretable measures of the age and the activity of a repository. `size_kb`, `n_topics` and `description_length` are used as $log(1 + x)$ (`log1p` in the figures and tables), which turns differences into ratios and reduces the weight of extreme values.

*Encoding and scaling.* Numeric fields are standardised. Categories have no order, so they are one-hot encoded. Two-level fields use one column with a reference level. Levels of `language` and `license` with less than 1% of the training rows are merged, and unknown levels join them. Scaling, merging and encoding are part of a scikit-learn pipeline @pedregosa2011 and are *fitted inside each training fold*.

*One choice was made outside the folds:* which predictors use the logarithm. Two of them, `size_kb` and `description_length`, use it because sizes and lengths differ by ratios. For the other three I had fixed the rule to use it only if it brings the skewness closer to zero, and I applied this rule once, to all #num("facts:days_train") training days. In the final review I repeated it inside each of the #num("facts:log_rule_folds") training folds of the search and of both validation schemes in Section 6. All #num("facts:log_rule_folds_same") gave the same list and exactly the same prepared data, so this choice did not influence the scores.

*Split.* #num("facts:days_train") days (#num("facts:rows_train") repositories) are for training and #num("facts:days_test") days (#num("facts:rows_test")) for testing, with similar shares of the bands. Whole days stay together. The split was made before the exploratory analysis. Its weakness is that the test set has no day from 2019 and #num("facts:days_2025_test") of the #num("facts:days_2025") days from 2025. *The test days were not used to fit, tune or choose a model,* but they are part of the analyses that describe the whole sample (Sections 4 and 7).

*Leakage.* Stars define the target. Forks and open issues grow with the same attention, so they were excluded from the start. `days_since_push` stays in but may be a _consequence_ of popularity. The cross-validation is therefore repeated without it.

= Exploratory analysis and statistical inference

*Rows used.* The descriptive statistics, outlier counts and comparison of owner types use the whole sample (#num("facts:rows") repositories, #num("facts:days") days). The histograms, Q-Q plots, normality tests and relationships with the target prepare the modelling and use only the #num("facts:days_train") training days (#num("facts:rows_train") repositories).

== Descriptive statistics

#stored-table(
  "descriptives",
  (1.5fr, 1fr, 1fr, 1.25fr, 0.9fr, 1.25fr, 1.1fr, 0.9fr, 0.9fr),
  (left,) + (right,) * 8,
  ("", "age (days)", "last push (days)", "size (KB)", "topics", "descr. length", "stars", "forks", "open issues"),
  [Descriptive statistics of all #num("facts:rows") repositories. Variance and standard deviation use the sample formula ($n - 1$). Skewness and kurtosis are corrected for bias, and kurtosis is excess kurtosis (0 for a normal distribution). CV is the standard deviation divided by the mean.],
  size: 8.5pt,
) <tab-descriptives>

@tab-descriptives shows two kinds of variables:

- *Counts and sizes are strongly right-skewed.* The mean number of stars (#num("descriptives_all:stars:mean")) is almost six times the median (#num("descriptives_all:stars:median")), because a few very popular projects pull it up. Size, forks and open issues show the same pattern. The median and the IQR describe a typical repository better here.
- *Ages show little asymmetry.* The mean and the median of `age_days` are close, and the skewness is near 0. The distribution is therefore roughly symmetric, but this does not make it uniform: a bell-shaped distribution has a skewness of 0 as well. The ages take only #num("facts:days") discrete values, one for each sampled creation day.

The CV compares the spread with the mean. It needs a ratio scale with a meaningful zero and a nonzero mean, which counts, sizes and durations have. It is informative for the age (#num("descriptives_all:age_days:cv_percent")%) and the last push (#num("descriptives_all:days_since_push:cv_percent")%). For extremely skewed variables such as the size (#num("descriptives_all:size_kb:cv_percent")%), a few values decide both the mean and the standard deviation, so the CV says little about a typical repository.

The individual modal values of the number of topics, forks and open issues are zero. They do not show which complete profile is the most frequent. Python is the most frequent language (#pct("facts:python_percent")), #pct("facts:organization_percent") of the repositories belong to organizations, and #pct("facts:empty_license_percent") have no license entry (Appendix C).

== Distributions, normality and outliers

#picture("histograms", [Stars, size and time since the last push on the original scale (top) and after $log(1 + x)$ (bottom). #num("facts:rows_train") repositories of the #num("facts:days_train") training days.]) <fig-hist>

@fig-hist shows why some variables are transformed. On the original scale, a single bar holds nearly all sizes. After the transformation the distribution of `size_kb` is almost symmetric (skewness #val("skewness:size_kb:after log1p", ".2f")). For `days_since_push` the transformation would make the skewness worse, so this field stays in days.

*Normality.* The D'Agostino-Pearson test rejects normality for all five numeric predictors ($p < 0.001$), and so do most Shapiro-Wilk tests on small random subsamples (Appendix C). I read these p-values with caution. Both tests assume independent observations, but repositories created on the same day may depend on each other. With #num("facts:rows_train") rows, even small departures from normality also become significant. I therefore look at the Q-Q plots, the shape, the skewness and the meaning of each variable as well. Only the transformed size comes near a normal distribution. Topics and descriptions have many zeros, and the ages take discrete steps. The later methods do not need normality.

*Outliers (all #num("facts:days") days).* The 1.5 × IQR rule flags #num("outliers:stars:n_high") star counts (#val("outliers:stars:flagged_percent", ".0f")%), among them every highly popular repository, and #num("outliers:size_kb:n_high") sizes, of which only #num("outliers:log1p(size_kb):n_high") remain after the transformation. Most flags describe skewed distributions. I could not verify a few extreme values: two descriptions with more than 100,000 characters cause #val("facts:extreme_descriptions_variance_percent", ".0f")% of the variance of this field. *All values were retained:* removing the flagged star counts would remove the whole high band.

== Relationships

#picture("correlations", [Spearman correlations on the #num("facts:days_train") training days. Stars, forks and open issues are shown for understanding and are not predictors.], width: 70%) <fig-corr>

@fig-corr uses rank correlations, because the variables are skewed and have extreme values. No predictor has a strong monotonic relationship with stars. The strongest correlation is that of `days_since_push` (#val("spearman_training_days:days_since_push:stars", ".2f")). Forks (#val("spearman_training_days:forks:stars", ".2f")) and open issues (#val("spearman_training_days:open_issues:stars", ".2f")) have higher correlations with stars than any predictor, which supports the decision to exclude them.

#picture("box_plots", [Numeric predictors by popularity band on the training days. Whiskers reach 1.5 IQR.]) <fig-box>

A weak correlation over all repositories can hide a large difference at the top. In @fig-box the median time since the last push falls from #num("medians_by_band_training_days:low:days_since_push") days in the low band to #num("medians_by_band_training_days:high:days_since_push") days in the high band. The median size and the median number of topics are also higher there, and the median age hardly differs. A missing description is rarer in the high band (#val("facts:no_description_high_percent", ".0f")%) than in the low band (#val("facts:no_description_low_percent", ".0f")%). All boxes overlap strongly, so no single predictor separates the bands. These are associations: popularity may bring pushes and not only the other way round. A scatter plot is in Appendix C.

== Hypothesis test and confidence interval

*Question.* Do repositories of organizations and of users differ in popularity?

*Planned hypotheses.* H#sub[0]: the distributions of star counts are the same for organization-owned and user-owned repositories. H#sub[1]: the distributions differ. The test is two-sided at the significance level $alpha = 0.05$.

*Planned test.* Mann-Whitney U compares ranks, so the skewness of stars is no problem, and ties are corrected for. The result is $U$ = #num("owner_type_comparison:u_statistic:all repositories") with $p < 0.001$. This conventional p-value requires independent observations. I cannot assume this for single repositories, because they were sampled in groups that share a creation day. *On its own, the p-value is not enough to reject H#sub[0].*

*Planned intervals.* I therefore rely on the size of the effect, with 95% percentile intervals from a cluster bootstrap @cameron2008 (10,000 resamples, seed 42). It resamples whole days, so the dependence between repositories of one day is preserved. It treats the sampled days as approximately independent, although one owner may appear on several days, and it does not keep the fixed number of days per year of my sample. If the sampling were repeated many times, about 95% of such intervals should contain the true value, but for these reasons the coverage is only approximate.

*Result.* The rank-biserial correlation is #val("owner_type_comparison:rank_biserial:all repositories", ".3f") (95% interval #val("owner_type_comparison:rank_biserial_low:all repositories", ".3f") to #val("owner_type_comparison:rank_biserial_high:all repositories", ".3f")), which is a small effect. It is the probability that a random organization repository has more stars than a random user repository, minus the opposite probability. The medians are #num("owner_type_comparison:median_organization:all repositories") stars for organizations and #num("owner_type_comparison:median_user:all repositories") for users. The share of highly popular repositories is #val("owner_type_comparison:high_share_organization:all repositories", ".1%") for organizations and #val("owner_type_comparison:high_share_user:all repositories", ".1%") for users, a difference of #val("owner_type_comparison:difference:all repositories", ".2%").trim("%") percentage points (95% interval #val("owner_type_comparison:difference_low:all repositories", ".2%").trim("%") to #val("owner_type_comparison:difference_high:all repositories", ".2%").trim("%")).

*Conclusion of the planned analysis.* Equal star distributions would imply a rank-biserial correlation of 0. Assuming approximately independent creation days, the interval over days excludes 0. This is evidence against H#sub[0] at the 5% level and for a small difference between the two owner types.

*Post-hoc sensitivity analysis.* In the final review, when all results were known, I added a test that was *not planned*. Every day has one vote, and the test has its own hypotheses. H#sub[0]: among the sampled days without a tie, either owner type is equally likely to have the larger proportion of highly popular repositories. H#sub[1]: the probabilities differ. It is an exact sign test, two-sided with $alpha = 0.05$. Organizations have the larger proportion on #num("owner_type_comparison:days_organization_higher:all repositories") days and users on #num("owner_type_comparison:days_user_higher:all repositories") ($p$ = #sci(val("owner_type_comparison:sign_test_p:all repositories", ".1e"))). On the training days alone it is #num("owner_type_comparison:days_organization_higher:training days only") against #num("owner_type_comparison:days_user_higher:training days only") ($p$ = #sci(val("owner_type_comparison:sign_test_p:training days only", ".1e"))). There was no tie (@tab-owner). The sign test also needs independent days. It supports that the pattern is consistent across creation days, but it is *no direct test of equal star distributions*.

*Meaning.* Statistical significance is not practical importance. For a typical repository the difference is small. It is clearer at the top, where the share for organizations is more than twice as large. It is also no evidence of a cause: successful personal projects may move to an organization.

= Clustering

== Method

*Question.* Do repositories form groups with similar characteristics?

I used the five numeric predictors, transformed and standardised, with Euclidean distances. They describe the age, activity, size and documentation of a project. Categories were only used to describe the finished clusters, because K-means needs means, and a mean language has no meaning. Clusters were built on the #num("facts:days_train") training days. I *did not compare them with popularity*, because the course handout requires the approval of the instructor for this.

== Number of clusters

#picture("cluster_k_curves", [K-means for k = 2 to 10 on the #num("facts:days_train") training days. Left: elbow curve. Centre: mean silhouette. Right: agreement with the main result (adjusted Rand index @hubert1985, 1 = identical) when days are resampled or other random starts are used. Dots are medians, and light lines reach down to the 5% quantile.]) <fig-k>

*Search range.* I compared k = 2 to 10. At least two clusters are needed, because a silhouette compares the distance to the own cluster with the distance to the nearest other cluster. The upper limit is a practical choice for an exploratory analysis of five features: few clusters mix different kinds of repositories, and many give small groups that are hard to interpret. This range does not rule out structure at a larger k.

*Choice of k.* My rule was the highest mean silhouette, or the smallest k within 0.01 of it. It selects *k = #num("clustering_summary.json:k")* with a value of #val("clustering_k:4:silhouette", ".3f") (@fig-k). This was close: k = 3 has #val("clustering_k:3:silhouette", ".3f"), which is #val("facts:silhouette_lead", ".3f") lower and just outside the tolerance. The elbow curve bends at about the same place but not sharply, so it would not settle the question alone. The choice is also the most stable one: when whole days are resampled 100 times, the median agreement is #val("clustering_k:4:bootstrap_ari_median", ".2f"). Single random starts can fail, however (worst case #val("clustering_k:4:seed_ari_min", ".2f")), so the main result keeps the best of ten starts.

*The structure is weak.* By a common rule of thumb, a mean silhouette of 0.25 or less means no substantial structure, and values up to 0.50 a weak one that could be artificial @kaufman1990. My value is at the lower end.

== Second method and projection

#picture("cluster_dendrogram", [Ward clustering of a random subsample of 5,000 training rows, last 30 branches. Ward always joins the two clusters whose union increases the variance within clusters the least.]) <fig-tree>

Ward clustering (@fig-tree) needs the distances between all pairs of rows, so it runs on 5,000 random rows. Cut into #num("clustering_summary.json:k") clusters, it agrees only partly with K-means (adjusted Rand index #val("clustering_k:4:ward_ari", ".2f")), and its own silhouette is highest for k = #num("facts:ward_best_k"). It does not confirm my choice of k independently.

#picture("cluster_pca", [Training rows on the first two principal components of the standardised features. Each panel highlights one cluster.]) <fig-pca>

In the projection of @fig-pca there are *no gaps* between clusters 1, 2 and 3. K-means cuts one continuous cloud into pieces. The two components show #val("facts:pca_both_percent", ".0f")% of the variance, so some structure may be hidden.

== Profiles

#stored-table(
  "clusters",
  (auto, auto, auto, 0.8fr, 1.1fr, 0.8fr, 0.85fr, 0.85fr, 1.2fr, 1.15fr),
  (left, left) + (right,) * 8,
  ("", "Description", "Repositories", "Age (days)", "Last push (days)", "Size (MB)", "Topics", "Descr. length", "No license (%)", "Homepage (%)"),
  [Cluster profiles on the original scale, #num("facts:rows_train") training repositories: medians of the features and shares of two categories.],
  size: 8.5pt,
) <tab-clusters>

@tab-clusters gives each cluster a plain description. Clusters 1 and 4 differ in documentation, and clusters 2 and 3 in age and activity. Licenses and homepages were not used for clustering but fit the picture: they are most common where topics and descriptions are filled in.

*Are the clusters only "zero or not zero"?* #val("facts:no_topics_train_percent", ".0f")% of the training rows have no topics and #val("facts:no_description_train_percent", ".0f")% have no description. A rule that knows only these two facts places #val("clustering_summary.json:share_placed_by_zero_rule", ".0%") of the repositories in their cluster, below the limit of 90% that I had fixed in advance. So the clusters are more than this division, but *cluster 4 is essentially just that*: it holds #val("facts:no_description_in_cluster_4_percent", ".0f")% of the repositories without a description. Cluster 1 holds #val("facts:topics_in_cluster_1_percent", ".0f")% of those with topics.

*Sensitivity.* The result depends on the choice of features. Adding the three two-level fields changes it clearly (agreement #val("clustering_sensitivity:two-level columns added:ari_with_main_result", ".2f")), and so does leaving out topics (#val("clustering_sensitivity:without n_topics:ari_with_main_result", ".2f")). Another scaling (#val("clustering_sensitivity:scaled by median and IQR:ari_with_main_result", ".2f")) and leaving out the empty-like rows (#val("clustering_sensitivity:without empty-like rows:ari_with_main_result", ".2f")) hardly matter. The four clusters are a useful summary of the sample, but not proof of natural types of repositories.

= Classification

== Setup

*Metrics.* Always answering "low" is right in #pct("facts:low_percent") of the cases and useless, so accuracy cannot be the main metric. Models were chosen by *macro F1*, the plain mean of the F1 scores of the three bands. For the high band I add the precision-recall curve and the average precision, which are more informative than ROC curves when one class is rare @saito2015. I therefore do not report ROC-AUC for the classification.

*Models.* Two baselines (always "low", and random guesses with the class shares), logistic regression, random forest @breiman2001 and histogram gradient boosting. For each model I searched a grid of settings, #num("facts:settings_tried") combinations in total (Appendix E). Class weights were part of the search. For all three models, balanced weights won.

*Validation.* Five folds that keep whole days together. The search used folds that also balance the bands. The final comparison is repeated three times with random folds, which gives #num("facts:folds") held-out folds per model. These folds are *not balanced*: the share of high repositories lies between #pct("facts:fold_high_percent_min") and #pct("facts:fold_high_percent_max"). A single division with balanced bands gives nearly the same scores (Appendix E).

*Limits of the search.* The grids were small and were not extended afterwards. The best gradient boosting lies at the edge of its grid in all three settings. For the *random forest*, the best `max_features` (0.3) is also at the edge, because only two values were tried. Both models might improve with a wider search.

== Results of the cross-validation

#stored-table(
  "comparison",
  (1.8fr, 1.3fr, 1.3fr, 1.3fr, 0.7fr, 0.65fr, 1.35fr, 0.6fr),
  (left,) + (right,) * 7,
  ("Model", "Macro F1", "Accuracy", "Weighted F1", "Prec. high", "Rec. high", "Avg. prec. high", "Fit (s)"),
  [Cross-validation on #num("facts:days_train") days: mean ± standard deviation over #num("facts:folds") folds. The folds overlap between repetitions, so the standard deviation shows the spread and is not a standard error. "Fit" is the median training time for one fold.],
  size: 8.5pt,
) <tab-cv>

@tab-cv leads to five observations:

- *All models beat both baselines in macro F1,* but the level is modest.
- *The random forest has the highest mean macro F1, but its lead is small.* It is ahead of the gradient boosting by #val("facts:forest_ahead_mean", ".3f") on average and in #num("facts:forest_ahead_folds") of #num("facts:folds") folds, and these paired differences have a standard deviation of #val("facts:forest_ahead_sd", ".3f"). I do not claim that the forest is better in general. It was chosen because my rule was the highest mean.
- *The logistic regression is weaker in macro F1, but its average precision is very similar* (#val("cv_summary:logistic_regression:ap_high_mean", ".4f") and #val("cv_summary:random_forest:ap_high_mean", ".4f") for the forest). Average precision judges how a model _ranks_ the repositories by their probability of being high. Precision and recall judge the band that it _predicts_, and there the two differ: the logistic regression finds #val("cv_summary:logistic_regression:recall_high_mean", ".0%") of the high band with a precision of #val("cv_summary:logistic_regression:precision_high_mean", ".0%"), the forest #val("cv_summary:random_forest:recall_high_mean", ".0%") with #val("cv_summary:random_forest:precision_high_mean", ".0%"). Similar means do not prove that the models are equivalent: in single folds, the average precision of the forest lies between #val("facts:ap_gap_lowest", ".3f").trim("\u{2212}") below and #val("facts:ap_gap_highest", ".3f") above that of the logistic regression.
- *Better macro F1 costs accuracy.* Balanced weights give up correct "low" answers to find medium and high repositories.
- *Cost and readability.* All models need only seconds. The logistic regression has readable coefficients. The two tree models consist of hundreds of trees and need a tool such as permutation importance.

#picture("cv_macro_f1", [Macro F1 of every held-out fold (dots) and means (lines). Left: whole days kept together, or single repositories assigned at random. Right: with and without `days_since_push`. "Most frequent" is always "low", and "stratified" is the random guess.]) <fig-cv>

@fig-cv answers two questions. *Does the validation scheme matter?* Hardly. Plain stratified folds give the same mean for the random forest (#val("cv_summary:random_forest/plain:macro_f1_mean", ".3f")). I expected them to look better, because they mix repositories of the same day. *Does the last push matter?* Yes. Without it, the random forest falls to #val("cv_summary:random_forest/without_push:macro_f1_mean", ".3f") in macro F1 and to #val("cv_summary:random_forest/without_push:ap_high_mean", ".3f") in average precision, where the logistic regression is then better (#val("cv_summary:logistic_regression/without_push:ap_high_mean", ".3f")). Part of the result rests on a field that may be a consequence of popularity.

By creation year, the macro F1 lies between #val("cv_by_year:2025:macro_f1", ".2f") (2025) and #val("cv_by_year:2019:macro_f1", ".2f") (2019). Without the empty-like rows it is unchanged (#val("cv_without_empty_like:without empty-like:macro_f1", ".2f"), Appendix E).

== Feature interpretation

#picture("permutation_importance", [Permutation importance of the random forest: drop in macro F1 when one raw column of a held-out fold is shuffled.], width: 72%) <fig-importance>

`days_since_push` matters most (@fig-importance). Its importance (#val("permutation_importance_summary:days_since_push:mean", ".3f")) is more than twice that of `size_kb` (#val("permutation_importance_summary:size_kb:mean", ".3f")), followed by age and topics. Owner type, license, wiki, homepage and description length add almost nothing once the other fields are known, although the bands differ in them. This describes the model and *shows no causes:* pushing more often need not bring stars. Related fields, such as age and last push, share their importance.

== Final test

The model and its settings were committed first. Then the random forest was fitted on all training days and applied *once* to the #num("facts:days_test") test days. Nothing was changed afterwards.

#stored-table(
  "test_result",
  (1.6fr, 0.8fr, 1.3fr, 1.1fr, 1fr),
  (left,) + (right,) * 4,
  ("Score", "Test", "95% interval", "Cross-validation", "Always “low”"),
  [Final test on the #num("facts:rows_test") repositories of the #num("facts:days_test") test days. The intervals come from a bootstrap over the test days (10,000 resamples, seed 42).],
) <tab-test>

*The overall scores agree with the cross-validation* (@tab-test). The macro F1 is #val("test_scores:macro_f1:value", ".3f"), close to the #val("cv_summary:random_forest:macro_f1_mean", ".3f") from before. *The high band is weaker:* recall falls from #val("cv_summary:random_forest:recall_high_mean", ".2f") to #val("test_scores:recall_high:value", ".2f"), and the earlier value lies just above the interval. I had expected lower scores in writing before the test: #num("facts:days_2025_test") of the #num("facts:days_test") test days are from 2025, the weakest year in cross-validation, and none is from 2019, the strongest. The average precision of #val("test_scores:ap_high:value", ".3f") is about #val("facts:test_ap_over_share", ".1f") times the share of high repositories (#pct("facts:high_test_percent")). This is clearly better than guessing, but far from reliable. The intervals are *rough* and may be too narrow, because they rest on only #num("facts:days_test") days @cameron2008. They do not include the uncertainty of the fitted model.

*Could the mix of years play a role?* As a descriptive check, I averaged the macro F1 scores of the single years in the cross-validation (Appendix E), with the number of repositories per year as weights. With the counts of the training days the mean is #val("facts:year_mix_macro_f1_train", ".3f"), and with those of the test days it is #val("facts:year_mix_macro_f1_test", ".3f"). Macro F1 is not linear, so such a mean is generally not the macro F1 of the pooled predictions, and this is no exact decomposition of the difference. The years may contribute to the lower score, but this is not proven.

*Why is accuracy lower than for always "low" (#val("test_scores:accuracy:value", ".3f") against #val("facts:always_low_accuracy", ".3f")), although macro F1 is higher?* With balanced weights, the model calls #num("facts:test_low_called_higher") low repositories medium or high, and each of them costs accuracy. In return it finds #num("test_confusion:medium:medium") medium and #num("test_confusion:high:high") high repositories, where the trivial rule finds none. Accuracy and weighted F1 follow the #val("facts:low_test_percent", ".0f")% of low repositories. Macro F1 counts the three bands equally.

#figure(
  grid(
    columns: (3.9fr, 2.4fr),
    image("figures/test_confusion.png"), image("figures/test_precision_recall.png"),
  ),
  caption: [Left: confusion matrices in cross-validation (counts per repetition) and on the test days. Right: precision-recall curve for the high band on the test days.],
) <fig-test>

== False positives and false negatives

Imagine a tool that suggests widely used projects. A *false positive* is a little-known project that the tool presents as highly popular, so users may trust it too much. A *false negative* is a highly popular project that the tool does not show.

- *False negatives.* The model misses #num("test_high_band_errors:false negative (high, missed):repositories") of #num("facts:high_test") highly popular test repositories, and about half of the high band is taken for medium (@fig-test). The missed ones are quiet: their median last push was #val("test_high_band_errors:false negative (high, missed):median_days_since_push", ".0f") days ago, compared with #num("test_high_band_errors:true positive (high, found):median_days_since_push") day for those that are found.
- *False positives.* #num("test_high_band_errors:false positive (not high, flagged):repositories") repositories are wrongly called high, #val("facts:test_wrong_per_correct", ".1f") for every correct one. They look like popular projects (large, with topics, pushed #num("test_high_band_errors:false positive (not high, flagged):median_days_since_push") days ago), but their median is about #val("test_high_band_errors:false positive (not high, flagged):median_stars", ".0f") stars.

- *Medium band.* Only #val("test_scores:precision_medium:value", ".0%") of the "medium" answers are right, and #val("test_scores:recall_medium:value", ".0%") of the medium repositories are found. Most of the others are called low.

*A well-maintained project is not always a known one.* Information about attention, for example who recommends a project, is not in my data and could be what the model lacks.

= Extension: anomaly detection

== Question and definition

*Question.* Which repositories have a combination of stars, forks and open issues that is unusual for their age?

*What "unusual" means.* Each repository is a point with four standardised coordinates: stars, forks and open issues (each as $log(1 + x)$) and age. It is unusual if few other repositories lie near this point. This is a statement about position, not about errors or manipulation, and *I do not claim that any repository has fake stars*.

== Methods and parameters

- *Isolation Forest* @liu2008 separates points by random cuts. Points that are isolated after few cuts get a high score. I used 500 trees with 256 rows each.
- *Local Outlier Factor (LOF)* @breunig2000 compares the density around a point with the density around its nearest neighbours. I used 100 neighbours. Up to #num("anomaly_summary.json:largest_group_of_identical_rows") repositories have identical values, so the number should be clearly larger than that.

Each method flags the 1% with the highest scores (#num("anomaly_summary.json:flagged.lof") repositories). The 1% is a convention and not an estimate of how many anomalies exist. All #num("facts:days") days are used, because nothing is predicted.

== Results

#picture("anomaly_flagged", [Flagged repositories (coloured) among all #num("facts:rows") repositories (grey). Top: forks against stars. Bottom: open issues against stars.]) <fig-flagged>

#stored-table(
  "anomaly_methods",
  (1.8fr, 1fr, 1fr, 1fr),
  (left,) + (right,) * 3,
  ("", "All repositories", "Isolation Forest", "LOF"),
  [What the two methods flag. "Extreme in at least one value" means that stars, forks or open issues lie in the top 1% of their column. The last three patterns were chosen after looking at the flagged repositories.],
) <tab-anomaly>

*The two methods answer different questions* (@fig-flagged, @tab-anomaly). They share only #num("anomaly_summary.json:flagged_by_both") of their #num("anomaly_summary.json:flagged.lof") flags. The Jaccard index (shared flags divided by all flags of both methods) is #val("anomaly_agreement:1.0:jaccard", ".2f"). This is far above the value expected by chance (#val("anomaly_agreement:1.0:jaccard_by_chance", ".3f")) and still low.

- *Isolation Forest mainly flags the largest projects.* #val("anomaly_groups:extreme_in_one_value_percent:all isolation_forest", ".0f")% of its flags are extreme in at least one value, and #val("facts:forest_flags_among_most_starred_percent", ".0f")% are among the 1% with the most stars.
- *LOF flags more unusual combinations.* #val("anomaly_patterns:more forks than stars:lof", ".0f")% of its flags have more forks than stars, compared with #val("anomaly_patterns:more forks than stars:all_repositories", ".0f")% of all repositories. Others have no forks, or more open issues than stars. Still, #val("anomaly_groups:extreme_in_one_value_percent:all lof", ".0f")% are extreme in at least one value.

The reasons are unknown. People may, for example, fork a project for a course without starring it, but I could not verify this. Appendix F shows examples. Of the #num("facts:empty_like") empty-like repositories, Isolation Forest flagged #num("anomaly_summary.json:empty_like_flagged.isolation_forest") and LOF #num("anomaly_summary.json:empty_like_flagged.lof"). Most of them therefore received no anomaly flag under the selected settings.

== Evaluation and sensitivity

There are no labels, so precision and recall cannot be computed. Instead I broke the relationship on purpose: 1% of the rows were selected at random and received the stars of another random repository. Then both methods were fitted again, and I counted the flagged rows (20 repetitions). By chance, some rows received the number of stars that they already had. They are not counted as changed (a correction of the final review): of #num("anomaly_check:lof:selected_rows") selected rows, #num("anomaly_check:lof:changed_rows") really changed and #num("anomaly_check:lof:unchanged_draws") stayed identical.

#picture("anomaly_check", [Share of the changed rows that is flagged, by size and direction of the change. The dashed line is chance. For large decreases, Isolation Forest had flagged more of these rows before the change (Appendix F).]) <fig-check>

LOF flags #num("anomaly_check:lof:flagged") of these rows. That is #pct("anomaly_check:lof:flagged_percent") of the changed rows, or #pct("anomaly_check:lof:selected_flagged_percent") of all selected ones. Isolation Forest flags #num("anomaly_check:isolation_forest:flagged"), which is #pct("anomaly_check:isolation_forest:flagged_percent") in both cases and *less than chance* (1%). Before the change, #pct("anomaly_check:lof:flagged_before_percent") and #pct("anomaly_check:isolation_forest:flagged_before_percent") of the same rows were flagged. The areas under the ROC curve for changed against unchanged rows are #val("anomaly_check:lof:roc_auc", ".2f") and #val("anomaly_check:isolation_forest:roc_auc", ".2f") (0.5 is chance). *So both methods miss most of these anomalies.* One reason is that #val("facts:small_exchanges_percent", ".0f")% of the changes are smaller than a factor of 3. For large changes the methods differ clearly (@fig-check): if the stars grow by more than a factor of 10, LOF flags #val("facts:large_increase_found_lof", ".0f")% of the rows and Isolation Forest #pct("facts:large_increase_found_isolation_forest"), probably because the largest projects already fill its top 1%.

*Sensitivity.* Other seeds hardly change Isolation Forest (Jaccard index #val("facts:forest_seed_jaccard_min", ".2f") to #val("facts:forest_seed_jaccard_max", ".2f")). LOF depends more on its setting (50 or 200 neighbours: #val("facts:lof_jaccard_50_neighbours", ".2f") and #val("facts:lof_jaccard_200_neighbours", ".2f")). Thresholds of 0.5% and 2% lead to the same conclusion (Appendix F).

*Limits.* The check covers one kind of anomaly that I made myself and does not prove that the real flags are correct. No expert reviewed the flagged projects, because their names are not stored. The oldest and youngest repositories are flagged more often, which may partly be an effect of the methods: these points have neighbours on one side only. LOF easily gives high scores to points next to a crowd of identical small repositories. Some of its flags without forks, with a median of only #num("anomaly_summary.json:without_forks.median_stars_of_lof_flags") stars, may come from this.

= Discussion and conclusion

== Answer to the research question

*Only to a limited degree.* The characteristics of a repository contain a signal about its popularity, and it also holds on the #num("facts:days_test") test days. There, the macro F1 of #val("test_scores:macro_f1:value", ".3f") is clearly above the #val("facts:always_low_macro_f1", ".3f") of always answering "low". (In cross-validation, the forest reaches #val("cv_summary:random_forest:macro_f1_mean", ".3f") and random guesses #val("cv_summary:stratified:macro_f1_mean", ".3f").) But most highly popular repositories are missed and most "high" answers are wrong. In this sample, popular projects tend to be active, large and tagged with topics. Many little-known projects are too. The answer holds for public repositories with at least 10 stars on one day, not for all of GitHub, and is no forecast.

The other parts fit this picture: weak relationships and overlapping bands in the exploration, no clearly separated clusters, and unusual combinations whose reasons are unknown.

== Limitations

- *Associations, not causes.* Popularity may bring pushes, topics, a homepage or a license, and not the other way round. Without `days_since_push` the results are weaker.
- *Few days.* The sample has #num("facts:days") days and therefore #num("facts:days") different ages. The test has #num("facts:days_test") days, none of them from 2019. All intervals assume that different days are independent.
- *The model choice is not settled.* The random forest leads the gradient boosting by little, both stopped at the edge of small grids, and the logistic regression has a very similar average precision. Another reasonable rule could have chosen another model.
- *Slightly optimistic cross-validation.* Settings were searched and compared on the same training days. This and the mix of years may contribute to the lower test result.
- *Split without a random draw.* The split method ignores its seed here. Its rule was fixed in advance.
- *Noisy target.* Stars measure attention and not quality or use.

== Conclusion and future work

What a repository looks like today says something, but not much, about how popular it is. A useful tool would need information about attention, such as links from other sites.

Next steps: (1) collect the same repositories again months later, so that characteristics come _before_ the change in stars; (2) search wider grids and tune the cut-off for the high band inside the cross-validation; (3) add more test days; (4) compare the clusters with popularity, if the instructor approves.

#{
  set text(9.5pt)
  set par(leading: 0.55em, spacing: 0.68em)
  bibliography("references.bib", title: "References", style: "ieee")
}

// ---------------------------------------------------------------------------------------------
#pagebreak()
#counter(heading).update(0)
#set heading(numbering: "A.1")
#show heading.where(level: 1): it => block(above: 1.6em, below: 0.8em, text(14pt, fill: accent)[Appendix #counter(heading).display("A"). #it.body])
#metadata("appendix") <appendix-start>
#set figure(placement: none)

= Collection details and changes to the plan

@tab-api gives the technical details that are needed to repeat the collection. @tab-changes lists the amendments to the plan (Section 2.5).

#figure(
  grid-table(
    (auto, 1fr),
    (left, left),
    ("Item", "Value"),
    (
      [Endpoint], [`GET https://api.github.com/search/repositories`, API version 2026-03-10],
      [Accessed], [24 December 2026, 15:21 to 15:56 UTC],
      [Query], [`is:public stars:>=10 created:<day>T00:00:00Z..<day>T23:59:59Z`],
      [Pages], [100 repositories per page, all pages of every day],
      [Requests], [#num("facts:requests") requests, #num("facts:requests_failed") of them failed],
      [Rows received], [#num("facts:rows_raw"), of which #num("facts:raw_below_10_stars") had fewer than 10 stars],
      [Pilot], [24 more requests on one day outside the sample, before the main run. No record was stored],
      [Pacing], [One request at a time, at least 2.4 seconds apart. Timeouts of 10 seconds (connection) and 60 seconds (answer). At most four attempts],
      [Blocking], [Full stop on HTTP 403 or 429. The earliest time to resume is stored],
      [Seed], [42 for the 60 days. The list of days is in the proposal],
      [Software], [Python 3.12. All package versions are fixed in `requirements.txt`],
    ),
  ),
  caption: [How the data were collected. The full log is in `docs/COLLECTION_LOG.md`.],
) <tab-api>

#figure(
  grid-table(
    (auto, auto, 1.25fr, 1.4fr),
    (left, left, left, left),
    ("No.", "Date", "Change", "Reason"),
    (
      [1], [24 Dec], [All 60 days are collected. The original plan stopped at 5,000 repositories and 150 high ones, which was reached after 14 days], [14 days give only 14 different ages and few high repositories. A stop that depends on the high band can distort its share. Class counts were known, relationships were not],
      [2], [24 Dec], [Rules for the split, for cleaning and for inference], [The proposal left them open. Written before the cleaned table existed],
      [3], [25 Dec], [Rules for clustering, classification and the single test. The split is not drawn again], [The exploratory analysis had seen the target on the training days. A new split would have moved some of them into the test set],
      [4], [25 Dec], [The three repetitions of the cross-validation assign days to folds at random], [`StratifiedGroupKFold` ignores the seed for these data, so all three repetitions were identical],
      [5], [25 Dec], [Question, settings and checks for the anomaly detection], [The proposal named only the methods. Written before any score was computed],
      [6], [28 Dec], [Comparison of owner types day by day, check of the transformations in every fold, corrected denominator in the anomaly check, local keys instead of GitHub IDs], [The usual p-value assumes independent rows. The other points check or correct my own statements. Written after all results were known],
    ),
  ),
  caption: [The amendments to the plan and their reasons.],
) <tab-changes>

= Data dictionary

@tab-dictionary defines every field of the analysis table. @tab-features is the final list of predictors with their preparation.

#figure(
  grid-table(
    (auto, auto, 1fr, auto),
    (left, left, left, left),
    ("Field", "Type, unit", "Definition", "Role"),
    (
      [`popularity_band`], [text], [low: 10 to 99 stars, medium: 100 to 999, high: 1,000 or more], [target],
      [`created_day`], [date, UTC], [Day of creation], [group],
      [`age_days`], [integer, days], [Day of collection minus day of creation], [predictor],
      [`days_since_push`], [integer, days], [Day of collection minus day of the last push to any branch], [predictor],
      [`size_kb`], [integer, KB], [Repository size reported by GitHub], [predictor],
      [`n_topics`], [integer], [Number of topics, at most 20], [predictor],
      [`description_length`], [integer, characters], [Length of the description, 0 if there is none], [predictor],
      [`language`], [text], [Main language. `None detected` if GitHub found none], [predictor],
      [`license`], [text], [SPDX identifier. `No license` if GitHub found no license file, `NOASSERTION` if it could not match the license], [predictor],
      [`owner_type`], [text], [`User` or `Organization`], [predictor],
      [`has_homepage`], [yes/no], [A homepage address is set], [predictor],
      [`has_wiki`], [yes/no], [The wiki is enabled, which is the default], [predictor],
      [`stars`], [integer], [Number of users who starred the repository], [source of target],
      [`forks`], [integer], [Number of forks], [extension only],
      [`open_issues`], [integer], [Open issues, including pull requests], [extension only],
      [`archived`], [yes/no], [The owner made the repository read-only], [description],
      [`pushed_before_created`], [yes/no], [The last push is earlier than the creation. Cause unknown], [mark],
      [`is_empty_like`], [yes/no], [At most 1 KB, no language, license, topic or description, owned by a user], [mark],
      [`split`], [text], [`train` or `test`], [split],
    ),
    size: 8.5pt,
  ),
  caption: [All fields of `data/processed/repositories_clean.csv`. The source of every field is the search endpoint. The raw table is described in `docs/DATA_DICTIONARY.md`.],
) <tab-dictionary>

#stored-table(
  "features",
  (1.2fr, 1fr, 2.2fr),
  (left, left, left),
  ("Predictor", "Type", "Preparation, fitted on the training rows"),
  [Final list of predictors. "Reference" is the level that has no column of its own.],
  size: 8.5pt,
) <tab-features>

= Additional exploratory results

*Normality and outliers.* @fig-qq and @tab-normality use the training days and support the text of Section 4.2: the ages end abruptly at the limits of the sample, and topics and descriptions have many zeros. @tab-outliers lists all flags of the 1.5 × IQR rule. The p-values in @tab-normality assume independent observations and are only indicative. The logarithm removes nearly all flags of size and topics. For the description length it creates new ones at the lower end, because the zeros now lie far from the other values.

#picture("qq_plots", [Normal Q-Q plots on the scale used for modelling, training days. Points on the line would mean a normal distribution. Only the transformed size follows it, except at the ends.]) <fig-qq>

#stored-table(
  "normality",
  (1.7fr, 1fr, 1fr, 1fr, 1fr, 1.5fr),
  (left,) + (right,) * 5,
  ("Variable", "Skewness", "Excess kurtosis", "K²", "p", "Shapiro-Wilk rejects (%)"),
  [D'Agostino-Pearson test (K²) on all #num("facts:rows_train") training rows, and share of 200 random subsamples of 500 rows in which the Shapiro-Wilk test rejects normality at the 5% level.],
) <tab-normality>

#stored-table(
  "outliers",
  (1.8fr, 1fr, 1fr, 0.9fr, 0.9fr, 0.9fr),
  (left,) + (right,) * 5,
  ("Variable", "Lower limit", "Upper limit", "Below", "Above", "Flagged (%)"),
  [Values flagged by the 1.5 × IQR rule, all 60 days. All were retained. After the transformation, the low flags of the description length are almost all repositories without a description.],
) <tab-outliers>

*Pushes before the creation.* In @fig-scatter (left), most points lie on or below the dashed diagonal, because a repository is normally not pushed before it exists. The data contain exceptions. Compared by *timestamp*, #num("facts:pushed_before_created") repositories in the complete dataset have a last push before their creation, #num("facts:pushed_before_created_train") of them on the training days. Compared by *calendar day*, the last push is earlier for #num("facts:pushed_on_earlier_day") repositories in the complete dataset and for #num("facts:pushed_on_earlier_day_train") on the training days. Only these lie above the diagonal, by up to #num("facts:pushed_most_days_earlier_train") days on the training days and #num("facts:pushed_most_days_earlier") days in the complete dataset. I could not verify the cause reliably, so all of these repositories were retained and marked.

*Relationships.* Among repositories older than 1,500 days, many last pushes fall into December 2022 and January 2023, with a peak on 8 December. One possible reason for the January part is automated security updates after the advisory for the package json5 @json5. I did not verify this, and it cannot explain the peak in December. On the right of @fig-scatter, repositories with very many stars are most common where the last push is recent. @tab-owner holds all results of Section 4.4. They are nearly the same without the empty-like repositories and on the training days alone. @fig-owner shows the comparison for every number of stars. Both groups start at 100%, because every repository in the population has at least 10 stars. At every higher number of stars in the data, the observed share is larger for organizations. The ratio of the two shares is #val("facts:owner_ratio_100_stars", ".1f") at 100 stars and #val("facts:owner_ratio_1000_stars", ".1f") at 1,000 stars. It does not rise at every step, and for very high numbers it rests on few repositories.

#stored-table(
  "owner_test",
  (2.2fr, 1.1fr, 1.1fr, 1.1fr),
  (left,) + (right,) * 3,
  ("", "All 60 days", "Without empty-like", "48 training days"),
  [Comparison of organizations and users. The test, the correlation, the difference and both intervals were planned. The sign tests are post hoc: every day has one vote, and there was no tie.],
  size: 8.5pt,
) <tab-owner>

#picture("push_scatter", [Left: days since the last push against age. Every vertical line is one sampled day. The marked points have a push timestamp before their creation. Right: stars against days since the last push. #num("facts:days_train") training days.]) <fig-scatter>

#picture("stars_by_owner", [Share of repositories with at least a given number of stars, by type of owner. All 60 days.], width: 70%) <fig-owner>

*Categories.* In @fig-levels, repositories with a homepage or a license, and those of organizations, are in the medium or high band more often. Among the languages, Go, Rust and Swift have the largest combined shares of the medium and the high band. @tab-frequencies gives the frequencies.

#picture("band_shares", [Share of medium and high repositories in the levels of the categorical predictors, training days. The number of training rows is in brackets.]) <fig-levels>

#{
  let rows = stored-rows("frequencies")
  let language = rows.filter(row => row.at(0) == "language").map(row => row.slice(1))
  let license = rows.filter(row => row.at(0) == "license").map(row => row.slice(1))
  [#figure(
    grid(
      columns: (1fr, 1fr),
      gutter: 1.5em,
      grid-table((1fr, auto, auto), (left, right, right), ("Language", "Rows", "%"), language, size: 8.5pt),
      grid-table((1fr, auto, auto), (left, right, right), ("License", "Rows", "%"), license, size: 8.5pt),
    ),
    caption: [Frequencies of language and license, all 60 days. Levels with less than 1% of the rows are shown together, because they are too small to describe one by one.],
  ) <tab-frequencies>]
}

= Additional clustering results

@tab-k gives the numbers behind @fig-k. Agreement does not fall steadily with k, and a single random start can go wrong for every k. @tab-sensitivity shows that leaving out one feature at a time changes the clusters, most of all without topics. In @fig-silhouettes many repositories of every cluster have a small silhouette, so they lie near a border. @fig-centres shows what separates the clusters: topics for cluster 1, age and last push for cluster 3, and the missing description for cluster 4.

#stored-table(
  "cluster_scores",
  (0.4fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1.1fr, 1.1fr, 1fr),
  (right,) * 9,
  ("k", "Inertia", "Silhouette", "Silhouette, Ward", "Seeds, median", "Seeds, worst", "Days, median", "Days, 5% quantile", "K-means and Ward"),
  [All numbers of clusters that were tried, #num("facts:days_train") training days. The silhouettes have three decimals, because the rule for k has a tolerance of 0.01. The last five columns are adjusted Rand indices: 20 other random starts, 100 resamples of whole days, and K-means against Ward on 5,000 rows.],
  size: 8.5pt,
) <tab-k>

#grid(
  columns: (1fr, 1.15fr),
  gutter: 1.6em,
  [#stored-table(
    "cluster_sensitivity",
    (1fr, auto),
    (left, right),
    ("Change", "ARI"),
    [Agreement with the main clusters (adjusted Rand index) after one change at a time.],
    size: 8.5pt,
  ) <tab-sensitivity>],
  [#picture("cluster_silhouettes", [Silhouettes of 5,000 random training rows. The dashed line is their mean.]) <fig-silhouettes>],
)

#picture("cluster_centres", [Cluster means of the transformed features on the training days, in standard deviations from the overall mean.]) <fig-centres>

= Additional classification results

@tab-grids lists every setting that was tried. The best value lies at the edge of the grid for `max_features` of the forest and for all three numeric settings of the gradient boosting. @tab-variants compares ways to validate: the order of the models by macro F1 is always the same. @tab-bands shows that every model handles the low band much better than the other two. By year (@tab-years) no macro F1 stands far apart, but the average precision of the high band varies more, from #val("cv_by_year:2025:ap_high", ".2f") to #val("cv_by_year:2019:ap_high", ".2f"). The two weighted means in Section 6.4 use the macro F1 column of this table, once with the repositories per year on the training days and once with those on the test days, where 2019 has none. If the stored predictions are weighted in the same way and macro F1 is computed once from all of them, the values are #val("facts:year_mix_pooled_macro_f1_train", ".3f") and #val("facts:year_mix_pooled_macro_f1_test", ".3f"), so the direction is the same. @tab-errors compares found, missed and wrongly flagged repositories: the pattern on the test days is the same as in the cross-validation. @fig-intervals shows how much wider the intervals of the high band are than those of the overall scores.

#stored-table(
  "grids",
  (1fr, 2fr, 1.7fr, 0.9fr),
  (left, left, left, right),
  ("Model", "Grid", "Best setting", "Macro F1"),
  [Parameter grids and best settings: mean ± standard deviation over five folds that keep days together. `alpha` is the inverse of `C`. The forest has 300 trees, and early stopping of the gradient boosting is switched off.],
  size: 8.5pt,
) <tab-grids>

#stored-table(
  "variants",
  (2fr, 0.5fr) + (0.85fr,) * 6,
  (left,) + (right,) * 7,
  ("Validation", "Folds", "Logistic, F1", "Logistic, AP", "Forest, F1", "Forest, AP", "Boosting, F1", "Boosting, AP"),
  [Mean macro F1 and average precision of the high band (AP) under other ways to validate. In the main comparison, the AP of the logistic regression and of the random forest is nearly the same. In the single division with balanced bands, the random forest has the higher AP.],
  size: 8.5pt,
) <tab-variants>

#stored-table(
  "band_scores",
  (1.5fr, 0.8fr, 1fr, 1fr, 1fr),
  (left, left, right, right, right),
  ("Model", "Band", "Precision", "Recall", "F1"),
  [Scores of each band in the main cross-validation: mean ± standard deviation over #num("facts:folds") folds.],
  size: 8.5pt,
) <tab-bands>

#stored-table(
  "years",
  (0.8fr, 0.6fr, 1.1fr, 0.7fr, 0.9fr, 0.9fr, 1fr, 0.9fr, 1.1fr),
  (left,) + (right,) * 8,
  ("Year", "Days", "Repositories", "High", "Macro F1", "Accuracy", "Prec. high", "Rec. high", "Avg. prec. high"),
  [Random forest by creation year, from predictions for held-out folds on the training days. Few high repositories per year make the last three columns uncertain.],
  size: 8.5pt,
) <tab-years>

#stored-table(
  "high_errors",
  (1.2fr, 1.2fr, 0.9fr, 0.8fr, 0.9fr, 0.8fr, 0.7fr, 1.1fr),
  (left, left) + (right,) * 6,
  ("Rows", "Group", "Count", "Stars", "Last push (days)", "Size (MB)", "Topics", "Organization (%)"),
  [Repositories that are high or were called high: medians and share of organizations. Counts of the cross-validation are means per repetition.],
  size: 8.5pt,
) <tab-errors>

#picture("test_scores", [Test scores with 95% intervals over days, and the cross-validation means.], width: 78%) <fig-intervals>

= Additional anomaly results

In @fig-scores few repositories are high in both scores, so the methods complement each other. @tab-agreement shows that this holds at all three thresholds. @tab-check adds the area under the ROC curve to @fig-check: if the stars grow by more than a factor of 10, Isolation Forest ranks the rows high, but seldom in its top 1%. If they fall by more than a factor of 10, it flags #val("facts:large_decrease_before_isolation_forest", ".1f")% of the rows before the change and #val("facts:large_decrease_found_isolation_forest", ".1f")% after it. This bar in @fig-check is therefore no successful detection. The last four lines of the table show every group of rows: the changed ones, the ones that received an identical number of stars, both together as in the planned version, and the rest. @tab-examples shows single cases. The highest LOF scores belong to repositories with about #num("facts:lof_examples_min_stars") to #num("facts:lof_examples_max_stars") stars and almost no forks. I do not know the reason.

#picture("anomaly_scores", [Scores of both methods for all #num("facts:rows") repositories. The dashed lines are the limits of the top 1%.], width: 70%) <fig-scores>

#stored-table(
  "anomaly_agreement",
  (2fr, 0.8fr, 1.1fr, 1fr),
  (left, right, right, right),
  ("Comparison", "Top (%)", "Jaccard index", "By chance"),
  [Agreement between the methods, and between the main result and results with other settings, at three thresholds.],
  size: 8.5pt,
) <tab-agreement>

#stored-table(
  "anomaly_check",
  (1.15fr, 1.05fr, 0.85fr, 0.8fr, 0.95fr, 0.9fr, 0.8fr, 0.95fr, 0.9fr),
  (left, left) + (right,) * 7,
  ("Factor", "Direction", "Rows", "Forest, before (%)", "Forest, flagged (%)", "Forest, ROC AUC", "LOF, before (%)", "LOF, flagged (%)", "LOF, ROC AUC"),
  [Check with exchanged stars, 20 repetitions together. "Before" is the share of the same rows that was flagged before the change. The area under the ROC curve (AUC) compares changed rows with all rows that kept their stars. In the line "selected", it compares selected rows with the others, as first planned. 0.5 is chance, and a dash means that there is no such value.],
  size: 8.5pt,
) <tab-check>

#stored-table(
  "anomaly_examples",
  (1.35fr, 1.05fr, 0.7fr, 0.7fr, 0.7fr, 0.75fr, 0.9fr, 1.15fr, 1.2fr),
  (left, left) + (right,) * 5 + (left, left),
  ("Method", "Chosen as", "Stars", "Forks", "Issues", "Age (years)", "Last push (days)", "Owner", "Language"),
  [Examples chosen by rule: the three highest scores of each method, and the three highest among repositories without any extreme value. For LOF both rules select the same three. Values are rounded to two digits. Such combinations of values may still identify a repository, so they are not anonymous. I did not look up any repository.],
  size: 8.5pt,
) <tab-examples>
