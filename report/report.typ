// Source of report.pdf. Build it with: python -m src.build_report
// Results are never typed here. val, num and pct look up a cell of a stored table.

// Course, instructor, author, section and due date come from report/cover.json, see src/cover.py.
#let cover = json(bytes(sys.inputs.at("cover", default: "[]")))
#let generated = json("generated.json")
#let typed-only = "typed-only" in sys.inputs // used by src/check_report.py: hides all results
#let val(ref, spec) = if typed-only { "" } else { generated.values.at(ref + "|" + spec) }
#let num(ref) = val(ref, ",.0f")
#let pct(ref) = val(ref, ".1f") + "%"

#let accent = rgb("#0f4a96")
#let quiet = rgb("#555555")

#set document(
  title: "Predicting the Popularity Band of GitHub Repositories",
  date: datetime(year: 2026, month: 12, day: 25), // fixed, so that two builds do not differ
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
  #text(20pt, weight: "bold", fill: accent)[Predicting the Popularity Band \ of GitHub Repositories]
  #v(0.2em)
  #text(12pt)[Data mining course project]
  #if cover.len() > 0 {
    set text(10.5pt)
    grid(
      columns: 2,
      align: (right, left),
      column-gutter: 0.8em,
      row-gutter: 0.55em,
      ..cover.map(((label, value)) => (text(fill: quiet, label), value)).flatten()
    )
  }
  #v(0.1em)
  #text(10pt, fill: quiet)[
    Data accessed on 24 December 2026 \
    Code, data and notebooks: #link("https://github.com/beratkrmn7/github-popularity-mining")[github.com/beratkrmn7/github-popularity-mining]
  ]
]
#v(0.6em)

#block(fill: rgb("#f1f5fb"), inset: 11pt, radius: 3pt, width: 100%)[
  #text(12pt, weight: "bold", fill: accent)[Abstract]

  *Question.* Can the characteristics of a GitHub repository predict its popularity band (low: 10 to 99 stars, medium: 100 to 999, high: 1,000 or more)?
  *Data.* We collected #num("facts:rows") public repositories through the official GitHub API: all repositories with at least 10 stars that were created on #num("facts:days") random days from 2019 to 2025.
  *Methods.* Exploratory analysis, a Mann-Whitney test, K-means and Ward clustering, three classifiers against two baselines, and anomaly detection with two methods. The rules were written down in advance, with one later correction (Section 2.5), and the test days were used once to evaluate a model.

  *Findings.*
  (1) The characteristics carry a real but limited signal. On #num("facts:days_test") unseen days, a random forest reaches a macro F1 of #val("test_scores:macro_f1:value", ".3f") (95% interval #val("test_scores:macro_f1:low", ".3f") to #val("test_scores:macro_f1:high", ".3f")), compared with #val("facts:always_low_macro_f1", ".3f") for always answering "low". It finds only #val("test_scores:recall_high:value", ".0%") of the highly popular repositories, and #val("test_scores:precision_high:value", ".0%") of its "high" answers are correct.
  (2) The random forest is not clearly the best model. In cross-validation, a simple logistic regression ranks highly popular repositories equally well (average precision #val("cv_summary:logistic_regression:ap_high_mean", ".3f") for both), and the search for the forest's settings stopped at the edge of a small grid.
  (3) The most informative characteristic is the time since the last push, which may be a result of popularity rather than a reason for it. All results are associations and not causes.
]

= Introduction and research question

GitHub users can mark a repository with a star. Stars are a visible sign of popularity: in a survey of 791 developers, three out of four said that they consider stars before they use or contribute to a project @borges2018. A popular project is easy to recognise by its stars. This report asks whether popular projects also _look_ different: are they larger, better described or more recently updated than others?

*Research question.* Can the characteristics of a GitHub repository predict its popularity band?

*Unit of analysis.* One public repository, observed once, on 24 December 2026.

*Target.* The `popularity_band` is derived from the number of stars: *low* (10 to 99), *medium* (100 to 999) and *high* (1,000 or more). The star count arrives in the same API response as the predictors. The task is therefore to classify the present state of a repository, and it is not a forecast of future stars.

*Why these limits.* Star counts are strongly skewed, so each limit is ten times the one before. The limits are round numbers and were fixed before any data were collected, so they could not be adjusted to the results. The lower limit of 10 stars defines the population: below it, a few people can change the count, and most projects on GitHub are personal and inactive @kalliamvakou2014.

*Imbalance.* #pct("facts:low_percent") of the repositories are in the low band, #pct("facts:medium_percent") in the medium band and only #pct("facts:high_percent") (#num("facts:high")) in the high band. This decides which metrics are useful (Section 6).

*How we worked.* The question, the target and the sampling plan were committed to a public repository before the first request. Rules for each later step were added as dated amendments (Section 2.5). Every result in this report is read by a script from the stored tables.

= Data source, collection and ethics

== Source and collection

The data come from one endpoint of the GitHub REST API (version 2026-03-10), `GET https://api.github.com/search/repositories` @githubsearch. For each sampled day we sent this query:

#align(center)[`is:public stars:>=10 created:<day>T00:00:00Z..<day>T23:59:59Z`]

Forks are excluded by the search and checked again by the collector. The API returns at most 100 repositories per page and 1,000 per search. The largest day had #num("facts:largest_day") matches, so no day had to be divided. The collector needed #num("facts:requests") requests between 15:21 and 15:56 UTC on 24 December 2026, and none of them failed. For every day, the number of received repositories equals the total that the API reported. The raw table is kept unchanged, with a checksum, next to a log of all requests. More details are in Appendix A.

== Sampling

A search returns at most 1,000 results, so the population cannot be listed directly, and lists of the most starred or most recent projects would be biased. We therefore drew a *cluster sample*: #num("facts:days") random days (seed 42), balanced over the seven years, and _all_ matching repositories of each day. A day holds #num("facts:smallest_day") to #num("facts:largest_day") repositories, #num("facts:rows_per_day") on average.

The price is that repositories from the same day are not independent. They share their age and the events of that day. Intervals and validation in this report therefore work with whole days.

== Ethics note

- *Source and terms.* We used only the official API with one personal access token. The Acceptable Use Policies of GitHub allow researchers to use public, non-personal information if the resulting publications are open access @githubaup. Code, data and report are public.
- *No scraping.* No web page was scraped, and no restriction was bypassed. A robots.txt check is only required for scraping. We looked anyway: `api.github.com` publishes no such file.
- *Request pacing.* One request at a time and at most 25 searches per minute (the limit is 30 @githublimits), with timeouts and a full stop on HTTP 403 or 429. The token was never stored.
- *Personal data.* Names of owners and repositories, links, topic names and descriptions were dropped in memory and never written to disk. Only the length of a description and the number of topics were kept.
- *Remaining limits.* The numeric repository ID in the raw table could be looked up on GitHub, so that table is pseudonymous and not anonymous. We did not look up any repository. Owners were not asked for consent. We found no clause that clearly allows or forbids sharing a small derived table. If GitHub or the instructor objects, we will replace it by its schema and a small sample.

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

The plan was changed five times (@tab-changes). Each change is a dated amendment in `docs/PROPOSAL.md` with its own commit, and the original text was kept. Four of them were written before the results they affect existed. *Amendment 4 is the exception:* it corrects a mistake that we found in a first run, whose scores we had already seen.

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
    ),
  ),
  caption: [The five changes to the plan and their reasons.],
) <tab-changes>

== Limitations of the data

- *Coverage.* The sample represents public repositories that are not forks, were created from 2019 to 2025 and have at least 10 stars. It says nothing about the many repositories with fewer stars.
- *Survival.* Repositories that were deleted or made private before the collection are missing.
- *Snapshot.* All fields were observed at one moment, together with the stars.
- *Unknown owners.* One owner may appear on several days. Owners are not stored for privacy, so this dependence cannot be measured.
- *Noisy popularity.* Research has found millions of suspected fake stars on GitHub @he2026. We treat stars as a noisy signal and accuse no repository.

= Cleaning and preprocessing

*Rows.* The raw table has #num("facts:rows_raw") rows and the analysis table #num("facts:rows"). There were no duplicates. The only removed row had #num("facts:stars_of_removed_row") stars and was outside the population. No row was removed for being unusual.

*Missing values.* Only two fields have empty cells: `license` (#pct("facts:empty_license_percent")) and `language` (#pct("facts:empty_language_percent")). An empty cell means that GitHub detected nothing, which is an observation in itself. Filling it with the most frequent value would invent a license. Both became a category of their own (`No license`, `None detected`), so no imputation was needed.

*Unusual values.* #num("facts:pushed_before_created") repositories have a last push before their creation. The cause is unknown, and the rows were kept and marked. #num("facts:empty_like") user-owned repositories look empty (at most 1 KB and no language, license, topic or description). They were kept and marked too, and the main results are given with and without them. Neither mark is a predictor.

*Features.* Dates have no meaning for a model, so they became `age_days` and `days_since_push`, counted in whole calendar days. `size_kb`, `n_topics` and `description_length` are used as $log(1 + x)$, which turns differences into ratios and reduces the weight of extreme values.

*Encoding and scaling.* Numeric fields are standardised. Categories have no order, so they are one-hot encoded. Two-level fields use one column with a reference level. Levels of `language` and `license` with less than 1% of the training rows are merged, and unknown levels join them. All of this is part of a scikit-learn pipeline @pedregosa2011 and is *fitted inside each training fold*.

*Split.* #num("facts:days_train") days (#num("facts:rows_train") repositories) are for training and #num("facts:days_test") days (#num("facts:rows_test")) for testing, with similar shares of the bands. Whole days stay together. The split was made before the exploratory analysis. Its weakness is that the test set has no day from 2019 and #num("facts:days_2025_test") of the #num("facts:days_2025") days from 2025.

*Leakage.* Stars define the target. Forks and open issues grow with the same attention, so they were excluded from the start. `days_since_push` stays in but may be a _consequence_ of popularity. The cross-validation is therefore repeated without it.

= Exploratory analysis and statistical inference

== Descriptive statistics

#stored-table(
  "descriptives",
  (1.5fr, 1fr, 1fr, 1.25fr, 0.9fr, 1.25fr, 1.1fr, 0.9fr, 0.9fr),
  (left,) + (right,) * 8,
  ("", "age (days)", "last push (days)", "size (KB)", "topics", "descr. length", "stars", "forks", "open issues"),
  [Descriptive statistics of all #num("facts:rows") repositories. Variance and standard deviation use the sample formula ($n - 1$). Kurtosis is excess kurtosis (0 for a normal distribution). CV is the coefficient of variation.],
  size: 8.5pt,
) <tab-descriptives>

@tab-descriptives shows two kinds of variables:

- *Counts and sizes are extremely skewed.* The mean number of stars (#num("descriptives_all:stars:mean")) is almost six times the median (#num("descriptives_all:stars:median")), because a few very popular projects pull it up. The same holds for size, forks and issues. For these variables the median and the IQR describe a typical repository, and the mean and the CV mostly reflect a few extreme values.
- *Ages are spread evenly.* Mean and median of `age_days` are close, and the skewness is near 0. This comes from the sampling design: there are only #num("facts:days") different ages, one per sampled day.

All variables are counts, sizes or durations with a true zero, so the CV is defined. The zeros in the row "Mode" are informative: the most frequent repository has no topics, no forks and no open issues. Python is the most frequent language (#pct("facts:python_percent")), #pct("facts:organization_percent") of the repositories belong to organizations, and more than four in ten have no license that GitHub recognises (Appendix C).

== Distributions, normality and outliers

#picture("histograms", [Stars, size and time since the last push on the original scale (top) and after $log(1 + x)$ (bottom). #num("facts:days_train") training days.]) <fig-hist>

@fig-hist shows why some variables are transformed. On the original scale, a single bar holds nearly all sizes. After the transformation the distribution of `size_kb` is almost symmetric (skewness #val("skewness:size_kb:after log1p", ".2f")). For `days_since_push` the transformation would make the skewness worse, so this field stays in days.

*Normality.* The D'Agostino-Pearson test rejects normality for all five numeric predictors ($p < 0.001$). With about 30,000 rows even tiny deviations are significant, so we also looked at Q-Q plots and at Shapiro-Wilk tests on small subsamples (Appendix C). Only the transformed size comes near a normal distribution, and it is still rejected in most subsamples. We therefore use methods that do not need normality.

*Outliers.* The 1.5 × IQR rule flags #num("outliers:stars:n_high") star counts (#val("outliers:stars:flagged_percent", ".0f")%), among them every highly popular repository, and #num("outliers:size_kb:n_high") sizes, of which only #num("outliers:log1p(size_kb):n_high") remain after the transformation. The flags describe skewed distributions and not errors. *All values were retained:* removing the flagged star counts would remove the whole high band.

== Relationships

#picture("correlations", [Spearman correlations on the training days. Stars, forks and open issues are shown for understanding and are not predictors.], width: 70%) <fig-corr>

@fig-corr uses rank correlations, because the variables are skewed and have extreme values. No predictor is strongly related to stars. The strongest is `days_since_push` (#val("spearman_training_days:days_since_push:stars", ".2f")). Forks (#val("spearman_training_days:forks:stars", ".2f")) and open issues (#val("spearman_training_days:open_issues:stars", ".2f")) are much closer to stars than any predictor, which supports the decision to exclude them.

#picture("box_plots", [Numeric predictors by popularity band on the training days. Whiskers reach 1.5 IQR.]) <fig-box>

A weak correlation over all repositories can hide a large difference at the top. In @fig-box the median time since the last push falls from #num("medians_by_band_training_days:low:days_since_push") days in the low band to #num("medians_by_band_training_days:high:days_since_push") days in the high band. Popular repositories are also larger and have more topics. Age and description length hardly differ. All boxes overlap strongly, so no single predictor separates the bands. A scatter plot of age, last push and stars is in Appendix C. It also shows that many last pushes fall into December 2022 and January 2023. One possible reason for the January part are automated security updates after the advisory for the package json5 @json5. We did not verify this, and it cannot explain the peak on 8 December.

== Hypothesis test and confidence interval

*Question.* Do repositories of organizations and of users differ in popularity?

*Hypotheses.* H#sub[0]: both groups have the same distribution of stars. H#sub[1]: the distributions differ. Two-sided, $alpha = 0.05$.

*Test.* Mann-Whitney U compares ranks, so the skewness of stars is no problem. It assumes independent observations, and this is *not met* here, because repositories from the same day are related. The p-value is therefore not exact. The comparison was planned for all #num("facts:days") days. The relation between owner type and stars was therefore already seen on the test days, but the model was chosen on the training days only. We rely on the effect size, with a 95% interval from a bootstrap that resamples whole days (10,000 resamples, seed 42, percentile method) @cameron2008.

*Result.* $U$ = #num("owner_type_comparison:u_statistic:all repositories"), $p < 0.001$, so H#sub[0] is rejected. The effect is small: the rank-biserial correlation is #val("owner_type_comparison:rank_biserial:all repositories", ".3f") (95% interval #val("owner_type_comparison:rank_biserial_low:all repositories", ".3f") to #val("owner_type_comparison:rank_biserial_high:all repositories", ".3f")), and the medians are #num("owner_type_comparison:median_organization:all repositories") and #num("owner_type_comparison:median_user:all repositories") stars.

*Confidence interval.* The estimated quantity is the difference between the shares of highly popular repositories. It is #val("owner_type_comparison:high_share_organization:all repositories", ".1%") for organizations and #val("owner_type_comparison:high_share_user:all repositories", ".1%") for users. The difference is #val("owner_type_comparison:difference:all repositories", ".1%").trim("%") percentage points (95% interval #val("owner_type_comparison:difference_low:all repositories", ".1%").trim("%") to #val("owner_type_comparison:difference_high:all repositories", ".1%").trim("%")). If we repeated the sampling many times, about 95% of such intervals would contain the true difference. Without the empty-like repositories the results are practically the same.

*Meaning.* Organizations are somewhat more popular, and the ratio grows with the number of stars. This does not show that ownership causes stars: successful personal projects may move to an organization.

= Clustering

== Method

*Question.* Do repositories form groups with similar characteristics?

We used the five numeric predictors, transformed and standardised, with Euclidean distances. They describe the age, activity, size and documentation of a project. Categories were only used to describe the finished clusters, because K-means needs means, and a mean language has no meaning. Clusters were built on the #num("facts:days_train") training days. We *did not compare them with popularity*, because the course handout requires the approval of the instructor for this.

== Number of clusters

#picture("cluster_k_curves", [K-means for k = 2 to 10. Left: elbow curve. Centre: mean silhouette. Right: agreement with the main result (adjusted Rand index @hubert1985, 1 = identical) when days are resampled or other random starts are used. Dots are medians, and light lines reach down to the 5% quantile.]) <fig-k>

Our rule was the highest mean silhouette, or the smallest k within 0.01 of it. It selects *k = #num("clustering_summary.json:k")* with a value of #val("clustering_k:4:silhouette", ".3f") (@fig-k). This was close: k = 3 has #val("clustering_k:3:silhouette", ".3f"), just outside the tolerance. The elbow curve bends at about the same place but not sharply, so it would not settle the question alone. The choice is also the most stable one: when whole days are resampled 100 times, the median agreement is #val("clustering_k:4:bootstrap_ari_median", ".2f"). Single random starts can fail, however (worst case #val("clustering_k:4:seed_ari_min", ".2f")), so the main result keeps the best of ten starts.

*The structure is weak.* By a common rule of thumb, a mean silhouette of 0.25 or less means no substantial structure, and values up to 0.50 a weak one that could be artificial @kaufman1990. Our value is at the lower end.

== Second method and projection

#picture("cluster_dendrogram", [Ward clustering of a random subsample of 5,000 training rows, last 30 branches. Ward always joins the two clusters whose union increases the variance within clusters the least.]) <fig-tree>

Ward clustering (@fig-tree) needs the distances between all pairs of rows, so it runs on 5,000 random rows. Cut into #num("clustering_summary.json:k") clusters, it agrees only partly with K-means (adjusted Rand index #val("clustering_k:4:ward_ari", ".2f")), and its own silhouette is highest for k = #num("facts:ward_best_k"). It does not confirm our choice of k independently.

#picture("cluster_pca", [Training rows on the first two principal components of the standardised features. Each panel highlights one cluster.]) <fig-pca>

In the projection of @fig-pca there are *no gaps* between clusters 1, 2 and 3. K-means cuts one continuous cloud into pieces. The two components show #val("facts:pca_both_percent", ".0f")% of the variance, so some structure may be hidden.

== Profiles

#stored-table(
  "clusters",
  (auto, 1.6fr, 1.35fr, 0.8fr, 0.9fr, 0.8fr, 0.8fr, 0.9fr, 1fr, 1.1fr),
  (left, left) + (right,) * 8,
  ("", "Description", "Repositories", "Age (days)", "Last push (days)", "Size (MB)", "Topics", "Descr. length", "No license (%)", "Homepage (%)"),
  [Cluster profiles on the original scale: medians of the features and shares of two categories.],
  size: 8.5pt,
) <tab-clusters>

@tab-clusters gives each cluster a plain description. Clusters 1 and 4 differ in documentation, and clusters 2 and 3 in age and activity. Licenses and homepages were not used for clustering but fit the picture: they are most common where topics and descriptions are filled in.

*Are the clusters only "zero or not zero"?* #val("facts:no_topics_train_percent", ".0f")% of the training rows have no topics and #val("facts:no_description_train_percent", ".0f")% have no description. A rule that knows only these two facts places #val("clustering_summary.json:share_placed_by_zero_rule", ".0%") of the repositories in their cluster, below the limit of 90% that we had fixed in advance. So the clusters are more than this division, but *cluster 4 is essentially just that*: it holds #val("facts:no_description_in_cluster_4_percent", ".0f")% of the repositories without a description. Cluster 1 holds #val("facts:topics_in_cluster_1_percent", ".0f")% of those with topics.

*Sensitivity.* The result depends on the choice of features. Adding the three two-level fields changes it clearly (agreement #val("clustering_sensitivity:two-level columns added:ari_with_main_result", ".2f")), and so does leaving out topics (#val("clustering_sensitivity:without n_topics:ari_with_main_result", ".2f")). Another scaling (#val("clustering_sensitivity:scaled by median and IQR:ari_with_main_result", ".2f")) and leaving out the empty-like rows (#val("clustering_sensitivity:without empty-like rows:ari_with_main_result", ".2f")) hardly matter. The four clusters are a useful summary of the sample and no proof of natural types of repositories.

= Classification

== Setup

*Metrics.* Always answering "low" is right in #pct("facts:low_percent") of the cases and useless, so accuracy cannot be the main metric. Models were chosen by *macro F1*, the plain mean of the F1 scores of the three bands. For the high band we add the precision-recall curve and the average precision, which are more informative than ROC curves when one class is rare @saito2015.

*Models.* Two baselines (always "low", and random guesses with the class shares), logistic regression, random forest @breiman2001 and histogram gradient boosting. For each model we searched a grid of settings, #num("facts:settings_tried") combinations in total (Appendix E). Class weights were part of the search. For all three models, balanced weights won.

*Validation.* Five folds that keep whole days together. The search used folds that also balance the bands. The final comparison is repeated three times with random folds, which gives #num("facts:folds") held-out folds per model. These folds are *not balanced*: the share of high repositories lies between #pct("facts:fold_high_percent_min") and #pct("facts:fold_high_percent_max"). A single division with balanced bands gives nearly the same scores (Appendix E).

*Limits of the search.* The grids were small and were not extended afterwards. The best gradient boosting lies at the edge of its grid in all three settings. For the *random forest*, the best `max_features` (0.3) is also at the edge, because only two values were tried. Both models might improve with a wider search.

== Results of the cross-validation

#stored-table(
  "comparison",
  (1.8fr, 1.3fr, 1.3fr, 1.3fr, 0.7fr, 0.65fr, 1.35fr, 0.6fr),
  (left,) + (right,) * 7,
  ("Model", "Macro F1", "Accuracy", "Weighted F1", "Prec. high", "Rec. high", "Avg. prec. high", "Fit (s)"),
  [Cross-validation on #num("facts:days_train") days: mean ± standard deviation over #num("facts:folds") folds. The folds overlap between repetitions, so the standard deviation shows the spread and is no standard error. "Fit" is the median training time for one fold.],
  size: 8.5pt,
) <tab-cv>

@tab-cv leads to four observations:

- *All models beat both baselines in macro F1,* but the level is modest.
- *The random forest and the gradient boosting are practically equal.* The forest is ahead by #val("facts:forest_ahead_mean", ".3f") on average and in #num("facts:forest_ahead_folds") of #num("facts:folds") folds, but this difference is smaller than its own spread (#val("facts:forest_ahead_sd", ".3f")). It was chosen because our rule was the highest mean.
- *The logistic regression is weaker in macro F1 but equal in average precision* (#val("cv_summary:logistic_regression:ap_high_mean", ".3f") for both). It ranks highly popular repositories as well as the forest and only uses a more generous cut-off: it finds #val("cv_summary:logistic_regression:recall_high_mean", ".0%") of them, with about #num("facts:linear_wrong_per_correct") wrong suggestions for every correct one. It is also the fastest model and the easiest to read.
- *Better macro F1 costs accuracy.* Balanced weights give up correct "low" answers to find medium and high repositories.

#picture("cv_macro_f1", [Macro F1 of every held-out fold (dots) and means (lines). Left: whole days kept together, or single repositories assigned at random. Right: with and without `days_since_push`.]) <fig-cv>

@fig-cv answers two questions. *Does the validation scheme matter?* Hardly. Plain stratified folds give the same mean for the random forest (#val("cv_summary:random_forest/plain:macro_f1_mean", ".3f")). We expected them to look better, because they mix repositories of the same day. *Does the last push matter?* Yes. Without it, the random forest falls to #val("cv_summary:random_forest/without_push:macro_f1_mean", ".3f") in macro F1 and to #val("cv_summary:random_forest/without_push:ap_high_mean", ".3f") in average precision. It stays above the baselines, but part of the result rests on a field that may be a consequence of popularity.

By creation year, the macro F1 lies between #val("cv_by_year:2025:macro_f1", ".2f") (2025) and #val("cv_by_year:2019:macro_f1", ".2f") (2019). Without the empty-like rows it is unchanged (#val("cv_without_empty_like:without empty-like:macro_f1", ".2f"), Appendix E).

== Feature interpretation

#picture("permutation_importance", [Permutation importance of the random forest: drop in macro F1 when one raw column of a held-out fold is shuffled.], width: 72%) <fig-importance>

`days_since_push` matters most (@fig-importance). Its importance (#val("permutation_importance_summary:days_since_push:mean", ".3f")) is more than twice that of `size_kb` (#val("permutation_importance_summary:size_kb:mean", ".3f")), followed by age and topics. License, homepage and owner type add almost nothing once the other fields are known, although the bands differ in them. This describes the model and *shows no causes:* pushing more often need not bring stars. Related fields, such as age and last push, share their importance.

== Final test

The model and its settings were committed first. Then the random forest was fitted on all training days and applied *once* to the #num("facts:days_test") test days. Nothing was changed afterwards.

#stored-table(
  "test_result",
  (1.6fr, 0.8fr, 1.3fr, 1.1fr, 1fr),
  (left,) + (right,) * 4,
  ("Score", "Test", "95% interval", "Cross-validation", "Always “low”"),
  [Final test on #num("facts:rows_test") repositories from #num("facts:days_test") unseen days. The intervals come from a bootstrap over the test days (10,000 resamples, seed 42).],
) <tab-test>

*The test agrees with the cross-validation* (@tab-test). The macro F1 is #val("test_scores:macro_f1:value", ".3f"), close to the #val("cv_summary:random_forest:macro_f1_mean", ".3f") from before. The scores of the high band are a little lower, as we had expected in writing before the test: #num("facts:days_2025_test") of the #num("facts:days_test") test days are from 2025, the weakest year in cross-validation, and none is from 2019, the strongest. If we average the results by year (Appendix E) with the years of the test days, macro F1 falls from #val("facts:year_mix_macro_f1_train", ".3f") to #val("facts:year_mix_macro_f1_test", ".3f"). The mix of years alone could therefore explain the difference. The average precision of #val("test_scores:ap_high:value", ".3f") is about #val("facts:test_ap_over_share", ".1f") times the share of high repositories (#pct("facts:high_test_percent")). This is clearly better than guessing, but far from reliable. *Accuracy and weighted F1 are lower than for always "low"*, because the model gives up correct "low" answers to find medium and high repositories. The intervals are *rough* and may be too narrow, because they rest on only #num("facts:days_test") days @cameron2008.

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

*A well-maintained project is not always a known one.* Information about attention, for example who recommends a project, is not in our data and could be what the model lacks.

= Extension: anomaly detection

== Question and definition

*Question.* Which repositories have a combination of stars, forks and open issues that is unusual for their age?

*What "unusual" means.* Each repository is a point with four standardised coordinates: stars, forks and open issues (each as $log(1 + x)$) and age. It is unusual if few other repositories lie near this point. This is a statement about position. It does not mean wrong or manipulated, and *we do not claim that any repository has fake stars*.

== Methods and parameters

- *Isolation Forest* @liu2008 separates points by random cuts. Points that are isolated after few cuts get a high score. We used 500 trees with 256 rows each.
- *Local Outlier Factor (LOF)* @breunig2000 compares the density around a point with the density around its nearest neighbours. We used 100 neighbours. Up to #num("anomaly_summary.json:largest_group_of_identical_rows") repositories have identical values, so the number should be clearly larger than that.

Each method flags the 1% with the highest scores (#num("anomaly_summary.json:flagged.lof") repositories). The 1% is a convention and no estimate of how many anomalies exist. All #num("facts:days") days are used, because nothing is predicted.

== Results

#picture("anomaly_flagged", [Flagged repositories (coloured) among all repositories (grey). Top: forks against stars. Bottom: open issues against stars.]) <fig-flagged>

#stored-table(
  "anomaly_methods",
  (1.8fr, 1fr, 1fr, 1fr),
  (left,) + (right,) * 3,
  ("", "All repositories", "Isolation Forest", "LOF"),
  [What the two methods flag. "Extreme in a single value" means that stars, forks or open issues lie in the top 1% of their column. The last three patterns were chosen after looking at the flagged repositories.],
) <tab-anomaly>

*The two methods answer different questions* (@fig-flagged, @tab-anomaly). They share only #num("anomaly_summary.json:flagged_by_both") of their #num("anomaly_summary.json:flagged.lof") flags. The Jaccard index is #val("anomaly_agreement:1.0:jaccard", ".2f"). This is far above the value expected by chance (#val("anomaly_agreement:1.0:jaccard_by_chance", ".3f")) and still low.

- *Isolation Forest finds the largest projects.* #val("anomaly_groups:extreme_in_one_value_percent:all isolation_forest", ".0f")% of its flags are extreme in a single value, and #val("facts:forest_flags_among_most_starred_percent", ".0f")% are among the 1% with the most stars.
- *LOF finds unusual combinations.* #val("anomaly_patterns:more forks than stars:lof", ".0f")% of its flags have more forks than stars, compared with #val("anomaly_patterns:more forks than stars:all_repositories", ".0f")% of all repositories. Others have no forks, or more open issues than stars. Still, #val("anomaly_groups:extreme_in_one_value_percent:all lof", ".0f")% are extreme in a single value.

The reasons are unknown. People may fork a project without starring it, for example when a course asks them to, but we could not verify this. Appendix F shows examples. Of the #num("facts:empty_like") empty-like repositories, Isolation Forest flags #num("anomaly_summary.json:empty_like_flagged.isolation_forest") and LOF #num("anomaly_summary.json:empty_like_flagged.lof"), so they are not unusual in these four fields.

== Evaluation and sensitivity

There are no labels, so precision and recall cannot be computed. Instead we broke the relationship on purpose: 1% of the rows received the stars of another random repository, both methods were fitted again, and we counted how many of the changed rows were flagged (20 repetitions).

#picture("anomaly_check", [Share of rows with exchanged stars that is flagged, by size and direction of the change. The dashed line is chance.]) <fig-check>

LOF finds #pct("anomaly_check:lof:flagged_percent") of the changed rows and Isolation Forest #pct("anomaly_check:isolation_forest:flagged_percent"), which is *less than chance* (1%). Before the change, #pct("anomaly_check:lof:flagged_before_percent") and #pct("anomaly_check:isolation_forest:flagged_before_percent") of the same rows were flagged. The areas under the ROC curve are #val("anomaly_check:lof:roc_auc", ".2f") and #val("anomaly_check:isolation_forest:roc_auc", ".2f") (0.5 is chance). *So both methods miss most of these anomalies.* One reason is that #val("facts:small_exchanges_percent", ".0f")% of the exchanges change the stars by less than a factor of 3. Isolation Forest also loses flags, because very popular repositories receive fewer stars. For large changes the methods differ clearly (@fig-check): if the stars grow by more than a factor of 10, LOF flags #val("facts:large_increase_found_lof", ".0f")% of the rows and Isolation Forest #pct("facts:large_increase_found_isolation_forest"), probably because its top 1% is already filled by the largest projects.

*Sensitivity.* Other seeds hardly change Isolation Forest (Jaccard index #val("facts:forest_seed_jaccard_min", ".2f") to #val("facts:forest_seed_jaccard_max", ".2f")). LOF depends more on its setting: with 50 or 200 neighbours, the index is #val("facts:lof_jaccard_50_neighbours", ".2f") and #val("facts:lof_jaccard_200_neighbours", ".2f"). The thresholds 0.5% and 2% lead to the same conclusion (Appendix F).

*Limits.* The check covers one kind of anomaly that we made ourselves and does not prove that the real flags are correct. The oldest and youngest repositories are flagged more often, which may partly be an effect of the methods: these points have neighbours on one side only. Many small repositories have identical values, and LOF easily gives high scores to points next to such a crowd. Some of its flags without forks, with a median of only #num("anomaly_summary.json:without_forks.median_stars_of_lof_flags") stars, may come from this.

= Discussion and conclusion

== Answer to the research question

*Only to a limited degree.* The characteristics of a repository contain a signal about its popularity that holds on unseen days. A macro F1 of #val("test_scores:macro_f1:value", ".2f") is clearly above the #val("facts:always_low_macro_f1", ".2f") of a trivial rule, but most highly popular repositories are missed and most "high" answers are wrong. Popular projects tend to be active, large and tagged with topics. Many unknown projects are too.

The parts of the study fit together. The exploratory analysis found weak relationships and overlapping bands, and none of three quite different classifiers could separate the bands well. The clustering found no clearly separated types of repositories either. The anomaly detection shows that unusual combinations exist, but not why.

== Limitations

- *Associations, not causes.* Popularity may bring pushes, topics, a homepage or a license, and not the other way round. Without `days_since_push` the results are weaker.
- *Few days.* The sample has #num("facts:days") days and therefore #num("facts:days") different ages. The test has #num("facts:days_test") days, none of them from 2019.
- *The model choice is not settled.* The random forest and the gradient boosting are practically equal, both stopped at the edge of small grids, and the logistic regression is as good in average precision. Another reasonable rule could have chosen another model.
- *Slightly optimistic cross-validation.* Settings were searched and compared on the same training days. The test result is a little lower, but the mix of years could also explain this, and we cannot separate the two.
- *Seeds without effect.* The method for the train/test split ignores its seed for these data. The split follows a rule that was fixed in advance, but it was not a random draw.
- *Noisy target.* Stars measure attention and not quality or use.

== Conclusion and future work

What a repository looks like today says something, but not much, about how popular it is. A useful tool would need information about attention, such as links from other sites or the number of people who depend on a project.

Next steps could be: (1) collect the same repositories again after some months, so that characteristics come _before_ the change in stars; (2) search wider grids and tune the cut-off for the high band inside the cross-validation; (3) add more days, especially for the test; (4) compare the clusters with popularity, if the instructor approves.

#bibliography("references.bib", title: "References", style: "ieee")

// ---------------------------------------------------------------------------------------------
#pagebreak()
#counter(heading).update(0)
#set heading(numbering: "A.1")
#show heading.where(level: 1): it => block(above: 1.6em, below: 0.8em, text(14pt, fill: accent)[Appendix #counter(heading).display("A"). #it.body])
#metadata("appendix") <appendix-start>
#set figure(placement: none)

= Collection details

@tab-api gives the technical details that are needed to repeat the collection.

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
      [Pacing], [One request at a time, at least 2.4 seconds apart. Timeouts of 10 seconds (connection) and 60 seconds (answer). At most four attempts],
      [Blocking], [Full stop on HTTP 403 or 429. The earliest time to resume is stored],
      [Seed], [42 for the 60 days. The list of days is in the proposal],
      [Software], [Python 3.12. All package versions are fixed in `requirements.txt`],
    ),
  ),
  caption: [How the data were collected. The full log is in `docs/COLLECTION_LOG.md`.],
) <tab-api>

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

*Normality and outliers.* @fig-qq and @tab-normality support the text of Section 4.2: the ages end abruptly at the limits of the sample, and topics and descriptions have many zeros. @tab-outliers lists all flags of the 1.5 × IQR rule. The logarithm removes nearly all flags of size and topics. For the description length it creates new ones at the lower end, because the zeros now lie far from the other values.

#picture("qq_plots", [Normal Q-Q plots on the scale used for modelling, training days. Points on the line would mean a normal distribution. Only the transformed size follows it, except at the ends.]) <fig-qq>

#stored-table(
  "normality",
  (1.7fr, 1fr, 1fr, 1fr, 1fr, 1.5fr),
  (left,) + (right,) * 5,
  ("Variable", "Skewness", "Excess kurtosis", "K²", "p", "Shapiro-Wilk rejects (%)"),
  [D'Agostino-Pearson test (K²) on all training rows, and share of 200 random subsamples of 500 rows in which the Shapiro-Wilk test rejects normality at the 5% level.],
) <tab-normality>

#stored-table(
  "outliers",
  (1.8fr, 1fr, 1fr, 0.9fr, 0.9fr, 0.9fr),
  (left,) + (right,) * 5,
  ("Variable", "Lower limit", "Upper limit", "Below", "Above", "Flagged (%)"),
  [Values flagged by the 1.5 × IQR rule, all 60 days. All were retained. After the transformation, the low flags of the description length are almost all repositories without a description.],
) <tab-outliers>

*Relationships.* In @fig-scatter (left), no point can lie far above the diagonal, because a repository can hardly be pushed before it exists. The few exceptions are marked. On the right, repositories with very many stars are most common where the last push is recent. @fig-owner shows the comparison of Section 4.4 for every number of stars: organizations are ahead everywhere. The ratio of the two shares grows from #val("facts:owner_ratio_100_stars", ".1f") at 100 stars to #val("facts:owner_ratio_1000_stars", ".1f") at 1,000 stars.

#picture("push_scatter", [Left: days since the last push against age. Every vertical line is one sampled day. Right: stars against days since the last push. Training days.]) <fig-scatter>

#picture("stars_by_owner", [Share of repositories with at least a given number of stars, by type of owner. All 60 days.], width: 70%) <fig-owner>

*Categories.* In @fig-levels, repositories with a homepage or a license, and those of organizations, are popular more often. Go, Rust and Swift have the largest shares of popular repositories. @tab-frequencies gives the frequencies.

#picture("band_shares", [Share of medium and high repositories in the levels of the categorical predictors. The number of training rows is in brackets.]) <fig-levels>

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
  [All numbers of clusters that were tried. The last five columns are adjusted Rand indices: 20 other random starts, 100 resamples of whole days, and K-means against Ward on 5,000 rows.],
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

#picture("cluster_centres", [Cluster means of the transformed features, in standard deviations from the overall mean.]) <fig-centres>

= Additional classification results

@tab-grids lists every setting that was tried. The best value lies at the edge of the grid for `max_features` of the forest and for all three numeric settings of the gradient boosting. @tab-variants compares ways to validate: the order of the models by macro F1 is always the same. @tab-bands shows that every model handles the low band much better than the other two. By year (@tab-years) the scores differ, but no year stands far apart. @tab-errors compares found, missed and wrongly flagged repositories: the pattern on the test days is the same as in the cross-validation. @fig-intervals shows how much wider the intervals of the high band are than those of the overall scores.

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
  [Mean macro F1 and average precision of the high band (AP) under other ways to validate. In the single division with balanced bands, the random forest has a higher AP than the logistic regression. In the main comparison they are equal.],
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

In @fig-scores few repositories are high in both scores, so the methods complement each other. @tab-agreement shows that this holds at all three thresholds. @tab-check adds the area under the ROC curve to @fig-check: Isolation Forest does rank strongly changed rows high, but seldom in its top 1%. @tab-examples shows single cases. The highest LOF scores belong to repositories with about #num("facts:lof_examples_min_stars") to #num("facts:lof_examples_max_stars") stars and almost no forks. We do not know the reason.

#picture("anomaly_scores", [Scores of both methods. The dashed lines are the limits of the top 1%.], width: 70%) <fig-scores>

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
  (0.9fr, 1fr, 0.8fr, 1.1fr, 1.1fr, 0.8fr, 0.8fr),
  (left, left) + (right,) * 5,
  ("Factor", "Direction", "Rows", "Forest, flagged (%)", "Forest, ROC AUC", "LOF, flagged (%)", "LOF, ROC AUC"),
  [Check with exchanged stars, 20 repetitions together. The area under the ROC curve (AUC) compares changed with unchanged rows (0.5 is chance).],
  size: 8.5pt,
) <tab-check>

#stored-table(
  "anomaly_examples",
  (1.35fr, 1.05fr, 0.7fr, 0.7fr, 0.7fr, 0.75fr, 0.9fr, 1.15fr, 1.2fr),
  (left, left) + (right,) * 5 + (left, left),
  ("Method", "Chosen as", "Stars", "Forks", "Issues", "Age (years)", "Last push (days)", "Owner", "Language"),
  [Examples chosen by rule: the three highest scores of each method, and the three highest among repositories that are not extreme in a single value. For LOF both rules select the same three. Values are rounded to two digits. The rows could still be found in the raw table, so they are not anonymous. We did not look up any repository.],
  size: 8.5pt,
) <tab-examples>
