"""Build report/presentation.pptx from the stored tables: ten slides with speaker notes.

Numbers in ``[[...]]`` are looked up in reports/tables, see ``src.slide_kit``. Run from the root:

    python -m src.build_slides
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd
from pptx.enum.text import MSO_ANCHOR

from src import config
from src.build_report import REPORT_DIR
from src.cover import read_cover
from src.slide_kit import (
    BLUE,
    CLOSING,
    CONTENT,
    DARK_BLUE,
    GRAY,
    LIGHT_BLUE,
    LIGHT_GRAY,
    NAVY,
    OPENING,
    ORANGE,
    PALE,
    WHITE,
    Deck,
)

BUILT = datetime(2026, 12, 25)  # fixed, so that two builds do not differ
SLIDES = REPORT_DIR / "presentation.pptx"
SPLIT_DAYS = config.PROCESSED_DIR / "split_days.csv"
FOUND = "test_high_band_errors:true positive (high, found)"
MISSED = "test_high_band_errors:false negative (high, missed)"
WRONG = "test_high_band_errors:false positive (not high, flagged)"
MODELS = {
    "Always \u201clow\u201d": "most_frequent",
    "Random guess": "stratified",
    "Logistic regression": "logistic_regression",
    "Random forest": "random_forest",
    "Gradient boosting": "gradient_boosting",
}


def main() -> None:
    deck = build()
    deck.presentation.save(SLIDES)
    print(f"{len(deck.presentation.slides)} slides written to {SLIDES.name}")


def build() -> Deck:
    deck = Deck()
    for make in (opening, bands, data, exploration, owners, clusters, models, final_test,
                 anomalies, conclusion):  # fmt: skip
        make(deck)
    properties = deck.presentation.core_properties
    properties.title = "Predicting the popularity band of GitHub repositories"
    properties.author = properties.last_modified_by = properties.keywords = ""
    properties.created = properties.modified = BUILT
    return deck


def opening(deck: Deck) -> None:
    deck.add_slide(
        OPENING,
        "Can we recognise a popular GitHub project without its stars?",
        """Hello. Our project is about popularity on GitHub. People can give a repository a star,
        and stars are a common sign of popularity. We asked a simple question. Can we recognise a
        popular project if we do not see its stars? We used only things like age, size, language
        and the time of the last update. The short answer is: a little, but not reliably. In the
        next minutes we show how we found this out, and where the limits are.""",
    )
    deck.text((0.6, 3.5, 11, 0.5), "Data mining course project", 22, color=LIGHT_BLUE)
    facts = {
        "[[facts:rows|,.0f]]": "public repositories",
        "[[facts:days|.0f]]": "random days, 2019 to 2025",
        "[[facts:requests|,.0f]]": "requests to the official API",
    }
    for i, (number, label) in enumerate(facts.items()):
        left = 0.6 + i * 4.1
        deck.text((left, 4.75, 3.8, 0.95), number, 54, color=WHITE, bold=True)
        deck.text((left, 5.75, 3.8, 0.5), label, 18, color=LIGHT_BLUE)
    cover = [f"{name}: {value}" for name, value in read_cover().items()]
    lines = ["   \u00b7   ".join(part) for part in (cover[:2], cover[2:]) if part]
    if lines:
        deck.text((0.6, 6.5, 12.1, 0.7), lines, 16, color=WHITE, gap=4)


def bands(deck: Deck) -> None:
    deck.add_slide(
        CONTENT,
        "The three popularity bands are very unequal",
        """Each row in our data is one public repository. We divided the repositories into three
        bands by their stars: low, medium and high. We fixed the limits before we collected any
        data. The bands are very unequal. About [[facts:low_percent|.0f]] percent are low, and less
        than 2 percent are high. This is important. A program that always says "low" is right most
        of the time, but it is useless, because it never finds a popular project. So we do not
        judge our models by accuracy alone. Our main score is macro F1, which gives every band the
        same weight. Please also note that we describe the situation today. We do not predict
        future stars.""",
    )
    deck.bars(
        (0.6, 1.5, 7.2, 5.1),
        "Share of repositories (%)",
        {
            "low: 10 to 99 stars": "facts:low_percent",
            "medium: 100 to 999": "facts:medium_percent",
            "high: 1,000 or more": "facts:high_percent",
        },
        (LIGHT_BLUE, BLUE, DARK_BLUE),
        ".1f",
        horizontal=True,
        highest=100,
    )
    deck.card(
        (8.2, 1.6, 4.5, 2.2),
        "Research question",
        "Can the characteristics of a GitHub repository predict its popularity band?",
        20,
    )
    deck.card(
        (8.2, 4.1, 4.5, 2.5),
        "Why accuracy is not enough",
        "Always answering \u201clow\u201d is right in [[facts:low_percent|.0f]]% of the cases and "
        "finds no popular project. Our main score is macro F1: every band counts the same.",
        18,
    )


def data(deck: Deck) -> None:
    deck.add_slide(
        CONTENT,
        "We sampled whole random days through the API",
        """We used the official GitHub API and no web scraping. A search shows at most 1,000
        results, so we could not ask for everything. Instead we drew [[facts:days|.0f]] random days
        between 2019 and 2025. We took every repository with ten or more stars that was created on
        these days. Each square here is one day. Names, links and descriptions were removed before
        anything was saved. Repositories from the same day have the same age, so they are not
        independent. That is why a whole day goes either to training, in blue, or to testing, in
        orange. You can also see a weakness: the test set has no day from 2019 and many days from
        2025.""",
    )
    table = pd.read_csv(SPLIT_DAYS)
    side, step = 0.5, 0.62
    for i, (year, days) in enumerate(table.groupby(table["created_day"].str[:4])):
        top = 1.65 + i * step
        deck.text((0.6, top + 0.07, 0.8, 0.4), str(year), 16, color=GRAY)
        for j, row in enumerate(days.sort_values("split", ascending=False).itertuples()):
            color = BLUE if row.split == "train" else ORANGE
            deck.square(1.4 + j * step, top, side, color, f"{row.created_day} {row.split}")
    deck.square(1.4, 6.2, 0.25, BLUE, "legend train")
    deck.text((1.75, 6.15, 2.4, 0.4), "[[facts:days_train|.0f]] training days", 16)
    deck.square(4.2, 6.2, 0.25, ORANGE, "legend test")
    deck.text((4.55, 6.15, 2.4, 0.4), "[[facts:days_test|.0f]] test days", 16)
    cards = {
        "Collected": "All public repositories with 10 or more stars from each day. "
        "[[facts:requests|.0f]] requests, none failed.",
        "Protected": "Names, links and descriptions were dropped in memory. No scraping, "
        "at most 25 searches per minute.",
        "Kept together": "Repositories of one day are related. Whole days are split, "
        "validated and resampled together.",
    }
    for i, (heading, body) in enumerate(cards.items()):
        deck.card((7.6, 1.65 + i * 1.68, 5.1, 1.5), heading, body, 16)


def exploration(deck: Deck) -> None:
    deck.add_slide(
        CONTENT,
        "Popular projects are active, but the bands overlap",
        """What do popular projects look like? The clearest difference is the last update. On the
        left you see the median time since the last push. In the high band it is
        [[medians_by_band_training_days:high:days_since_push|.0f]] days. In the low band it is more
        than one thousand days. On the right you see the problem.
        [[facts:pushed_recently_high_percent|.0f]] percent of the high band were updated in the last
        90 days, but also [[facts:pushed_recently_low_percent|.0f]] percent of the low band. The low
        band is about [[facts:low_per_high|.0f]] times larger, so most active projects are not
        popular. No characteristic has a strong correlation with stars. And we must be careful with
        the direction: maybe popularity brings updates, and not the other way round.""",
    )
    medians = "medians_by_band_training_days:{}:days_since_push"
    deck.bars(
        (0.6, 1.5, 5.9, 3.9),
        "Median days since the last push",
        {band: medians.format(band) for band in ("low", "medium", "high")},
        (LIGHT_BLUE, BLUE, DARK_BLUE),
        ",.0f",
    )
    deck.bars(
        (6.85, 1.5, 5.9, 3.9),
        "Pushed in the last 90 days (%)",
        {band: f"facts:pushed_recently_{band}_percent" for band in ("low", "high")},
        (LIGHT_BLUE, DARK_BLUE),
        ".0f",
        highest=60,
    )
    deck.card(
        (0.6, 5.6, 12.13, 1.15),
        "No characteristic is strongly related to stars",
        "The strongest rank correlation is "
        "[[spearman_training_days:days_since_push:stars|.2f]], with the days since the last push.",
        18,
    )


def owners(deck: Deck) -> None:
    deck.add_slide(
        CONTENT,
        "Organizations reach the high band more often",
        """Here we tested one hypothesis. Do repositories of organizations and of users differ in
        popularity? We used the Mann-Whitney test, because star counts are very skewed. The result
        is significant, but the effect is small. In the high band we find
        [[facts:owner_high_organization_percent|.1f]] percent of the repositories of organizations
        and [[facts:owner_high_user_percent|.1f]] percent of those of users. The difference is
        [[facts:owner_difference_points|.1f]] percentage points, with an interval from
        [[facts:owner_difference_points_low|.1f]] to [[facts:owner_difference_points_high|.1f]]. We
        computed the interval by resampling whole days, because repositories from one day belong
        together. This is not a cause. A successful personal project may simply move to an
        organization.""",
    )
    deck.bars(
        (0.6, 1.5, 6.2, 5.2),
        "Share of highly popular repositories (%)",
        {
            "Organizations": "facts:owner_high_organization_percent",
            "Users": "facts:owner_high_user_percent",
        },
        (BLUE, ORANGE),
        ".1f",
    )
    deck.text(
        (7.3, 1.55, 5.4, 1.0),
        "+[[facts:owner_difference_points|.1f]] points",
        54,
        color=DARK_BLUE,
        bold=True,
    )
    deck.text(
        (7.3, 2.6, 5.4, 0.5),
        "95% interval: [[facts:owner_difference_points_low|.1f]] to "
        "[[facts:owner_difference_points_high|.1f]] percentage points",
        18,
    )
    deck.card(
        (7.3, 3.45, 5.43, 1.55),
        "Significant, but small",
        "Mann-Whitney test: p < 0.001. Rank-biserial correlation: "
        "[[owner_type_comparison:rank_biserial:all repositories|.2f]].",
        18,
    )
    deck.card(
        (7.3, 5.2, 5.43, 1.5),
        "Not a cause",
        "Successful personal projects may move to an organization.",
        18,
    )


def clusters(deck: Deck) -> None:
    deck.add_slide(
        CONTENT,
        "Four clusters, but no clear borders between them",
        """Next we looked for groups, without using popularity. We used K-means on the five numeric
        characteristics and compared it with Ward clustering. The curve shows the silhouette, which
        tells us how well the groups are separated. It is highest for four groups, but the value is
        only [[clustering_k:4:silhouette|.2f]]. That is low, so the groups have no clear borders.
        The table describes them. Cluster one has topics. Cluster three is old and inactive.
        Cluster four has no description. So two of the clusters mostly say whether a field is
        filled in or not. We did not compare the clusters with popularity, because this needs the
        approval of the instructor.""",
    )
    deck.line(
        (0.6, 1.5, 5.4, 4.1),
        "Mean silhouette by number of clusters",
        {str(k): f"clustering_k:{k}:silhouette" for k in range(2, 11)},
        "4",
        ".2f",
        (0.18, 0.28),
        below=("2", "5"),
    )
    names = (
        "1  Documented, with topics",
        "2  Younger, without topics",
        "3  Old and inactive",
        "4  Without description",
    )
    columns = ("percent", "age_days_median", "days_since_push_median", "n_topics_median")
    rows = [["Cluster", "Share (%)", "Age (days)", "Last push (days)", "Topics"]] + [
        [name, *(f"[[cluster_profiles:{i}:{column}|,.0f]]" for column in columns)]
        for i, name in enumerate(names, start=1)
    ]
    deck.table((6.3, 1.65, 6.43, 3.0), rows, (2.63, 0.9, 0.95, 1.1, 0.85), row_height=0.6)
    deck.text((6.3, 4.8, 6.43, 0.4), "Medians on the original scale", 14, color=GRAY)
    deck.card(
        (0.6, 5.6, 12.13, 1.2),
        "A summary, not natural types",
        "Clusters 1 and 4 mostly mean \u201chas topics\u201d and \u201chas no description\u201d. "
        "Ward clustering prefers [[facts:ward_best_k|.0f]] clusters.",
        18,
    )


def models(deck: Deck) -> None:
    deck.add_slide(
        CONTENT,
        "The forest leads in macro F1, but not in ranking",
        """Now the classification. We compared three models with two simple baselines. In the
        cross-validation, whole days stay together, and every model is checked on
        [[facts:folds|.0f]] folds. On the left is macro F1, our main score. The random forest is
        best, but gradient boosting is almost the same. On the right is the average precision for
        the high band. It shows how well a model ranks the popular projects. Here the simple
        logistic regression is as good as the random forest. So we cannot say that one model is
        clearly the best. We also searched only small grids. The best value for the forest setting
        max features was at the edge of its grid, and the same is true for gradient boosting. A
        wider search might give better results.""",
    )
    colors = (LIGHT_GRAY, LIGHT_GRAY, LIGHT_BLUE, BLUE, LIGHT_BLUE)
    for left, title, score, highest in (
        (0.6, "Macro F1, all bands", "macro_f1", 0.5),
        (6.85, "Average precision, high band", "ap_high", 0.165),
    ):
        deck.bars(
            (left, 1.45, 5.9, 3.7),
            title,
            {name: f"cv_summary:{model}:{score}_mean" for name, model in MODELS.items()},
            colors,
            ".3f",
            horizontal=True,
            highest=highest,
        )
    deck.card(
        (0.6, 5.3, 5.9, 1.55),
        "Practically equal",
        "Forest and boosting differ by [[facts:forest_ahead_mean|.3f]]. The difference varies by "
        "[[facts:forest_ahead_sd|.3f]] between folds.",
        16,
    )
    deck.card(
        (6.83, 5.3, 5.9, 1.55),
        "Small grids",
        "The best max_features of the forest (0.3) and all best boosting settings lie at the "
        "edge of their grids.",
        16,
    )


def final_test(deck: Deck) -> None:
    deck.add_slide(
        CONTENT,
        "On unseen days the signal holds, but it is weak",
        f"""We saved the model first. Then we used the [[facts:days_test|.0f]] test days once
        to evaluate it. The macro F1 is [[test_scores:macro_f1:value|.2f]]. Always saying "low"
        gives [[facts:always_low_macro_f1|.2f]]. So the signal is real, also on new days. But look
        at the last row of the table. Of [[facts:high_test|.0f]] highly popular projects, the model
        finds [[{FOUND}:repositories|.0f]] and misses [[{MISSED}:repositories|.0f]]. It also calls
        [[{WRONG}:repositories|.0f]] other projects popular by mistake. These look like popular
        projects. They are large and recently updated, but half of them have about
        [[{WRONG}:median_stars|.0f]] stars or fewer. The most important characteristic is the time
        since the last push. The interval is rough, because we have only a few test days.""",
    )
    deck.text(
        (0.6, 1.5, 5.6, 0.45), "Macro F1 on [[facts:days_test|.0f]] test days", 18, color=GRAY
    )
    deck.text(
        (0.6, 1.95, 5.6, 1.1), "[[test_scores:macro_f1:value|.3f]]", 66, color=DARK_BLUE, bold=True
    )
    deck.text(
        (0.6, 3.15, 5.6, 0.9),
        [
            "95% interval: [[test_scores:macro_f1:low|.3f]] to [[test_scores:macro_f1:high|.3f]]",
            "Always \u201clow\u201d: [[facts:always_low_macro_f1|.3f]]",
        ],
        18,
        gap=4,
    )
    deck.card(
        (0.6, 4.35, 5.6, 2.35),
        "What drives the model",
        [
            "Days since the last push matter most. Without them, macro F1 in cross-validation "
            "falls from [[cv_summary:random_forest:macro_f1_mean|.3f]] to "
            "[[cv_summary:random_forest/without_push:macro_f1_mean|.3f]].",
            "Recent pushes may also be a result of popularity.",
        ],
        18,
    )
    header = ["Actual band", "called low", "called medium", "called high"]
    rows = [header] + [
        [
            band,
            *(f"[[test_confusion:{band}:{called}|,.0f]]" for called in ("low", "medium", "high")),
        ]
        for band in ("low", "medium", "high")
    ]
    fills = {(1, 1): LIGHT_BLUE, (2, 2): LIGHT_BLUE, (3, 3): LIGHT_BLUE}
    deck.table(
        (6.7, 1.6, 6.03, 2.6), rows, (1.35, 1.4, 1.78, 1.5), 16, fills=fills, row_height=0.65
    )
    deck.card(
        (6.7, 4.55, 2.9, 2.15),
        f"[[{MISSED}:repositories|.0f]] missed",
        "of [[facts:high_test|.0f]] highly popular projects. They are quieter than those found.",
        16,
        heading_size=26,
    )
    deck.card(
        (9.83, 4.55, 2.9, 2.15),
        f"[[{WRONG}:repositories|.0f]] false alarms",
        "Large and active projects with a median of about " f"[[{WRONG}:median_stars|.0f]] stars.",
        16,
        heading_size=26,
    )


def anomalies(deck: Deck) -> None:
    deck.add_slide(
        CONTENT,
        "Two methods flag two kinds of unusual projects",
        """As an extension we searched for unusual projects. Unusual means that few other
        repositories have a similar combination of stars, forks, open issues and age. We used two
        methods. Isolation Forest, in blue, mostly marks the biggest projects. LOF, in orange, marks
        strange combinations, for example more forks than stars. They agree on only
        [[anomaly_summary.json:flagged_by_both|.0f]] of [[anomaly_summary.json:flagged.lof|.0f]]
        projects. We have no correct answers for this task, so we made a check. We gave random
        projects the stars of another project. Overall, both methods miss most of these changes.
        LOF finds only [[anomaly_check:lof:flagged_percent|.0f]] percent. If the stars grew more
        than ten times, LOF finds [[facts:large_increase_found_lof|.0f]] percent, and Isolation
        Forest almost none. Please remember: unusual does not mean fake. We accuse nobody, and we
        do not know the reasons.""",
    )
    deck.picture(
        REPORT_DIR / "figures" / "anomaly_flagged.png",
        (0.6, 1.45, 7.6, 5.3),
        "Scatter plots of forks and open issues against stars. Isolation Forest flags the largest "
        "repositories, LOF flags unusual combinations at the edges.",
    )
    deck.card(
        (8.5, 1.5, 4.23, 1.45),
        "Isolation Forest (blue)",
        "[[anomaly_groups:extreme_in_one_value_percent:all isolation_forest|.0f]]% of its flags "
        "are extreme in a single value: the largest projects.",
        16,
    )
    deck.card(
        (8.5, 3.15, 4.23, 1.45),
        "Local Outlier Factor (orange)",
        "[[anomaly_patterns:more forks than stars:lof|.0f]]% of its flags have more forks than "
        "stars (all projects: [[anomaly_patterns:more forks than stars:all_repositories|.0f]]%).",
        16,
    )
    deck.card(
        (8.5, 4.8, 4.23, 1.95),
        "Check with exchanged stars",
        "Most are missed: LOF flags [[anomaly_check:lof:flagged_percent|.1f]]%, Isolation Forest "
        "[[anomaly_check:isolation_forest:flagged_percent|.1f]]% (chance: 1%). If stars grow more "
        "than 10 times: [[facts:large_increase_found_lof|.0f]]% and "
        "[[facts:large_increase_found_isolation_forest|.1f]]%.",
        16,
    )


def conclusion(deck: Deck) -> None:
    deck.add_slide(
        CLOSING,
        "The profile says something, but not much",
        """To sum up: what a project looks like today tells us something about its popularity, but
        not much. Active and large projects with topics are popular more often, but many unknown
        projects look the same. There are important limits. We saw everything at one moment, so we
        cannot speak about causes. We have only [[facts:days|.0f]] days. And several models are
        almost equally good. We changed our plan five times. Every change is written down with its
        reason. With more time, we would collect the same projects again after some months. We would
        also search wider grids and add more test days. Thank you for listening. We are happy to
        answer your questions.""",
    )
    columns = {
        "What we found": [
            "A real but limited signal: macro F1 [[test_scores:macro_f1:value|.2f]] against "
            "[[facts:always_low_macro_f1|.2f]]",
            "[[test_scores:recall_high:value|.0%]] of highly popular projects found",
            "No clearly separated clusters",
        ],
        "What limits it": [
            "Everything was observed at one moment: associations, not causes",
            "[[facts:days|.0f]] days, [[facts:days_test|.0f]] of them for the test",
            "Several models are almost equal, and the grids were small",
        ],
        "What comes next": [
            "Collect the same projects again after some months",
            "Search wider grids and tune the cut-off",
            "Add test days from all years",
        ],
    }
    for i, (heading, points) in enumerate(columns.items()):
        deck.card(
            (0.6 + i * 4.14, 1.7, 3.85, 4.1),
            heading,
            points,
            20,
            anchor=MSO_ANCHOR.TOP,
            fill=PALE,
            color=NAVY,
            heading_size=24,
        )
    deck.text(
        (0.6, 6.3, 12.1, 0.5),
        "Code, data and report: github.com/beratkrmn7/github-popularity-mining",
        16,
        color=LIGHT_BLUE,
    )


if __name__ == "__main__":
    main()
