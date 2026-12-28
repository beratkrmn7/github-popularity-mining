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

BUILT = datetime(2026, 12, 28)  # fixed, so that two builds do not differ
SLIDES = REPORT_DIR / "presentation.pptx"
TITLE = "Predicting the Popularity Band of GitHub Repositories"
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
    properties.title = TITLE
    properties.author = read_cover().get("Prepared by", "")
    properties.last_modified_by = properties.keywords = ""
    properties.created = properties.modified = BUILT
    return deck


def opening(deck: Deck) -> None:
    deck.add_slide(
        OPENING,
        "Can a popular GitHub project be recognised without its stars?",
        """Hello. My project is about popularity on GitHub. People can give a repository a star,
        and stars are a common sign of popularity. I asked one question. Can we recognise a
        popular project without seeing its stars? I used only things like age, size, language
        and the time of the last update. The short answer is: a little, but not reliably. I will
        show you how I found this.""",
    )
    deck.text((0.6, 3.5, 11, 0.5), f"{TITLE}: course project", 20, color=LIGHT_BLUE)
    facts = {
        "[[facts:rows|,.0f]]": "public repositories",
        "[[facts:days|.0f]]": "random days, 2019 to 2025",
        "[[facts:requests|,.0f]]": "requests to the official API",
    }
    for i, (number, label) in enumerate(facts.items()):
        left = 0.6 + i * 4.1
        deck.text((left, 4.45, 3.8, 0.95), number, 54, color=WHITE, bold=True)
        deck.text((left, 5.4, 3.8, 0.5), label, 18, color=LIGHT_BLUE)
    cover_details(deck)


def cover_details(deck: Deck) -> None:
    """Name in the first line, everything else from report/cover.json in the second line."""
    cover = read_cover()
    rest = [
        value if name == "Course" else f"{name}: {value}"
        for name, value in sorted(cover.items(), key=lambda item: item[0] == "Course")
        if name != "Prepared by"
    ]
    if "Prepared by" in cover:
        deck.text((0.6, 6.25, 12.1, 0.45), cover["Prepared by"], 22, color=WHITE, bold=True)
    if rest:
        deck.text((0.6, 6.72, 12.1, 0.4), "   \u00b7   ".join(rest), 16, color=WHITE)


def bands(deck: Deck) -> None:
    deck.add_slide(
        CONTENT,
        "The three popularity bands are very unequal",
        """Each row in my data is one public repository. I divided the repositories into three
        bands by their stars: low, medium and high. I fixed the limits before I collected the
        data. The bands are very unequal. About [[facts:low_percent|.0f]] percent are low, and
        less than 2 percent are high. So a program that always says "low" is right most of the
        time, but it never finds a popular project. This is why accuracy is not enough. My main
        score is macro F1. It gives every band the same weight. I describe the situation today.
        I do not predict future stars.""",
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
        "finds no popular project. My main score is macro F1: every band counts the same.",
        18,
    )


def data(deck: Deck) -> None:
    deck.add_slide(
        CONTENT,
        "I sampled whole random days through the API",
        """I used the official GitHub API and no web scraping. The data are from the 24th of
        December 2026. One search shows at most 1,000 results. So I drew [[facts:days|.0f]]
        random days between 2019 and 2025. I took every public repository that was created on
        these days, has ten or more stars and is not a fork. Each square is one day. I never
        saved names, links or descriptions, but the data are still not anonymous. A missing
        language or license became its own category. Repositories from the same day may be
        related. That is why a whole day goes to training, in blue, or to testing, in orange.
        One weakness is that the test set has no day from 2019.""",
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
        "Population": "Public, no forks, 10 or more stars, created on these days. "
        "Observed on 24 December 2026.",
        "Responsible collection": "Official API, no scraping, [[facts:requests|.0f]] requests. "
        "Names, links and descriptions were never stored.",
        "Preparation": "Missing language or license is its own category. Skewed numbers use a "
        "log scale. Unusual rows were kept.",
        "Whole days stay together": "Repositories of one day may be related, so a day is "
        "never divided between training and testing.",
    }
    for i, (heading, body) in enumerate(cards.items()):
        deck.card((7.6, 1.5 + i * 1.34, 5.13, 1.24), heading, body, 15)


def exploration(deck: Deck) -> None:
    deck.add_slide(
        CONTENT,
        "Popular projects are often active, but not always",
        """What do popular projects look like? The clearest difference is the last update. On
        the left you see the median time since the last push. In the high band it is
        [[medians_by_band_training_days:high:days_since_push|.0f]] days. In the low band it is
        more than one thousand days. On the right you see the problem.
        [[facts:pushed_recently_high_percent|.0f]] percent of the high band were updated in the
        last 90 days, but also [[facts:pushed_recently_low_percent|.0f]] percent of the low
        band. The low band is about [[facts:low_per_high|.0f]] times larger. So most active
        projects are not popular. No characteristic has a strong correlation with stars. The
        direction is also not clear. Maybe popularity brings updates, and not the other way
        round.""",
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
        """Do organizations and users differ in popularity? My null hypothesis says that both
        groups have the same distribution of stars. The planned Mann-Whitney test gives a tiny
        p-value. But this test needs independent repositories, and repositories from one day may
        be related. So I resampled whole days. With equal distributions, the rank correlation
        would be zero. My interval does not include zero. This is evidence for a difference, if
        the days are independent. But the effect is small. In the high band it is
        [[facts:owner_difference_points|.1f]] percentage points. Later I added a check with its
        own hypothesis. Every day has one vote. Organizations lead on
        [[owner_type_comparison:days_organization_higher:all repositories|.0f]] of
        [[facts:days|.0f]] days. This supports the pattern, but it does not test the first
        hypothesis. And it shows no cause. A successful personal project may move to an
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
        (7.3, 3.15, 5.43, 1.62),
        "Planned: are the star distributions equal?",
        "Rank-biserial correlation "
        "[[owner_type_comparison:rank_biserial:all repositories|.3f]], interval over days "
        "[[owner_type_comparison:rank_biserial_low:all repositories|.3f]] to "
        "[[owner_type_comparison:rank_biserial_high:all repositories|.3f]]. It excludes 0: "
        "a small difference. Mann-Whitney alone (p < 0.001) needs independent rows.",
        16,
    )
    deck.card(
        (7.3, 4.87, 5.43, 1.3),
        "Added later: a separate sign test",
        "One vote per day: organizations lead on "
        "[[owner_type_comparison:days_organization_higher:all repositories|.0f]] days, users on "
        "[[owner_type_comparison:days_user_higher:all repositories|.0f]]. "
        "Sign test: p\u00a0=\u00a0[[owner_type_comparison:sign_test_p:all repositories|.7f]].",
        16,
    )
    deck.text(
        (7.3, 6.25, 5.43, 0.5),
        "Two-sided, 5% level, independent days assumed. No cause shown.",
        14,
        color=GRAY,
    )


def clusters(deck: Deck) -> None:
    deck.add_slide(
        CONTENT,
        "Four clusters, but no clear borders between them",
        """Next I looked for groups, without using popularity. I used K-means on the five
        numeric characteristics and compared it with Ward clustering. I tried two to ten groups.
        This is a practical range, because many small groups are hard to explain. The curve is
        the silhouette. It is highest for four groups, but the value is only
        [[clustering_k:4:silhouette|.2f]]. That is low, so the groups have no clear borders. The
        table describes them. Cluster four mostly says that a description is missing. I did not
        compare the clusters with popularity, because this needs the approval of the instructor.""",
    )
    deck.line(
        (0.6, 1.5, 5.4, 4.1),
        "Mean silhouette by number of clusters",
        {str(k): f"clustering_k:{k}:silhouette" for k in range(2, 11)},
        "4",
        ".3f",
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
        "Cluster 4 mostly means \u201chas no description\u201d. "
        "Ward clustering prefers [[facts:ward_best_k|.0f]]. "
        "The range of 2 to 10 is a practical choice.",
        18,
    )


def models(deck: Deck) -> None:
    deck.add_slide(
        CONTENT,
        "The random forest leads, but only by a little",
        """Now the classification. I compared three models with two simple baselines. All
        results on this slide come from cross-validation on the training days. Whole days stay
        together, and every model is checked on [[facts:folds|.0f]] folds. On the left is macro
        F1. The random forest has the highest mean, but gradient boosting is close. On the right
        is the average precision for the high band. It shows how well a model ranks the popular
        projects. Here the logistic regression and the forest are very similar, but their
        decisions differ. The logistic regression finds more popular projects, but it is also
        wrong more often. I chose the forest, because my rule was the highest macro F1. A wider
        search might change the result.""",
    )
    colors = (LIGHT_GRAY, LIGHT_GRAY, LIGHT_BLUE, BLUE, LIGHT_BLUE)
    for left, title, score, highest in (
        (0.6, "Macro F1 in cross-validation, all bands", "macro_f1", 0.5),
        (6.85, "Average precision in cross-validation, high band", "ap_high", 0.165),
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
        "A small lead",
        "The forest is ahead of boosting by [[facts:forest_ahead_mean|.3f]] on average. The "
        "standard deviation of this difference between folds is [[facts:forest_ahead_sd|.3f]].",
        16,
    )
    deck.card(
        (6.83, 5.3, 5.9, 1.55),
        "Similar average precision, different decisions",
        "The logistic regression finds [[cv_summary:logistic_regression:recall_high_mean|.0%]] of "
        "the high band and the forest [[cv_summary:random_forest:recall_high_mean|.0%]]. Of their "
        "\u201chigh\u201d answers, [[cv_summary:logistic_regression:precision_high_mean|.0%]] and "
        "[[cv_summary:random_forest:precision_high_mean|.0%]] are correct.",
        16,
    )


def final_test(deck: Deck) -> None:
    deck.add_slide(
        CONTENT,
        "On the test days the signal holds, but it is weak",
        f"""I saved the model first. Then I used the [[facts:days_test|.0f]] test days once to
        evaluate it. No model was fitted, tuned or chosen with them. The macro F1 is
        [[test_scores:macro_f1:value|.2f]]. Always saying "low" gives
        [[facts:always_low_macro_f1|.2f]] on the same days. The accuracy is lower than for
        always "low", because the model takes a risk to find popular projects. Look at the last
        row of the table. Of [[facts:high_test|.0f]] highly popular projects, the model finds
        [[{FOUND}:repositories|.0f]] and misses [[{MISSED}:repositories|.0f]]. It also calls
        [[{WRONG}:repositories|.0f]] other projects popular by mistake. Half of them have about
        [[{WRONG}:median_stars|.0f]] stars or fewer. The interval is rough, because I have only
        a few test days.""",
    )
    deck.text(
        (0.6, 1.5, 5.6, 0.45), "Macro F1 on [[facts:days_test|.0f]] test days", 18, color=GRAY
    )
    deck.text(
        (0.6, 1.95, 5.6, 1.1), "[[test_scores:macro_f1:value|.3f]]", 66, color=DARK_BLUE, bold=True
    )
    deck.text(
        (0.6, 3.05, 5.6, 1.25),
        [
            "95% interval: [[test_scores:macro_f1:low|.3f]] to [[test_scores:macro_f1:high|.3f]]",
            "Always \u201clow\u201d on the same days: [[facts:always_low_macro_f1|.3f]]",
            "Accuracy: [[test_scores:accuracy:value|.3f]], always \u201clow\u201d: "
            "[[facts:always_low_accuracy|.3f]]",
        ],
        18,
        gap=4,
    )
    deck.card(
        (0.6, 4.55, 5.6, 2.15),
        "What the model relies on",
        [
            "Most on the days since the last push, then on size, age and topics. Without the last "
            "push, macro F1 in cross-validation falls from "
            "[[cv_summary:random_forest:macro_f1_mean|.3f]] to "
            "[[cv_summary:random_forest/without_push:macro_f1_mean|.3f]].",
            "Recent pushes may also be a result of popularity.",
        ],
        16,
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
        """As an extension I searched for unusual projects. Unusual means a rare combination of
        stars, forks, open issues and age. Isolation Forest, in blue, mostly marks the biggest
        projects. LOF, in orange, marks more unusual combinations, for example more forks than
        stars. They agree on only [[anomaly_summary.json:flagged_by_both|.0f]] of
        [[anomaly_summary.json:flagged.lof|.0f]] projects. To check the methods, I gave random
        projects the stars of another project. I count only the rows whose stars really changed.
        Both methods miss most of them. LOF finds only [[anomaly_check:lof:flagged_percent|.0f]]
        percent. If the stars grew more than ten times, LOF finds
        [[facts:large_increase_found_lof|.0f]] percent, and Isolation Forest almost none. This
        does not prove that the real flags are correct. And unusual does not mean fake. I accuse
        nobody.""",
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
        "are in the top 1% of stars, forks or open issues: the largest projects.",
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
        "Of [[anomaly_check:lof:changed_rows|,.0f]] rows whose stars really changed, LOF flags "
        "[[anomaly_check:lof:flagged_percent|.1f]]% and Isolation Forest "
        "[[anomaly_check:isolation_forest:flagged_percent|.1f]]% (chance: 1%). If stars grow more "
        "than 10 times: [[facts:large_increase_found_lof|.0f]]% and "
        "[[facts:large_increase_found_isolation_forest|.1f]]%.",
        15,
    )


def conclusion(deck: Deck) -> None:
    deck.add_slide(
        CLOSING,
        "The profile says something, but not much",
        """To sum up: what a project looks like today says something about its popularity, but
        not much. Active and large projects with topics are popular more often. But many
        little-known projects look the same. I saw everything at one moment, so I cannot speak
        about causes or about the future. My results are only about projects with at least ten
        stars. I have only [[facts:days|.0f]] days, and no model is clearly the best. I changed
        my plan six times, and every change is written down. With more time, I would collect the
        same projects again after some months. I would also add more test days. Thank you for
        listening. I am happy to answer your questions.""",
    )
    columns = {
        "What I found": [
            "A real but limited signal: test macro F1 [[test_scores:macro_f1:value|.2f]], "
            "always \u201clow\u201d [[facts:always_low_macro_f1|.2f]]",
            "[[test_scores:recall_high:value|.0%]] of highly popular projects found",
            "No clearly separated clusters",
        ],
        "What limits it": [
            "Observed at one moment: associations, not causes or forecasts",
            "Only [[facts:days|.0f]] days, and only projects with 10 or more stars",
            "No model is clearly the best, and the grids were small",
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
    repository = "github.com/beratkrmn7/github-popularity-mining"
    deck.text(
        (0.6, 6.3, 12.1, 0.5),
        f"Project on GitHub    {repository}",
        16,
        color=LIGHT_BLUE,
        url=f"https://{repository}",
    )


if __name__ == "__main__":
    main()
