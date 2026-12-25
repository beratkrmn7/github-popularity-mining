"""Run the clustering of docs/PROPOSAL.md, Amendment 3, and write its tables.

Run from the project root (a few minutes):

    python -m src.run_clustering
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn import config_context
from sklearn.metrics import adjusted_rand_score, silhouette_samples
from sklearn.preprocessing import RobustScaler, StandardScaler

from src import clustering as cl
from src import config

N_WORKERS = 6
CHUNK_MB = 256  # memory for distances in each worker
N_SEEDS = 20
N_RESAMPLES = 100
SUMMARY = config.TABLES_DIR / "clustering_summary.json"


def main() -> None:
    rows = cl.load_rows()
    values = cl.feature_matrix(rows)
    scores, labels, silhouettes = scan_k(values)
    k = cl.choose_k(scores["silhouette"])
    chosen = labels[k]
    stability = scan_stability(values, rows["created_day"], labels)
    ward = compare_ward(values, labels)
    _write(scores.join(stability).join(ward), "clustering_k")
    _write(cl.numeric_profile(rows, chosen), "cluster_profiles")
    _write(cl.category_profile(rows, chosen), "cluster_categories")
    _write(pd.crosstab(cl.zero_groups(rows), chosen), "cluster_zero_groups")
    _write(sensitivity(rows, chosen, k), "clustering_sensitivity")
    summary = {
        "k": k,
        "rows": len(rows),
        "silhouette_by_cluster": _mean_by_cluster(silhouettes[k], chosen),
        "share_of_negative_silhouettes": float((silhouettes[k] < 0).mean()),
        "k_chosen_with_two_level_columns": _k_with_two_level(rows),
        **cl.zero_rule(rows, chosen),
    }
    SUMMARY.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=2))


def scan_k(
    values: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Fit K-means for every k. Return scores, labels by size and the silhouette of every row."""
    results = _parallel(delayed(_fit_k)(values, k) for k in cl.K_VALUES)
    scores = pd.DataFrame(
        {k: _describe_k(*result) for k, result in zip(cl.K_VALUES, results, strict=True)}
    ).T.rename_axis("k")
    labels = {k: result[1] for k, result in zip(cl.K_VALUES, results, strict=True)}
    silhouettes = {k: result[2] for k, result in zip(cl.K_VALUES, results, strict=True)}
    return scores, labels, silhouettes


def scan_stability(
    values: pd.DataFrame, days: pd.Series, labels: dict[int, np.ndarray]
) -> pd.DataFrame:
    """Agreement with the main result for other random starts and for resampled days."""
    by_seed = _parallel(
        delayed(cl.ari_of_seed)(values, labels[k], k, seed)
        for k in cl.K_VALUES
        for seed in range(N_SEEDS)
    )
    by_resample = _parallel(
        delayed(cl.ari_of_resample)(values, days, labels[k], k, seed)
        for k in cl.K_VALUES
        for seed in range(N_RESAMPLES)
    )
    seeds = np.reshape(by_seed, (len(cl.K_VALUES), N_SEEDS))
    resamples = np.reshape(by_resample, (len(cl.K_VALUES), N_RESAMPLES))
    return pd.DataFrame(
        {
            "seed_ari_median": np.median(seeds, axis=1),
            "seed_ari_min": seeds.min(axis=1),
            "bootstrap_ari_median": np.median(resamples, axis=1),
            "bootstrap_ari_p05": np.quantile(resamples, 0.05, axis=1),
            "bootstrap_ari_min": resamples.min(axis=1),
        },
        index=pd.Index(cl.K_VALUES, name="k"),
    )


def compare_ward(values: pd.DataFrame, labels: dict[int, np.ndarray]) -> pd.DataFrame:
    """Silhouette of Ward and its agreement with K-means on the same subsample."""
    scaled = StandardScaler().fit_transform(values)
    sample = cl.ward_sample(len(values))
    tree = cl.ward_tree(scaled[sample])
    table = {}
    for k in cl.K_VALUES:
        ward = cl.cut_tree(tree, k)
        main = labels[k][sample]
        table[k] = {
            "ward_silhouette": silhouette_samples(scaled[sample], ward).mean(),
            "kmeans_silhouette_same_rows": silhouette_samples(scaled[sample], main).mean(),
            "ward_ari": adjusted_rand_score(main, ward),
        }
    return pd.DataFrame(table).T


def sensitivity(rows: pd.DataFrame, chosen: np.ndarray, k: int) -> pd.DataFrame:
    """Agreement with the main result after one change at a time."""
    values = cl.feature_matrix(rows)
    kept = ~rows["is_empty_like"].to_numpy()
    results = {
        "two-level columns added": _ari(cl.feature_matrix(rows, with_two_level=True), chosen, k),
        "scaled by median and IQR": _ari(values, chosen, k, RobustScaler()),
        "without empty-like rows": _ari(values[kept], chosen[kept], k),
    }
    for name, others in cl.leave_one_out(list(values)).items():
        results[f"without {name}"] = _ari(values[others], chosen, k)
    return pd.DataFrame({"ari_with_main_result": results}).rename_axis("change")


# --- Helpers ---------------------------------------------------------------------------------


def _parallel(tasks: object) -> list:
    return Parallel(n_jobs=N_WORKERS)(tasks)


def _fit_k(values: pd.DataFrame, k: int) -> tuple[float, np.ndarray, np.ndarray]:
    model = cl.kmeans(k).fit(values)
    labels = cl.labels_by_size(model[-1].labels_)
    with config_context(working_memory=CHUNK_MB):
        silhouettes = silhouette_samples(model[0].transform(values), labels)
    return model[-1].inertia_, labels, silhouettes


def _describe_k(inertia: float, labels: np.ndarray, silhouettes: np.ndarray) -> dict[str, float]:
    sizes = np.unique(labels, return_counts=True)[1]
    return {
        "inertia": inertia,
        "silhouette": silhouettes.mean(),
        "smallest_cluster_percent": sizes.min() / len(labels) * 100,
        "largest_cluster_percent": sizes.max() / len(labels) * 100,
    }


def _ari(values: pd.DataFrame, reference: np.ndarray, k: int, scaler: object = None) -> float:
    return adjusted_rand_score(reference, cl.kmeans(k, scaler=scaler).fit_predict(values))


def _k_with_two_level(rows: pd.DataFrame) -> int:
    scores, _, _ = scan_k(cl.feature_matrix(rows, with_two_level=True))
    _write(scores, "clustering_k_with_two_level_columns")
    return cl.choose_k(scores["silhouette"])


def _mean_by_cluster(silhouettes: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    means = pd.Series(silhouettes).groupby(labels).mean()
    return {str(cluster): float(value) for cluster, value in means.items()}


def _write(table: pd.DataFrame, name: str) -> None:
    table.to_csv(config.TABLES_DIR / f"{name}.csv", lineterminator="\n")


if __name__ == "__main__":
    main()
