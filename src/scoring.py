"""Scores for the three popularity bands, computed from confusion matrices.

A confusion matrix has the actual bands in its rows and the predicted bands in its columns, both in
the order of ``BANDS``. All functions also accept a stack of matrices, which makes the bootstrap
over days fast: a resample is a weighted sum of the matrices of the days.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src import config
from src.features import GROUP, TARGET
from src.split import BANDS

HIGH = "high"
N_RESAMPLES = 10_000
CONFIDENCE = 0.95


def count_confusions(actual: pd.Series, predicted: pd.Series) -> np.ndarray:
    """Count every pair of actual and predicted band."""
    return confusion_matrix(actual, predicted, labels=list(BANDS))


def scores_from_confusion(confusion: np.ndarray) -> dict[str, np.ndarray]:
    """Return accuracy, F1 averages and the scores of each band.

    A band that is never predicted gets a precision of 0, as fixed in Amendment 3.
    """
    counts = np.asarray(confusion, dtype=float)
    hits = np.diagonal(counts, axis1=-2, axis2=-1)
    actual, predicted = counts.sum(axis=-1), counts.sum(axis=-2)
    total = actual.sum(axis=-1)
    f1 = _divide(2 * hits, actual + predicted)
    by_band = {"precision": _divide(hits, predicted), "recall": _divide(hits, actual), "f1": f1}
    return {
        "accuracy": hits.sum(axis=-1) / total,
        "macro_f1": f1.mean(axis=-1),
        "weighted_f1": (f1 * actual).sum(axis=-1) / total,
        **{
            f"{name}_{band}": values[..., column]
            for name, values in by_band.items()
            for column, band in enumerate(BANDS)
        },
    }


def average_precision(is_high: np.ndarray, p_high: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Average precision of the high band for each column of ``weights`` (one weight per row).

    The same definition as in scikit-learn: the sum of precision times the increase in recall.
    """
    order = np.argsort(-p_high, kind="stable")
    ends = np.append(np.flatnonzero(np.diff(p_high[order])), len(order) - 1)
    ordered = weights[order]
    hits = np.cumsum(ordered * is_high[order, None], axis=0)[ends]
    flagged = np.cumsum(ordered, axis=0)[ends]
    gains = np.diff(hits, axis=0, prepend=0)
    return _divide((gains * _divide(hits, flagged)).sum(axis=0), hits[-1])


def score_predictions(predictions: pd.DataFrame) -> dict[str, float]:
    """Score a table with the actual band, ``predicted`` and ``p_high``."""
    confusion = count_confusions(predictions[TARGET], predictions["predicted"])
    is_high = (predictions[TARGET] == HIGH).to_numpy()
    p_high = predictions["p_high"].to_numpy()
    ap = average_precision(is_high, p_high, np.ones((len(predictions), 1)))
    scores = {name: float(value) for name, value in scores_from_confusion(confusion).items()}
    return {**scores, "ap_high": float(ap[0])}


def day_bootstrap(
    predictions: pd.DataFrame,
    n_resamples: int = N_RESAMPLES,
    seed: int = config.RANDOM_STATE,
    batch: int = 500,
) -> pd.DataFrame:
    """Score resamples of whole days drawn with replacement. One row is one resample."""
    days, day_of_row = np.unique(predictions[GROUP].astype(str), return_inverse=True)
    by_day = np.stack(
        [
            count_confusions(rows[TARGET], rows["predicted"])
            for _, rows in predictions.groupby(day_of_row)
        ]
    )
    draws = np.random.default_rng(seed).integers(0, len(days), (n_resamples, len(days)))
    times = np.stack([np.bincount(draw, minlength=len(days)) for draw in draws]).astype(float)
    scores = scores_from_confusion(np.tensordot(times, by_day, axes=1))
    is_high = (predictions[TARGET] == HIGH).to_numpy()
    p_high = predictions["p_high"].to_numpy()
    ap = [
        average_precision(is_high, p_high, times[start : start + batch, day_of_row].T)
        for start in range(0, n_resamples, batch)
    ]
    return pd.DataFrame({**scores, "ap_high": np.concatenate(ap)})


def with_intervals(predictions: pd.DataFrame, n_resamples: int = N_RESAMPLES) -> pd.DataFrame:
    """Return every score with its percentile interval over resampled days."""
    tail = (1 - CONFIDENCE) / 2
    resamples = day_bootstrap(predictions, n_resamples)
    limits = resamples.quantile([tail, 1 - tail]).T.set_axis(["low", "high"], axis=1)
    return limits.assign(value=pd.Series(score_predictions(predictions)))[["value", "low", "high"]]


def _divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(
        numerator, denominator, out=np.zeros(np.shape(numerator)), where=denominator > 0
    )
