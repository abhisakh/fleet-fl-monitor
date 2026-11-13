"""Evaluation metrics for RUL prediction. NumPy only (no torch), so baselines and tests can use them anywhere.

All functions take predictions and true RUL in cycles, as arrays of the same length.
"""

from __future__ import annotations

import numpy as np


def rmse(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(pred, float) - np.asarray(true, float)) ** 2)))


def mae(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(pred, float) - np.asarray(true, float))))


def nasa_score_terms(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """The NASA score contribution of each sample (see `nasa_score`)."""
    d = np.asarray(pred, float) - np.asarray(true, float)
    return np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)


def nasa_score(pred: np.ndarray, true: np.ndarray) -> float:
    """NASA PHM08 asymmetric score, summed over the samples (lower is better).

    With d = predicted - true RUL, each sample adds exp(-d/13) - 1 if d < 0 (early prediction)
    and exp(d/10) - 1 if d >= 0 (late prediction), so late predictions cost more.
    The sum grows with the number of samples, so compare nodes with `nasa_score_mean`.
    Weaknesses (design.md section 2, [20]): one large error dominates, and it rewards
    underestimating. Always report it next to RMSE.
    """
    return float(np.sum(nasa_score_terms(pred, true)))


def nasa_score_median(pred: np.ndarray, true: np.ndarray) -> float:
    """Median of the per-sample score terms: robust against the few huge errors that make the
    mean explode when a model is moved to data it was not trained for (nan for an empty input)."""
    terms = nasa_score_terms(pred, true)
    return float(np.median(terms)) if len(terms) else float("nan")


def nasa_score_mean(pred: np.ndarray, true: np.ndarray) -> float:
    """`nasa_score` divided by the number of samples (nan for an empty input)."""
    n = len(np.asarray(true))
    return nasa_score(pred, true) / n if n else float("nan")


def summarize(pred: np.ndarray, true: np.ndarray) -> dict:
    """All metrics in one dict, as printed in the baseline tables."""
    return {
        "rmse": rmse(pred, true),
        "mae": mae(pred, true),
        "score": nasa_score(pred, true),
        "score_mean": nasa_score_mean(pred, true),
        "score_median": nasa_score_median(pred, true),
        "n": int(len(true)),
    }
