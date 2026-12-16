"""
Metrics for the machine-learning kinds
"""
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from ._util import same_length, whole


def binary(y: ArrayLike, pos: object = None) -> np.ndarray:
    """y as a 0/1 int array: pos is positive, the rest negative. Without pos, 1/True is positive, else the later of
    two labels in sorted order."""
    v = np.asarray(y).ravel()
    if pd.isna(v).any():
        raise ValueError("y_true has missing values; drop those rows first")
    if pos is not None:
        hit = v.astype(object) == pos
        if not hit.any():
            raise ValueError(f"pos={pos!r} is not a label of y_true; its labels are {classes(v)}")
        return hit.astype(int)
    if v.dtype == bool:
        return v.astype(int)
    found = sorted(pd.unique(v), key=lambda c: (str(type(c)), c))
    if set(found) <= {0, 1}:
        return (v == 1).astype(int)
    if len(found) == 2:
        return (v == found[1]).astype(int)
    if len(found) == 1:
        raise ValueError(f"y_true has one label only ({found[0]!r}); a binary metric needs two classes")
    raise ValueError(f"y_true has {len(found)} labels but the score is 1-D; "
                     "for multiclass pass a 2-D score, one column per class")


def _pair(y: ArrayLike, s: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """0/1 labels and float scores of the same length, checked."""
    sc = np.asarray(s, dtype=float)
    if sc.ndim > 1 and sc.shape[1] > 1:
        raise ValueError(f"score has {sc.shape[1]} columns; a binary metric takes one score per row")
    sc = sc.ravel()
    t = binary(y)
    same_length(len(t), len(sc), "y_true", "the score")
    if not np.isfinite(sc).all():
        raise ValueError("score has NaN or inf values; drop those rows first")
    return t, sc


def _counts(y: ArrayLike, s: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """True and false positives at each distinct threshold, highest score first, so tied scores are one step.
    Returns tps, fps, thresholds and the number of positives and negatives."""
    t, sc = _pair(y, s)
    order = np.argsort(-sc, kind="mergesort")
    t, sc = t[order], sc[order]
    # the last row of each run of tied scores
    last = np.r_[np.flatnonzero(np.diff(sc)), len(sc) - 1]
    tps = np.cumsum(t)[last]
    fps = (last + 1) - tps
    return tps, fps, sc[last], int(t.sum()), len(t) - int(t.sum())


def _both(pos: int, neg: int, what: str) -> None:
    if not pos or not neg:
        raise ValueError(f"{what} needs both classes in y_true; it has only {'negatives' if neg else 'positives'}")


def roc_curve(y: ArrayLike, s: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """False and true positive rates at each distinct threshold, from (0, 0) at threshold inf to (1, 1)."""
    tps, fps, thr, pos, neg = _counts(y, s)
    _both(pos, neg, "a ROC curve")
    return np.r_[0, fps / neg], np.r_[0, tps / pos], np.r_[np.inf, thr]


def pr_curve(y: ArrayLike, s: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precision and recall at each distinct threshold, highest first, from (1, 0) at threshold inf."""
    tps, fps, thr, pos, _ = _counts(y, s)
    if not pos:
        raise ValueError("a PR curve needs positives in y_true; it has only negatives")
    return np.r_[1, tps / (tps + fps)], np.r_[0, tps / pos], np.r_[np.inf, thr]


def roc_auc(y_true: ArrayLike, score: ArrayLike, pos: object = None) -> float:
    """Area under the ROC curve, by trapezoids: 1 is a perfect ranking, 0.5 a random one.

    :param y_true: the true labels, two classes
    :param score: a score per row, higher for the positive class
    :param pos: the positive label; without it 1/True is positive, else the later of two labels in sorted order
    :returns: the area, 0 to 1
    :raises ValueError: if y_true does not have two classes or has missing values, pos is not one of its labels, or
        the score has another length, several columns, or NaN or inf values
    """
    fpr, tpr, _ = roc_curve(binary(y_true, pos), score)
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


def pr_ap(y_true: ArrayLike, score: ArrayLike, pos: object = None) -> float:
    """Average precision: the step sum Σ (Rₙ - Rₙ₋₁) Pₙ over thresholds, as scikit-learn computes it.
    Trapezoids would overstate it.

    :param y_true: the true labels, two classes
    :param score: a score per row, higher for the positive class
    :param pos: the positive label, as in roc_auc
    :returns: the average precision, 0 to 1
    :raises ValueError: if y_true has no positives, is not binary or has missing values, pos is not one of its
        labels, or the score has another length, several columns, or NaN or inf values
    """
    precision, recall, _ = pr_curve(binary(y_true, pos), score)
    return float(np.sum(np.diff(recall) * precision[1:]))


def classes(*arrays: ArrayLike) -> list[Any]:
    """The labels found in any of arrays, sorted (numbers before text when both occur)."""
    found = set().union(*(pd.unique(np.asarray(a, dtype=object).ravel()) for a in arrays))
    return sorted(found, key=lambda c: (str(type(c)), c))


def confusion(y: ArrayLike, p: ArrayLike, labels: list[Any] | None = None) -> np.ndarray:
    """Counts with the true class down the rows and the predicted class along the columns.
    labels default to the union of both arrays in sorted order, so a class never predicted still gets a column."""
    t, q = np.asarray(y, dtype=object).ravel(), np.asarray(p, dtype=object).ravel()
    same_length(len(t), len(q), "y_true", "y_pred")
    if labels is None:
        labels = classes(t, q)
    index = {c: i for i, c in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)), dtype=int)
    for a, b in zip(t, q, strict=True):
        if a in index and b in index:
            m[index[a], index[b]] += 1
    return m


def fit_errors(actual: ArrayLike, predicted: ArrayLike) -> tuple[float, float, float]:
    """R², RMSE and MAE of a regression's predictions. R² is 1 - SSres / SStot, so below 0 is worse than the mean."""
    a, p = np.asarray(actual, dtype=float).ravel(), np.asarray(predicted, dtype=float).ravel()
    same_length(len(a), len(p), "actual", "predicted")
    if not (np.isfinite(a).all() and np.isfinite(p).all()):
        raise ValueError("actual or predicted has NaN or inf values; drop those rows first")
    err = a - p
    total = np.sum((a - a.mean()) ** 2)
    r2 = 1 - np.sum(err ** 2) / total if total else float("nan")
    return float(r2), float(np.sqrt(np.mean(err ** 2))), float(np.mean(np.abs(err)))


def brier(y: ArrayLike, s: ArrayLike) -> float:
    """Mean squared gap between the score and the 0/1 outcome: 0 is perfect."""
    t, sc = _pair(y, s)
    return float(np.mean((sc - t) ** 2))


def calibration(y: ArrayLike, s: ArrayLike, bins: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean score, observed positive rate and row count in each of bins equal-width bins over 0..1.
    Empty bins are left out."""
    whole(bins, "bins", "the number of equal-width bins over 0..1")
    t, sc = _pair(y, s)
    if sc.min() < 0 or sc.max() > 1:
        raise ValueError("calibration needs scores between 0 and 1, such as predicted probabilities")
    # a score of exactly 1 goes in the last bin
    which = np.clip(np.floor(sc * bins).astype(int), 0, bins - 1)
    n = np.bincount(which, minlength=bins)
    full = n > 0
    mean = np.bincount(which, weights=sc, minlength=bins)[full] / n[full]
    rate = np.bincount(which, weights=t, minlength=bins)[full] / n[full]
    return mean, rate, n[full]


def thresholds(y: ArrayLike, s: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Each distinct score as a threshold (score >= it is positive), highest first, with the precision, recall
    and F1 there."""
    tps, fps, thr, pos, _ = _counts(y, s)
    if not pos:
        raise ValueError("precision and recall need positives in y_true; it has only negatives")
    precision, recall = tps / (tps + fps), tps / pos
    with np.errstate(invalid="ignore"):
        # 0 where both are 0
        f1 = np.nan_to_num(2 * precision * recall / (precision + recall))
    return thr, precision, recall, f1


def gain(y: ArrayLike, s: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Share of rows taken, best scores first, and the share of positives found, from (0, 0) to (1, 1)."""
    tps, fps, _, pos, neg = _counts(y, s)
    if not pos:
        raise ValueError("a gain curve needs positives in y_true; it has only negatives")
    return np.r_[0, (tps + fps) / (pos + neg)], np.r_[0, tps / pos]


def knee(x: ArrayLike, y: ArrayLike) -> int:
    """Index of the knee: the point farthest from the straight line between the first and last points, with both
    axes scaled to 0..1 so the units of x and y do not matter."""
    xs, ys = np.asarray(x, dtype=float).ravel(), np.asarray(y, dtype=float).ravel()
    if len(xs) < 3:
        raise ValueError(f"a knee needs at least 3 points; got {len(xs)}")
    if not (np.isfinite(xs).all() and np.isfinite(ys).all()):
        raise ValueError("x or y has NaN or inf values; drop those points first")
    span = np.ptp(xs) or 1.0, np.ptp(ys) or 1.0
    u, v = (xs - xs[0]) / span[0], (ys - ys[0]) / span[1]
    # the chord from the first point to the last
    ex, ey = u[-1], v[-1]
    # distance to the chord, up to its constant length
    return int(np.argmax(np.abs(u * ey - v * ex)))
