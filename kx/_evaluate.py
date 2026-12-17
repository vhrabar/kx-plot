"""kx.evaluate: one call, every panel a model needs, picked from the data."""
from __future__ import annotations

import contextlib
from typing import Any

import matplotlib.pyplot as plt
import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from ._frame import name, wrap
from ._grid import grid
from ._metrics import classes
from ._plot import plot
from ._spec import parse
from ._theme import style_path
from .typing import AxesArray, Column, DataFrame

# a numeric y with more distinct values than this is a regression
LABELS = 10


def evaluate(y_true: Column, *scores: Column | DataFrame, spec: str = "", pos: object = None,
             **kw: Any) -> AxesArray:
    """A model report in one figure: kx.evaluate(y_true, score) or kx.evaluate(y_true, gbm, logreg).
    The task comes from the data:

    - binary y_true, 1-D scores: roc, pr, calib, proba (2 x 2), every score in each panel but proba (the first)
    - 2-D score (multiclass): roc per class, cm of the most likely class, proba of the true class
    - numeric y_true, many values: pva, resid, and a hist of the residuals

    :param y_true: the true labels, or the true values of a regression
    :param scores: the model's score per row, or a column per class, or its predictions for a regression. A binary
        task takes a second model's too
    :param spec: a theme and flags for every panel: spec='dark-grid'
    :param pos: the positive label of a binary task: kx.evaluate(survived, score, pos='died'). Without it 1/True,
        else the later of the two labels in sorted order
    :param kw: go to kx.grid (figsize=...)
    :returns: the flat array of axes; the figure is axs[0].figure
    :raises kx.SpecError: if the spec has a token that is wrong
    :raises ValueError: if there are more models than the task compares, pos= is given for another task than binary,
        or the labels and scores do not fit together
    :raises TypeError: if no score is given, or a lazy frame is
    """
    if not scores:
        raise TypeError("kx.evaluate needs y_true and at least one score: kx.evaluate(y_true, score)")
    y, scores = wrap(y_true), tuple(wrap(s) for s in scores)
    task = _task(y, scores)
    if task != "binary" and len(scores) > 1:
        raise ValueError(f"a {task} report takes one model's {'scores' if task == 'multiclass' else 'predictions'}; "
                         f"got {len(scores)}")
    if task == "binary" and len(scores) > 2:
        raise ValueError(f"the panels compare at most 2 models; got {len(scores)}. Call kx.evaluate once per pair")
    if task != "binary" and pos is not None:
        raise ValueError(f"pos= names the positive label of a binary task; this is a {task} report")
    named = [s if name(s) is not None or np.ndim(s) == 2
             else pd.Series(np.asarray(s).ravel(), name="score" if len(scores) == 1 else f"score {i + 1}")
             for i, s in enumerate(scores)]
    theme = parse(spec).theme if spec else None
    style = plt.style.context(["default", style_path(theme)]) if theme else contextlib.nullcontext()
    with style:
        panels = PANELS[task](y, named)
        axs = grid(len(panels), cols=2 if len(panels) == 4 else 3, **kw)
        for ax, (title, args, kind) in zip(axs, panels, strict=True):
            plot(*args, spec="-".join([kind, *([spec] if spec else [])]), ax=ax, title=title,
                 **({"pos": pos} if pos is not None else {}))
        if task == "regression":
            axs[2].set_xlabel("residual (actual - predicted)")
    return axs


def _task(y: ArrayLike, scores: tuple[Any, ...]) -> str:
    if any(np.ndim(s) == 2 and np.shape(s)[1] > 1 for s in scores):
        return "multiclass"
    v = pd.Series(np.asarray(y).ravel())
    if pd.api.types.is_numeric_dtype(v) and not pd.api.types.is_bool_dtype(v) and v.nunique() > LABELS:
        return "regression"
    return "binary"


def _binary(y: ArrayLike, scores: list[Any]) -> list[tuple[str, tuple[Any, ...], str]]:
    return [("ROC", (y, *scores), "roc"), ("precision-recall", (y, *scores), "pr"),
            ("calibration", (y, *scores), "calib"), (f"scores by class: {name(scores[0])}", (y, scores[0]), "proba")]


def _multiclass(y: ArrayLike, scores: list[Any]) -> list[tuple[str, tuple[Any, ...], str]]:
    score = scores[0]
    found = classes(y)
    cols = list(score.columns) if isinstance(score, (pd.DataFrame, nw.DataFrame)) else None
    # as _scored pairs columns
    names = cols if cols is not None and set(cols) <= set(found) else found
    pred = np.asarray(names, dtype=object)[np.asarray(score, dtype=float).argmax(axis=1)]
    return [("ROC, one-vs-rest", (y, score), "roc"), ("confusion matrix", (y, pred), "cm-norm-ann"),
            ("score of the true class", (y, score), "proba")]


def _regression(y: ArrayLike, scores: list[Any]) -> list[tuple[str, tuple[Any, ...], str]]:
    actual, predicted = np.asarray(y, dtype=float).ravel(), np.asarray(scores[0], dtype=float).ravel()
    return [("predicted vs actual", (y, scores[0]), "pva"), ("residuals", (y, scores[0]), "resid"),
            ("residual distribution", (pd.Series(actual - predicted, name="residual"),), "hist")]


PANELS = {"binary": _binary, "multiclass": _multiclass, "regression": _regression}
