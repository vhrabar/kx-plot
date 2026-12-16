"""
Machine-learning kinds: truth first, then predictions or scores.
"""
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.patheffects import withStroke
from numpy.typing import ArrayLike

from .._frame import wrap
from .._metrics import (
    binary,
    brier,
    calibration,
    classes,
    confusion,
    fit_errors,
    knee,
    pr_ap,
    pr_curve,
    roc_auc,
    roc_curve,
    thresholds,
)
from .._metrics import gain as gains
from .._spec import kind
from .._util import COLOUR, categories, colorbar, label, norm
from .basic import _bars, _check_scatter, _legend_right, _levels, band, scatter
from .dist import _hist
from .table import _matrix, hexbin

HEXBIN = 5000                                   # pva: more points than this draw as hexagons


def _flat(a: ArrayLike, name: str) -> np.ndarray:
    """a as a 1-D object array of class labels, or an error saying how to get one from scores."""
    if np.ndim(a) == 2 and np.shape(a)[1] > 1:
        raise ValueError(f"{name} is 2-D, one column per class; kind 'cm' takes one label per row: "
                         "pass proba.argmax(axis=1), or df.idxmax(axis=1) for class names")
    v = np.asarray(a, dtype=object).ravel()
    if pd.isna(v).any():
        raise ValueError(f"{name} has missing values; drop those rows first")
    return v


def _check_cm(y: ArrayLike, z: ArrayLike | None, flags: set[str]) -> None:
    if z is not None:
        raise ValueError("kind 'cm' compares y_true (x) with y_pred (y); it takes no z")
    _flat(y, "y_pred")


@kind("cm", flags=("norm", "ann", "nocb"), check=_check_cm)
def cm(ax: Axes, x: ArrayLike, y: ArrayLike, z: None, flags: set[str], **kw: Any) -> None:
    """Confusion matrix: kx.plot(y_true, y_pred, 'cm'). True classes down the rows, predicted along the columns,
    as in scikit-learn; every label of either array gets a row and a column.
    norm = each row sums to 1 (the recall of each class), ann = the value in each cell, nocb = no colorbar.
    kw: ax.imshow."""
    t, p = _flat(x, "y_true"), _flat(y, "y_pred")
    if len(t) != len(p):
        raise ValueError(f"y_true has {len(t)} values but y_pred has {len(p)}")
    labels = classes(t, p)
    frame = pd.DataFrame(confusion(t, p, labels), index=pd.Index(labels, name="true"),
                         columns=pd.Index(labels, name="predicted"))
    if "norm" in flags:                         # a class never true has no row total: its cells stay blank
        frame = frame.div(frame.sum(axis=1).replace(0, np.nan), axis=0)
        _matrix(ax, frame, flags, "share of true class", "{:.0%}", **{"vmin": 0, "vmax": 1, **kw})
    else:
        _matrix(ax, frame, flags, "count", "{:g}", **{"vmin": 0, **kw})


def _check_scores(y: ArrayLike, z: ArrayLike | None, flags: set[str]) -> None:
    if z is not None and np.ndim(y) == 2 and np.shape(y)[1] > 1:
        raise ValueError("a 2-D score already draws one curve per class; z adds a second binary model only")
    if z is not None and np.ndim(z) == 2 and np.shape(z)[1] > 1:
        raise ValueError("z is a second model's 1-D score; for multiclass pass one 2-D score as y")


def _scored(x: ArrayLike, y: ArrayLike, z: ArrayLike | None,
            pos: Any = None) -> list[tuple[np.ndarray, np.ndarray, str]]:
    """(0/1 truth, score, name) per curve: y and z for a binary task, with pos the positive label, one-vs-rest per
    column of a 2-D y. The class of each column is its DataFrame name when y_true has it, else the sorted labels
    of y_true."""
    if not (np.ndim(y) == 2 and np.shape(y)[1] > 1):
        t = binary(x, pos)
        return [(t, np.asarray(s, dtype=float).ravel(), label(s, n)) for s, n in ((y, "y"), (z, "z"))
                if s is not None]
    if pos is not None:
        raise ValueError("pos= names the positive label of a binary task; a 2-D score has a column per class")
    truth = np.asarray(x, dtype=object).ravel()
    found, scores = classes(truth), np.asarray(y, dtype=float)
    cols = list(y.columns) if isinstance(y, (pd.DataFrame, nw.DataFrame)) else None
    if cols is not None and set(cols) <= set(found):
        pairs = list(zip(cols, cols, strict=True))
    elif len(found) == scores.shape[1]:
        pairs = list(zip(found, cols or found, strict=True))
    else:
        raise ValueError(f"the score has {scores.shape[1]} columns but y_true has {len(found)} labels "
                         f"{found}; pass one column per class, named after the labels or in their sorted order")
    return [((truth == c).astype(int), scores[:, j], str(name)) for j, (c, name) in enumerate(pairs)]


def _chance(ax: Axes, xs: list[float], ys: list[float], color: Any = None) -> None:
    """A dotted line for what a random model scores, in the text colour unless it belongs to one curve."""
    ax.plot(xs, ys, color=color or plt.rcParams["text.color"], linestyle=":", linewidth=1, marker="",
            alpha=0.6, zorder=1)


def _unit(ax: Axes, xlabel: str, ylabel: str, loc: str) -> None:
    """Both axes from 0 to 1, labelled, with the legend drawn: the metric is the point of the plot."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(loc=loc)


@kind("roc", check=_check_scores)
def roc(ax: Axes, x: ArrayLike, y: ArrayLike, z: ArrayLike | None, flags: set[str], pos: Any = None,
        **kw: Any) -> None:
    """ROC curve: kx.plot(y_true, score, 'roc'), the true positive rate against the false positive rate as the
    threshold falls, with the AUC in the legend. z = a second model's score; a 2-D score (one column per class)
    draws one curve per class, one-vs-rest. pos= names the positive label: kx.plot(y, score, 'roc', pos='died').
    kw: the curves (ax.plot)."""
    for t, s, name in _scored(x, y, z, pos):
        fpr, tpr, _ = roc_curve(t, s)
        ax.plot(fpr, tpr, **{"label": f"{name} (AUC {roc_auc(t, s):.2f})", **kw})
    _chance(ax, [0, 1], [0, 1])
    ax.set_aspect("equal")
    _unit(ax, "false positive rate", "true positive rate", "lower right")


@kind("pr", check=_check_scores)
def pr(ax: Axes, x: ArrayLike, y: ArrayLike, z: ArrayLike | None, flags: set[str], pos: Any = None,
       **kw: Any) -> None:
    """Precision-recall curve: kx.plot(y_true, score, 'pr'), precision against recall as the threshold falls,
    with the average precision in the legend and a dotted baseline at the positive rate, what a random model gets.
    z = a second model's score; a 2-D score (one column per class) draws one curve and baseline per class,
    one-vs-rest. pos= names the positive label. kw: the curves (ax.plot)."""
    curves = _scored(x, y, z, pos)
    shared = len(curves) == 1 or z is not None              # y and z score the same truth: one baseline
    for t, s, name in curves:
        precision, recall, _ = pr_curve(t, s)
        ln, = ax.plot(recall, precision, **{"drawstyle": "steps-pre",      # the steps AP sums
                                            "label": f"{name} (AP {pr_ap(t, s):.2f})", **kw})
        if not shared:
            _chance(ax, [0, 1], [t.mean()] * 2, ln.get_color())
    if shared:
        _chance(ax, [0, 1], [curves[0][0].mean()] * 2)
    _unit(ax, "recall", "precision", "lower left")


@kind("calib", check=_check_scores)
def calib(ax: Axes, x: ArrayLike, y: ArrayLike, z: ArrayLike | None, flags: set[str], bins: int = 10,
          pos: Any = None, **kw: Any) -> None:
    """Reliability diagram: kx.plot(y_true, score, 'calib'), the observed positive rate against the mean score in
    bins= equal-width bins over 0..1 (10), with markers sized by the rows in each bin and the Brier score in the
    legend. On the dotted diagonal, a score of 0.7 comes true 70% of the time; empty bins are left out.
    z = a second model's score; a 2-D score draws one line per class, one-vs-rest. pos= names the positive label.
    kw: the lines (ax.plot)."""
    curves = [(name, *calibration(t, s, bins), brier(t, s)) for t, s, name in _scored(x, y, z, pos)]
    most = max(n.max() for _, _, _, n, _ in curves)
    for name, mean, rate, n, score in curves:
        ln, = ax.plot(mean, rate, **{"marker": "", "clip_on": False, "label": f"{name} (Brier {score:.3f})", **kw})
        ax.scatter(mean, rate, s=10 + 90 * n / most, color=ln.get_color(), zorder=3, clip_on=False)   # 0 and 1 too
    _chance(ax, [0, 1], [0, 1])
    ax.set_aspect("equal")
    _unit(ax, "mean score", "observed positive rate", "upper left")


def _check_proba(y: ArrayLike, z: ArrayLike | None, flags: set[str]) -> None:
    if z is not None:
        raise ValueError("kind 'proba' shows one model's scores; compare two models with 'roc', 'pr' or 'calib'")


@kind("proba", flags=("norm",), check=_check_proba)
def proba(ax: Axes, x: ArrayLike, y: ArrayLike, z: None, flags: set[str], bins: int = 20, pos: Any = None,
          **kw: Any) -> None:
    """Score distribution per true class: kx.plot(y_true, score, 'proba'), one histogram per class on the same
    bins= equal-width bins over 0..1 (20). Where they overlap, the model confuses the classes.
    A 2-D score (one column per class) shows each row's score for its own true class.
    norm = densities (area 1 each), for imbalanced classes. pos= names the positive label, drawn last as the
    positive class is without it. kw: ax.hist."""
    if np.ndim(y) == 2 and np.shape(y)[1] > 1:
        series = [(s[t == 1], name) for t, s, name in _scored(x, y, None, pos)]
        xlabel = "score of the true class"
    else:
        s, t = np.asarray(y, dtype=float).ravel(), np.asarray(x, dtype=object).ravel()
        # two classes, or a hint for multiclass
        positive = binary(t, pos).astype(bool)
        if len(s) != len(t):
            raise ValueError(f"y_true has {len(t)} values but the score has {len(s)}")
        series = [(s[t == c], str(c)) for c in classes(t[~positive])]
        if positive.any():
            series.append((s[positive], str(t[positive][0])))
        xlabel = label(y, "score")
    every = np.concatenate([v for v, _ in series])
    if not np.isfinite(every).all():
        raise ValueError("score has NaN or inf values; drop those rows first")
    if every.min() < 0 or every.max() > 1:
        raise ValueError("kind 'proba' needs scores between 0 and 1, such as predicted probabilities")
    _hist(ax, series, np.linspace(0, 1, bins + 1), flags & {"norm"}, **kw)
    ax.set_xlim(0, 1)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("density" if "norm" in flags else "count")
    ax.legend(title=label(x, "true class"))


def _check_thresh(y: ArrayLike, z: ArrayLike | None, flags: set[str]) -> None:
    if z is not None:
        raise ValueError("kind 'thresh' shows one model's scores; compare two models with 'roc', 'pr' or 'calib'")


def _best(ax: Axes, at: float, text: str) -> None:
    """best: a dashed vertical line at the best x, with what makes it best in the legend."""
    ax.axvline(at, color=plt.rcParams["text.color"], linestyle="--", linewidth=1, alpha=0.8, label=text)


@kind("thresh", flags=("best",), check=_check_thresh)
def thresh(ax: Axes, x: ArrayLike, y: ArrayLike, z: None, flags: set[str], pos: Any = None, **kw: Any) -> None:
    """Precision, recall and F1 against the decision threshold: kx.plot(y_true, score, 'thresh').
    A row is positive when its score is at or above the threshold. best = a dashed line at the threshold with the
    highest F1. pos= names the positive label. kw: the three lines (ax.plot)."""
    thr, precision, recall, f1 = thresholds(binary(x, pos), y)
    for values, name in ((precision, "precision"), (recall, "recall"), (f1, "F1")):
        ax.plot(thr, values, **{"label": name, **kw})
    if "best" in flags:
        i = int(np.argmax(f1))                  # ties: the highest threshold, the fewest positives
        _best(ax, thr[i], f"best F1 {f1[i]:.2f} at {thr[i]:.3g}")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(f"threshold on {label(y, 'score')}")
    ax.legend(loc="lower left")


def _ranked(ax: Axes, x: ArrayLike, y: ArrayLike, z: ArrayLike | None, lift: bool, pos: Any = None,
            **kw: Any) -> None:
    """gain or lift of each model against the share of rows taken, best scores first."""
    curves = _scored(x, y, z, pos)
    shared = len(curves) == 1 or z is not None              # y and z score the same truth: one perfect model
    for t, s, name in curves:
        taken, found = gains(t, s)
        if lift:                                # found / taken, from the first rows taken on
            ln, = ax.plot(taken[1:], found[1:] / taken[1:], **{"label": name, **kw})
        else:
            ln, = ax.plot(taken, found, **{"label": name, **kw})
            if not shared:
                _chance(ax, [0, t.mean(), 1], [0, 1, 1], ln.get_color())
    if lift:
        _chance(ax, [0, 1], [1, 1])
    else:
        if shared:
            rate = curves[0][0].mean()          # the perfect model takes every positive first
            ax.plot([0, rate, 1], [0, 1, 1], color=plt.rcParams["text.color"], linestyle="--", linewidth=1,
                    marker="", alpha=0.6, label="perfect")
        _chance(ax, [0, 1], [0, 1])
    ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1))
    ax.set_xlim(0, 1)
    ax.set_xlabel("rows taken, highest score first")
    if lift:
        ax.set_ylim(bottom=0)
        ax.set_ylabel("lift")
        ax.legend(loc="upper right")
    else:
        ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1))
        ax.set_ylim(0, 1)
        ax.set_ylabel("positives found")
        ax.legend(loc="lower right")


@kind("gain", check=_check_scores)
def gain(ax: Axes, x: ArrayLike, y: ArrayLike, z: ArrayLike | None, flags: set[str], pos: Any = None,
         **kw: Any) -> None:
    """Cumulative gain: kx.plot(y_true, score, 'gain'), the share of positives found against the share of rows
    taken, highest scores first. The dotted diagonal is a random order, the dashed corner a perfect one.
    z = a second model's score; a 2-D score draws one curve per class, one-vs-rest. pos= names the positive label.
    kw: the curves (ax.plot)."""
    _ranked(ax, x, y, z, False, pos, **kw)


@kind("lift", check=_check_scores)
def lift(ax: Axes, x: ArrayLike, y: ArrayLike, z: ArrayLike | None, flags: set[str], pos: Any = None,
         **kw: Any) -> None:
    """Lift: kx.plot(y_true, score, 'lift'), the gain divided by a random order's, so how many times more positives
    the top rows hold than the same share picked at random; the dotted line at 1 is random.
    z = a second model's score; a 2-D score draws one curve per class, one-vs-rest. pos= names the positive label.
    kw: the curves (ax.plot)."""
    _ranked(ax, x, y, z, True, pos, **kw)


def _check_pva(y: ArrayLike, z: ArrayLike | None, flags: set[str]) -> None:
    if z is not None:
        raise ValueError("kind 'pva' compares actual (x) with predicted (y); it takes no z. "
                         "To colour by a third column, use 'resid'")


@kind("pva", check=_check_pva)
def pva(ax: Axes, x: ArrayLike, y: ArrayLike, z: None, flags: set[str], **kw: Any) -> None:
    """Predicted against actual: kx.plot(actual, predicted, 'pva'), with the dashed y = x line a perfect model lies
    on and R², RMSE and MAE in the corner. Over 5,000 points it draws hexagons (hexbin), so big test sets stay
    readable. kw: ax.scatter, or ax.hexbin over 5,000 points."""
    r2, rmse, mae = fit_errors(x, y)
    if np.size(x) > HEXBIN:
        hexbin(ax, x, y, None, {"diag"}, **kw)
    else:
        scatter(ax, x, y, None, {"diag"}, **kw)
    ax.text(0.03, 0.97, f"R² {r2:.3f}\nRMSE {rmse:.3g}\nMAE {mae:.3g}", transform=ax.transAxes, ha="left",
            va="top", bbox={"boxstyle": "round", "facecolor": ax.get_facecolor(), "edgecolor": "none",
                            "alpha": 0.85})
    xs, ys = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    lo, hi = min(np.nanmin(xs), np.nanmin(ys)), max(np.nanmax(xs), np.nanmax(ys))   # gaps skipped, as pandas
    pad = 0.03 * (hi - lo) or 1.0
    ax.set_xlim(lo - pad, hi + pad)             # one range on both axes: a square, also in a kx.grid panel
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_aspect("equal")
    ax.set_xlabel(label(x, "actual"))
    ax.set_ylabel(label(y, "predicted"))


@kind("resid", flags=COLOUR, check=_check_scatter)
def resid(ax: Axes, x: ArrayLike, y: ArrayLike, z: ArrayLike | None, flags: set[str], **kw: Any) -> None:
    """Residuals: kx.plot(actual, predicted, 'resid'), actual - predicted against predicted, with a line at 0.
    Above it the model guessed too low, below too high; a funnel means the error grows with the prediction.
    z colours the points as in scatter (a colorbar for numbers, a legend for categories), with nocb, sym and logc.
    kw: ax.scatter."""
    fit_errors(x, y)                            # same lengths, no NaN
    a, p = np.asarray(x, dtype=float).ravel(), np.asarray(y, dtype=float).ravel()
    scatter(ax, p, a - p, z, flags & set(COLOUR), **kw)
    ax.axhline(0, color=plt.rcParams["text.color"], linestyle="--", linewidth=1, alpha=0.6, zorder=1)
    ax.set_xlabel(label(y, "predicted"))
    ax.set_ylabel("residual (actual - predicted)")


def _check_top(top: object) -> None:
    if isinstance(top, bool) or not isinstance(top, (int, np.integer)) or top < 1:
        raise ValueError(f"top= is how many features to keep, a whole number from 1; got {top!r}")


@kind("imp", value_axis="x")
def imp(ax: Axes, x: ArrayLike, y: ArrayLike, z: ArrayLike | None, flags: set[str], top: int = 20,
        **kw: Any) -> None:
    """Feature importance: kx.plot(df, 'feature', 'importance', 'std', 'imp'), bars lying down with the largest on
    top and z as error bars. top= keeps the largest (20); the y label says how many were left out. kw: ax.barh."""
    _check_top(top)
    names = np.asarray(x, dtype=object).ravel()
    values = np.asarray(y, dtype=float).ravel()
    spread = None if z is None else np.asarray(z, dtype=float).ravel()
    if any(len(a) != len(names) for a in (values, *([spread] if spread is not None else []))):
        raise ValueError("feature names, importances and z need one value per feature")
    if not np.isfinite(values).all():
        raise ValueError("importance has NaN or inf values; drop those features first")
    order = np.argsort(-values, kind="stable")[:top]
    err = {} if spread is None else {"xerr": spread[order], "ecolor": plt.rcParams["text.color"], "capsize": 3}
    _bars(ax, names[order], [(label(y, "importance"), values[order])], set(), True, **{**err, **kw})
    ax.invert_yaxis()                           # largest on top
    left = len(names) - len(order)
    ax.set_ylabel(label(x, "feature") + (f", top {top} ({left} left out)" if left else ""))
    ax.set_xlabel(label(y, "importance") + (f" ± {label(z, 'z')}" if z is not None else ""))


HIGH = ("acc", "auc", "f1", "precision", "recall")    # metrics that are better high; the rest, like loss, low


@kind("loss", flags=("best",), table=True)
def loss(ax: Axes, x: Any, y: None, z: None, flags: set[str], **kw: Any) -> None:
    """Training curves: kx.plot(history, 'loss') with a DataFrame, a dict or a Keras History. The first metric is a
    solid line and its val_ pair a dashed one in the same colour, against an epoch column or the row number from 1.
    Other metrics have other scales: kx.plot(h[['accuracy', 'val_accuracy']], 'loss') draws them.
    best = a marker and a dashed line at the best validation epoch: lowest, or highest for acc, auc, f1,
    precision and recall. kw: the lines (ax.plot)."""
    x = wrap(x)
    epochs = x.get_column("epoch").to_numpy() if "epoch" in x.columns else np.arange(1, len(x) + 1)
    cols = [str(c) for c in x.columns if c != "epoch"]
    if not cols:
        raise ValueError("kind 'loss' needs at least one metric column besides 'epoch'")
    metric = next((c for c in cols if not c.startswith("val_")), cols[0])
    pair = [c for c in (metric, f"val_{metric}") if c in cols]
    for c in pair:
        style = {"linestyle": "--"} if c.startswith("val_") and c != metric else {}
        values = np.asarray(x.get_column(c).to_numpy(), dtype=float)
        ln, = ax.plot(epochs, values, **{"label": c, "color": "C0", **style, **kw})
    if "best" in flags:
        watch = pair[-1]                        # the validation curve when there is one
        values = np.asarray(x.get_column(watch).to_numpy(), dtype=float)
        high = any(h in watch.lower() for h in HIGH)
        i = int(np.nanargmax(values) if high else np.nanargmin(values))
        ax.plot(epochs[i], values[i], marker="o", color=ln.get_color(), zorder=3)
        _best(ax, epochs[i], f"best {watch} {values[i]:.3g} at epoch {epochs[i]}")
    ax.set_xlabel("epoch")
    ax.set_ylabel(metric.removeprefix("val_"))
    ax.legend()


LOW = ("loss", "error")


@kind("folds", flags=("sort", "ann", "paired"), table=True, value_axis="x")
def folds(ax: Axes, x: Any, y: None, z: None, flags: set[str], metric: str = "score", **kw: Any) -> None:
    """Cross-validation scores: kx.plot(scores, 'folds'), a table with a column per model and a row per fold, or
    a dict of arrays as cross_val_score gives them: kx.plot({'gbm': s1, 'rf': s2}, 'folds'). A 'fold' column names
    the folds and is not a model. A row per model, top to bottom, a dot per fold and a tick at the mean.
    metric= names the scores (the x label): higher is better unless it says loss or error.
    sort = the best mean on top, ann = the mean ± std at the right of each row, paired = a faint line joining each
    fold across the models, so a fold that is hard for every model shows as one line apart. kw: the dots (ax.plot)."""
    x = wrap(x)
    models = [c for c in x.columns if c != "fold"]
    text = [str(c) for c in models if not x.get_column(c).dtype.is_numeric()]
    if not models or text:
        raise ValueError(f"kind 'folds' takes a column of scores per model; {text or 'there is none'} "
                         "is not numbers")
    scores = np.column_stack([x.get_column(c).cast(nw.Float64).to_numpy() for c in models])
    if np.isnan(scores).any():
        gaps = [str(c) for c, col in zip(models, scores.T, strict=True) if np.isnan(col).any()]
        raise ValueError(f"kind 'folds' compares models on the same folds, and {gaps} miss some")
    names = x.get_column("fold").to_list() if "fold" in x.columns else list(range(1, len(x) + 1))
    mean, std = scores.mean(axis=0), scores.std(axis=0)
    order = np.arange(len(models))
    if "sort" in flags:
        low = any(w in metric.lower() for w in LOW)
        order = np.argsort(mean if low else -mean, kind="stable")
    scores, mean, std = scores[:, order], mean[order], std[order]
    # each fold a little above or below the row, the same in every row, so a fold's dots line up across models
    rows = np.arange(len(order)) + np.linspace(-0.15, 0.15, len(names))[:, None]
    ink = plt.rcParams["text.color"]
    if "paired" in flags:
        for k, name in enumerate(names):
            ax.plot(scores[k], rows[k], color=ink, alpha=0.3, linewidth=1, zorder=1, label=f"fold {name}")
    ax.plot(scores.ravel(), rows.ravel(), **{"linestyle": "", "marker": "o", "color": "C0", "zorder": 2, **kw})
    ax.vlines(mean, np.arange(len(order)) - 0.3, np.arange(len(order)) + 0.3, color=ink, linewidth=2, zorder=3)
    if "ann" in flags:
        for i, (m, sd) in enumerate(zip(mean, std, strict=True)):
            ax.annotate(f"{m:.3g} ± {sd:.2g}", (1, i), xycoords=("axes fraction", "data"), xytext=(4, 0),
                        textcoords="offset points", va="center", annotation_clip=False)
    ax.set_yticks(range(len(order)), [str(models[i]) for i in order])
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlabel(metric)


def _check_shap(y: Any, z: Any, flags: set[str]) -> None:
    if z is not None:
        raise ValueError("kind 'shap' takes the SHAP values and the feature values (or an Explanation); no z")


def _explained(x: Any, y: Any) -> tuple[np.ndarray, Any, list[str] | None]:
    """(values, data, names) from a shap.Explanation, read by its attributes so shap need not be imported, or
    from the arrays as given."""
    if not isinstance(x, np.ndarray) and hasattr(x, "values") and hasattr(x, "feature_names"):
        if y is not None:
            raise ValueError("kind 'shap' reads the feature values from the Explanation; give no y")
        names = None if x.feature_names is None else [str(n) for n in x.feature_names]
        return np.asarray(x.values, dtype=float), wrap(x.data), names
    return np.asarray(x, dtype=float), y, None


def _feature_values(data: Any, shape: tuple[int, ...]) -> tuple[np.ndarray, list[str] | None]:
    """data as a float matrix of shape (text columns as NaN) and its column names, if it has any."""
    if isinstance(data, nw.DataFrame):
        cols = [data.get_column(c) for c in data.columns]
        matrix = np.column_stack([c.cast(nw.Float64).to_numpy() if c.dtype.is_numeric()
                                  else np.full(len(c), np.nan) for c in cols]) if cols else np.empty((len(data), 0))
        names = [str(c) for c in data.columns]
    else:
        matrix, names = np.asarray(data, dtype=float), None
    if matrix.shape != shape:
        raise ValueError(f"the SHAP values are {shape} and the feature values {matrix.shape}: one SHAP value per "
                         "feature value, so the shapes must match")
    return matrix, names


def _swarm(v: np.ndarray, bins: int = 100) -> np.ndarray:
    """An offset up or down per point: v binned along x, the points of a bin stacked out from the middle
    (0, 1, -1, 2, -2, ...), scaled so the busiest bin fills the row (±0.4)."""
    lo, hi = v.min(), v.max()
    at = np.zeros(len(v), dtype=int) if hi == lo else np.round((v - lo) / (hi - lo) * bins).astype(int)
    order = np.argsort(at, kind="stable")
    # the rank of each point within its bin
    k = np.arange(len(v)) - np.searchsorted(at[order], at[order])
    off = np.empty(len(v))
    off[order] = np.where(k % 2, (k + 1) // 2, -(k // 2))
    top = np.abs(off).max()
    return off * 0.4 / top if top else off


@kind("shap", flags=("nocb",), needs_y=False, check=_check_shap, value_axis="x")
def shap(ax: Axes, x: Any, y: Any, z: None, flags: set[str], top: int = 20, **kw: Any) -> None:
    """SHAP summary (beeswarm): kx.plot(values, data, 'shap') with the SHAP values and the feature values, both
    (samples, features), or kx.plot(explanation, 'shap') for a shap.Explanation. A row per feature, the largest
    mean |SHAP| on top, a point per sample at its SHAP value, piled up and down where samples crowd. The colour is
    the feature value, from its 5th to its 95th percentile on the theme's colormap (text columns grey); without
    data the points are one colour. Names come from data's columns, .feature_names, or f0, f1, ...
    top= keeps the largest (20); the y label says how many were left out. nocb = no colorbar. kw: ax.scatter."""
    _check_top(top)
    values, data, names = _explained(x, y)
    if values.ndim == 3:
        raise ValueError(f"the SHAP values are 3-D {values.shape}, one slice per class; pick one class: "
                         "values[:, :, k]")
    if values.ndim != 2:
        raise ValueError(f"the SHAP values need a row per sample and a column per feature, got shape {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("the SHAP values have NaN or inf values; drop those rows first")
    matrix, columns = (None, None) if data is None else _feature_values(data, values.shape)
    names = columns or names or [f"f{j}" for j in range(values.shape[1])]
    order = np.argsort(-np.abs(values).mean(axis=0), kind="stable")[:top]
    cmap = plt.get_cmap(plt.rcParams["image.cmap"])
    for i, j in enumerate(order):
        v = values[:, j]
        rows = i + _swarm(v)
        if matrix is None:
            ax.scatter(v, rows, **{"s": 8, "color": "C0", "linewidths": 0, **kw})
            continue
        f = matrix[:, j]
        known = ~np.isnan(f)
        lo, hi = np.percentile(f[known], [5, 95]) if known.any() else (0, 0)
        if hi == lo and known.any():
            lo, hi = f[known].min(), f[known].max()
        scaled = np.clip((f - lo) / (hi - lo), 0, 1) if hi > lo else np.full(len(f), 0.5)
        ax.scatter(v[~known], rows[~known], s=8, color="0.6", linewidths=0)
        ax.scatter(v[known], rows[known], **{"s": 8, "c": scaled[known], "cmap": cmap, "vmin": 0, "vmax": 1,
                                             "linewidths": 0, **kw})
    ax.axvline(0, color=plt.rcParams["text.color"], linewidth=1, alpha=0.6, zorder=0)
    ax.set_yticks(range(len(order)), [names[j] for j in order])
    ax.set_ylim(len(order) - 0.5, -0.5)
    left = values.shape[1] - len(order)
    ax.set_ylabel("feature" + (f", top {top} ({left} left out)" if left else ""))
    ax.set_xlabel("SHAP value")
    if matrix is not None:
        bar = colorbar(ax, mpl.cm.ScalarMappable(mpl.colors.Normalize(0, 1), cmap), "feature value", flags)
        if bar is not None:
            bar.set_ticks([0, 1], labels=["low", "high"])


def _folds(a: ArrayLike, n: int, name: str) -> tuple[np.ndarray, np.ndarray | None]:
    """Mean and standard deviation across folds (columns) at each x, NaN folds left out. 1-D: the values, no std."""
    v = np.asarray(a, dtype=float)
    if v.ndim > 2 or v.shape[0] != n:
        raise ValueError(f"{name} has shape {v.shape} but x has {n} values; pass one row per x and one column "
                         "per fold, as scikit-learn's learning_curve and validation_curve return")
    if v.ndim == 1 or v.shape[1] == 1:
        return v.ravel(), None
    mean, std = np.full(n, np.nan), np.full(n, np.nan)
    some = ~np.isnan(v).all(axis=1)             # an x where every fold failed is a gap in the line
    mean[some], std[some] = np.nanmean(v[some], axis=1), np.nanstd(v[some], axis=1)
    return mean, std


def _cv(ax: Axes, x: ArrayLike, y: ArrayLike, z: ArrayLike | None, xlabel: str, **kw: Any) -> None:
    """lcurve and vcurve: the mean train (y) and validation (z) score per x, each with a ± 1 std band."""
    xs = np.asarray(x, dtype=float).ravel()
    for scores, name in ((y, "train"), (z, "validation")):
        if scores is None:
            continue
        mean, std = _folds(scores, len(xs), name)
        if std is None:                         # one fold: a line without a band
            ax.plot(xs, mean, **{"label": name, **kw})
        else:
            band(ax, xs, pd.Series(mean, name=name), std, set(), **kw)
            ax.collections[-1].set_label("_band")              # one legend entry per curve, not per band
    ax.set_xlabel(label(x, xlabel))
    ax.set_ylabel("score")
    ax.legend()


@kind("lcurve")
def lcurve(ax: Axes, x: ArrayLike, y: ArrayLike, z: ArrayLike | None, flags: set[str], **kw: Any) -> None:
    """Learning curve: kx.plot(sizes, train_scores, val_scores, 'lcurve'), the shapes scikit-learn's learning_curve
    returns: one row per training set size and one column per fold. The mean is a line and ± 1 standard deviation
    a band; a gap that stays wide means more data would help less than a simpler model. kw: the lines (ax.plot)."""
    _cv(ax, x, y, z, "training set size", **kw)


@kind("vcurve")
def vcurve(ax: Axes, x: ArrayLike, y: ArrayLike, z: ArrayLike | None, flags: set[str], **kw: Any) -> None:
    """Validation curve: kx.plot(param_range, train_scores, val_scores, 'vcurve-logx'), as lcurve with a
    hyperparameter on x, as scikit-learn's validation_curve returns. kw: the lines (ax.plot)."""
    _cv(ax, x, y, z, "parameter", **kw)


@kind("elbow", flags=("best",))
def elbow(ax: Axes, x: ArrayLike, y: ArrayLike, z: ArrayLike | None, flags: set[str], **kw: Any) -> None:
    """Choosing k: kx.plot(ks, inertia, 'elbow'), with z (such as the silhouette score) on a second y axis on the
    right. best = a dashed line at the knee, the point farthest from the line between the first and last points.
    kw: the inertia line (ax.plot)."""
    xs, ys = np.asarray(x, dtype=float).ravel(), np.asarray(y, dtype=float).ravel()
    if len(xs) != len(ys):
        raise ValueError(f"x has {len(xs)} values but y has {len(ys)}")
    order = np.argsort(xs, kind="stable")
    xs, ys = xs[order], ys[order]
    ln, = ax.plot(xs, ys, **{"marker": "o", "label": label(y, "inertia"), **kw})
    ax.set_xlabel(label(x, "k"))
    ax.set_ylabel(label(y, "inertia"), color=ln.get_color())
    lines, top = [ln], ax
    if z is not None:
        zs = np.asarray(z, dtype=float).ravel()
        if len(zs) != len(xs):
            raise ValueError(f"x has {len(xs)} values but z has {len(zs)}")
        top = ax.twinx()
        lines += top.plot(xs, zs[order], color="C1", marker="s", linestyle="--", label=label(z, "silhouette"))
        top.set_ylabel(label(z, "silhouette"), color="C1")
    if "best" in flags:
        i = knee(xs, ys)
        _best(ax, xs[i], f"knee at {label(x, 'k')} = {xs[i]:g}")
        lines.append(ax.lines[-1])
    if len(lines) > 1:                          # one legend for both axes, on the one drawn last
        top.legend(lines, [h.get_label() for h in lines])


GROUPS = 10                                     # embed: a numeric by= with up to this many values is groups


@kind("embed", flags=("ann", *COLOUR), needs_y=False, takes_by=True)
def embed(ax: Axes, x: ArrayLike, y: ArrayLike | None, z: ArrayLike | None, flags: set[str],
          by: ArrayLike | None = None, **kw: Any) -> None:
    """A 2-D embedding (PCA, t-SNE or UMAP output) as points coloured by label: kx.plot(xy, labels, 'embed') with
    xy an (n, 2) array, or kx.plot(df, 'x', 'y', 'embed', by='label'). Labels come from by=, else the argument
    after the coordinates. Groups get a colour each and a legend; ann = each group's name at its median instead.
    A numeric label with more than 10 values gets a colour scale (nocb, sym, logc). No ticks: an embedding's axes
    have no units; equal aspect: its distances do. kw: ax.scatter."""
    if np.ndim(x) == 2:
        points = np.asarray(x, dtype=float)
        if points.shape[1] != 2:
            raise ValueError(f"an embedding as one array is (n, 2); got shape {points.shape}")
        if z is not None:
            raise ValueError("with an (n, 2) array the labels come next (or by=); there is no z")
        xs, ys = points[:, 0], points[:, 1]
        names = [str(c) for c in x.columns] if isinstance(x, (pd.DataFrame, nw.DataFrame)) else ["dim 1", "dim 2"]
        groups = by if by is not None else y
    else:
        if y is None:
            raise ValueError("kind 'embed' needs both coordinates: x and y, or one (n, 2) array")
        xs, ys = np.asarray(x, dtype=float).ravel(), np.asarray(y, dtype=float).ravel()
        names = [label(x, "dim 1"), label(y, "dim 2")]
        groups = by if by is not None else z
    if groups is not None and np.size(groups) != len(xs):
        raise ValueError(f"there are {len(xs)} points but {np.size(groups)} labels")
    size = 0.5 * plt.rcParams["lines.markersize"] ** 2
    numeric = groups is not None and categories(groups) is None and len(pd.unique(np.asarray(groups))) > GROUPS
    if groups is None:
        ax.scatter(xs, ys, **{"s": size, **kw})
    elif numeric:
        sc = ax.scatter(xs, ys, **{"c": np.asarray(groups, dtype=float), "s": size,
                                   "norm": norm(np.asarray(groups, dtype=float), flags), **kw})
        colorbar(ax, sc, label(groups, "label"), flags)
    else:
        face = plt.rcParams["axes.facecolor"]
        for name, m in zip(*_levels(groups), strict=True):
            m = np.asarray(m)
            pts = ax.scatter(xs[m], ys[m], **{"s": size, "label": name, **kw})
            if "ann" in flags and m.any():     # the name where the group sits, readable over the points
                ax.text(np.median(xs[m]), np.median(ys[m]), name, ha="center", va="center", fontweight="bold",
                        color=pts.get_facecolor()[0], path_effects=[withStroke(linewidth=3, foreground=face)])
        if "ann" not in flags:
            _legend_right(ax, label(groups, "") or None)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel(names[0])
    ax.set_ylabel(names[1])
