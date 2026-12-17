"""First-look kinds: how a feature goes with a target, and two columns with their spreads."""
from itertools import pairwise
from typing import Any

import matplotlib as mpl
import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from numpy.typing import ArrayLike

from .. import _stats
from .._frame import column
from .._metrics import binary
from .._spec import kind
from .._util import COLOUR, categories, label, options, same_length, split, thin_labels, whole
from .basic import _check_scatter, _levels, scatter
from .dist import _finite


def _bins(x: ArrayLike, bins: int) -> tuple[list[str], list[np.ndarray], np.ndarray | None, bool]:
    """The bins of a feature: their labels, a row mask each, the quantile edges (None for a bin per value) and
    whether x is numeric (bins in order). A numeric x with more values than bins in quantile bins, about as many
    rows each, merged where edges repeat; any other x a bin per value, as count has them. Missing values are a last
    'NaN' bin."""
    s = column(x)
    numeric = s.dtype.is_numeric()
    if numeric:
        v = s.cast(nw.Float64).to_numpy()
        present = ~np.isnan(v)
        if len(np.unique(v[present])) > bins:
            edges = np.unique(np.quantile(v[present], np.linspace(0, 1, bins + 1)))
            # the right edge of the last bin is in it
            which = np.clip(np.searchsorted(edges, v, side="right") - 1, 0, len(edges) - 2)
            names = [f"{a:.3g} to {b:.3g}" for a, b in pairwise(edges)]
            masks = [present & (which == i) for i in range(len(names))]
            if not present.all():
                names, masks = [*names, "NaN"], [*masks, ~present]
            return names, masks, edges, True
    names, masks = _levels(x)
    return names, masks, None, numeric


def _outcome(y: ArrayLike, pos: Any = None) -> tuple[np.ndarray, np.ndarray, Any]:
    """The target as floats, which rows have one, and its positive label: y with two labels, or any y with pos, as
    0/1 (pos is positive, else 1/True, else the later label in sorted order, as the binary metrics read it), numbers
    as they are with None."""
    s = column(y)
    values = s.to_numpy()
    has = ~np.asarray(pd.isna(values), dtype=bool)
    labels = pd.unique(values[has])
    if s.dtype == nw.Boolean or len(labels) <= 2 or pos is not None:
        if len(labels) < 2:
            raise ValueError(f"target needs two outcomes in y, and y has {len(labels)}")
        t = np.zeros(len(values))
        t[has] = binary(values[has], pos)
        return t, has, values[has][t[has] == 1][0]
    if not s.dtype.is_numeric():
        raise ValueError(f"target needs y with two labels or numbers, and y has {len(labels)} labels")
    return s.cast(nw.Float64).to_numpy(), has, None


def _edge_tiers(edges: int, ticks: int) -> list[list[int]]:
    """The order in which the labels of the bin edges give way when they are crowded: every other one first, then
    every other one of the rest. The 'NaN' after them stays, and the last edge, next to it, stands for itself."""
    tiers = [[i] for i in range(edges, ticks)]
    rest = list(range(edges))
    odd: list[list[int]] = []
    while len(rest) > 1:
        odd.append(rest[1::2])
        rest = rest[::2]
    for tier in (rest, *reversed(odd)):
        last = [i for i in tier if i == edges - 1]
        tiers += [t for t in ([i for i in tier if i != edges - 1], last) if t]
    return tiers


def _check_target(y: ArrayLike, z: ArrayLike | None, flags: set[str]) -> None:
    if z is not None:
        raise ValueError("kind 'target' takes a feature (x) and a target (y), no z")


@kind("target",
      flags={"ann": "the rate over each dot", "sort": "the bins by rate, highest first (a categorical x only)"},
      keywords={"bins": "how many quantile bins a numeric x with more values than that is cut into", "n_boot": None,
                "seed": None, "pos": None}, check=_check_target)
def target(ax: Axes, x: ArrayLike, y: ArrayLike, z: None, flags: set[str], bins: int = 10, n_boot: int = 1000,
           seed: int = 0, pos: Any = None, **kw: Any) -> None:
    """How a target (y) changes across a feature (x): the share of positives in each bin of x as a dot with its Wilson
    95% interval, and a dashed line at the overall share. Light bars behind, on the right axis, count the rows in
    each bin, so a wild rate from a few rows reads as a few rows. kx.plot(df, 'age', 'survived', 'target').
    A numeric x with many values is cut at its quantiles, about as many rows a bin, and those dots are joined; any other
    x has a bin per value. Missing x is a last 'NaN' bin; rows with no y are left out.
    y has two labels, or any with pos=, which is then positive and the rest not. A numeric y with more values: the mean
    in each bin with a bootstrap 95% interval. kw: ax.errorbar."""
    same_length(np.size(x), np.size(y))
    whole(bins, "bins", "how many quantile bins to cut a numeric x into")
    names, masks, edges, numeric = _bins(x, bins)
    if "sort" in flags and numeric:
        raise ValueError("flag 'sort' orders categories by their rate; the bins of a numeric x keep their order")
    t, has, positive = _outcome(y, pos)
    rows = [m & has for m in masks]
    n = np.array([r.sum() for r in rows])
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = np.array([t[r].sum() for r in rows]) / n
    if positive is None:
        lo, hi = _stats.intervals([t[r] for r in rows], n_boot, seed)
    else:
        lo, hi = _stats.wilson(rate * n, n)
    order = np.argsort(-rate, kind="stable") if "sort" in flags else np.arange(len(names))
    names, n, rate, lo, hi = np.asarray(names)[order], n[order], rate[order], lo[order], hi[order]
    pos = np.arange(len(names), dtype=float)
    if edges is not None and len(pos) == len(edges):
        pos[-1] += 0.5
    # the counts on a twin axes, drawn under the rates; their bars fill the lower third
    counts = ax.twinx()
    counts.bar(pos, n, color=mpl.rcParams["grid.color"], alpha=0.6, width=0.8)
    counts.set_ylim(0, 3 * max(n.max(), 1))
    counts.set_ylabel("rows")
    counts.grid(False)
    ax.set_zorder(counts.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.axhline(t[has].mean(), color=mpl.rcParams["text.color"], linestyle="--", linewidth=1, alpha=0.6,
               label="overall")
    # round-off puts a bound a hair past the rate at 0 or 1; errorbar refuses a negative length
    err = np.clip([rate - lo, hi - rate], 0, None)
    dots = ax.errorbar(pos, rate, yerr=err, **options({"fmt": "o", "color": "C0", "capsize": 3, "zorder": 3, **kw}))
    if numeric and len(pos) > 1:
        joined = names != "NaN"
        ax.plot(pos[joined], rate[joined], color=dots.lines[0].get_color(), zorder=2)
    fmt = "{:.3g}" if positive is None else "{:.0%}"
    if "ann" in flags:
        for p, r, top in zip(pos, rate, hi, strict=True):
            if np.isfinite(r):
                ax.annotate(fmt.format(r), (p, top), xytext=(0, 3), textcoords="offset points", ha="center",
                            va="bottom", fontsize="small")
    if edges is None:
        ax.set_xticks(pos, names)
    else:
        ticks = [*(np.arange(len(edges)) - 0.5), *pos[len(edges) - 1:]]
        ax.set_xticks(ticks, [f"{e:.3g}" for e in edges] + ["NaN"] * (len(pos) - len(edges) + 1))
        thin_labels(ax, _edge_tiers(len(edges), len(ticks)))
    ax.set_xlabel(label(x, "x"))
    what = label(y, "y")
    if positive is None:
        ax.set_ylabel(f"mean {what}")
    else:
        ax.set_ylabel(f"rate of {what}" if positive in (1, True) else f"rate of {what} = {positive}")
        ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1))


def _margin(ax: Axes, values: np.ndarray, edges: np.ndarray, side: str, **kw: Any) -> None:
    """A histogram along a margin of joint: above the scatter (side 'x') or beside it ('y'), with no axis of its
    own but the one it shares with the scatter."""
    ax.hist(_finite(values), bins=edges.tolist(), orientation="vertical" if side == "x" else "horizontal", **kw)
    if side == "x":
        ax.tick_params(labelbottom=False)
        ax.set_yticks([])
    else:
        ax.tick_params(labelleft=False)
        ax.set_xticks([])
    for spine in ("top", "right", "left" if side == "x" else "bottom"):
        ax.spines[spine].set_visible(False)


@kind("joint", flags=("diag", "fit", *COLOUR), keywords={"bins": "how many bins each margin has"}, check=_check_scatter,
      panels=True)
def joint(ax: Axes, x: ArrayLike, y: ArrayLike, z: ArrayLike | None, flags: set[str], bins: int = 30,
          **kw: Any) -> np.ndarray:
    """scatter with how x and y are spread along its margins: a histogram of x above, of y to the right.
    kx.plot(df, 'age', 'fare', 'sex', spec='joint'). z colours the points as in scatter; a categorical z also splits the
    margins, a step histogram per group in its colour. Returns the panels: scatter, top margin, right margin. kw:
    ax.scatter."""
    top, corner, main, right = split(ax, 2, 2, width_ratios=[4, 1], height_ratios=[1, 4], wspace=0.05,
                                     hspace=0.05)
    top.sharex(main)
    right.sharey(main)
    numeric_z = z is not None and categories(z) is None
    # a numeric z's colorbar goes in the corner, so the scatter stays as wide as the top margin
    scatter(main, x, y, z, flags | {"nocb"} if numeric_z else flags, **kw)
    main.set_xlabel(label(x, ""))
    main.set_ylabel(label(y, ""))
    xs, ys = np.asarray(x, dtype=float).ravel(), np.asarray(y, dtype=float).ravel()
    xedges = np.histogram_bin_edges(_finite(xs), bins)
    yedges = np.histogram_bin_edges(_finite(ys), bins)
    cats = None if z is None else categories(z)
    if cats is None:
        bar = {"color": "C0" if z is None else mpl.rcParams["text.color"], "alpha": 0.6}
        _margin(top, xs, xedges, "x", **bar)
        _margin(right, ys, yedges, "y", **bar)
    else:
        zs = np.asarray(z, dtype=object).ravel()
        for c, points in zip(cats, main.collections, strict=True):
            m = zs == c
            if m.any():
                step = {"histtype": "step", "color": points.get_facecolor()[0], "linewidth": 1.5}
                _margin(top, xs[m], xedges, "x", **step)
                _margin(right, ys[m], yedges, "y", **step)
    if numeric_z and "nocb" not in flags:
        corner.set_axis_off()
        cax = corner.inset_axes([0.1, 0.1, 0.12, 0.8])
        main.figure.colorbar(main.collections[0], cax=cax, label=label(z, "z"))
    else:
        corner.remove()
    return np.array([main, top, right])
