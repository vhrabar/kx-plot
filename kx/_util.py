"""Small helpers shared by the kinds."""
from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

import matplotlib as mpl
import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.axis import Axis
from matplotlib.cm import ScalarMappable
from matplotlib.colorbar import Colorbar
from matplotlib.figure import Figure
from matplotlib.typing import ColorType
from numpy.typing import ArrayLike

from ._frame import column, name
from .typing import AxesArray

# flags for numeric values on a colour scale
COLOUR = ("nocb", "sym", "logc")


def label(arr: ArrayLike, default: str) -> str:
    """A Series' name (any backend) as the label when it has one, else default."""
    found = name(arr)
    return str(found) if found is not None else default


def categories(z: ArrayLike) -> list[Any] | None:
    """Category values of z if it is text, bool, dates or categorical (a pandas categorical's, a polars Enum's or
    Categorical's order); None if z holds numbers or durations."""
    s = column(z)
    if isinstance(s.dtype, nw.Enum):
        return list(s.dtype.categories)
    if s.dtype == nw.Categorical:
        return s.cat.get_categories().to_list()
    if s.dtype.is_numeric() or s.dtype == nw.Duration:
        return None
    return sorted(s.drop_nulls().unique().to_list(), key=str)


def options(kw: dict[str, Any]) -> dict[str, Any]:
    """Keywords for a matplotlib call, kx's defaults with the caller's over them:
    ax.plot(x, **options({"lw": 2, **kw})). It returns kw as it is; the type is the point, since a checker cannot
    match a dict of mixed values with matplotlib's parameters."""
    return kw


def same_length(n: int, m: int, a: str = "x", b: str = "y", what: str = "values") -> None:
    """An error when a has n of what and b has m values, and the two belong together row by row."""
    if n != m:
        raise ValueError(f"{a} has {n} {what} but {b} has {m}" + ("" if what == "values" else " values"))


def one_each(n: int, things: str, m: int, what: str) -> None:
    """An error when n things (images, points) come with m of what (labels, masks), not one each."""
    if n != m:
        raise ValueError(f"there are {n} {things} but {m} {what}")


def whole(value: object, name: str, what: str) -> None:
    """An error when a keyword that counts something is not a whole number from 1."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name}= is {what}, a whole number from 1; got {value!r}")


def cycle_colours() -> list[str]:
    """The colours of the theme's or the palette's cycle."""
    return mpl.rcParams["axes.prop_cycle"].by_key()["color"]


def dot_size(scale: float = 0.5) -> float:
    """The area ax.scatter takes as s=, from the theme's marker size."""
    return scale * mpl.rcParams["lines.markersize"] ** 2


def ink(rgba: ColorType) -> str:
    """Black on a light colour, white on a dark one (relative luminance), for text on a cell or a slice."""
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in mpl.colors.to_rgba(rgba)[:3])
    return "black" if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.18 else "white"


def norm(values: ArrayLike, flags: set[str]) -> mpl.colors.Normalize | None:
    """sym = limits ±max|z| so 0 sits mid-colormap, logc = log colour scale. None = matplotlib's linear default."""
    v = np.asarray(values, dtype=float)
    if "sym" in flags:
        top = np.nanmax(np.abs(v))
        return mpl.colors.Normalize(-top, top)
    if "logc" in flags:
        if np.nanmin(v) <= 0:
            raise ValueError("flag 'logc' needs z > 0; use 'sym' for values around 0")
        return mpl.colors.LogNorm()
    return None


def colorbar(ax: Axes, mappable: ScalarMappable, label: str, flags: set[str]) -> Colorbar | None:
    """A colorbar for mappable next to ax, unless nocb."""
    return None if "nocb" in flags else ax.figure.colorbar(mappable, ax=ax, label=label)


def diagonal(ax: Axes, x: ArrayLike, y: ArrayLike, flags: set[str]) -> None:
    """diag: a dashed y = x line across the range x and y share, from the lower minimum to the higher maximum."""
    xs, ys = np.asarray(x, dtype=float).ravel(), np.asarray(y, dtype=float).ravel()
    lo = min(np.nanmin(xs), np.nanmin(ys))
    hi = max(np.nanmax(xs), np.nanmax(ys))
    logs = flags & {"logx", "logy", "logxy"}
    # enough points to follow y = x on any scale
    ends = np.geomspace(lo, hi, 100) if logs and lo > 0 else np.linspace(lo, hi, 100)
    ax.plot(ends, ends, color=mpl.rcParams["text.color"], linestyle="--", linewidth=1, marker="", alpha=0.6,
            zorder=3)


MAX_TICKS = 1000


def name_ticks(axis: Axis, labels: Sequence[Any] | np.ndarray | pd.Index) -> None:
    """A tick and label per category at 0, 1, ...; past MAX_TICKS, where labels are an unreadable smear that takes
    matplotlib minutes, about 50 of them evenly spaced."""
    at = range(0, len(labels), 1 if len(labels) <= MAX_TICKS else -(-len(labels) // 50))
    axis.set_ticks(at, [str(labels[i]) for i in at])


def own_figure(ax: Axes, width: float | None = None, height: float | None = None) -> None:
    """A figure with no axes but ax gets this size in inches, if given, and a constrained layout unless it has one.
    A cell of a bigger figure leaves that figure as it is, and so does a subfigure."""
    fig = ax.figure
    if not isinstance(fig, Figure) or len(fig.axes) != 1:
        return
    if width is not None and height is not None:
        fig.set_size_inches(width, height)
    if fig.get_layout_engine() is None:
        fig.set_layout_engine("constrained")


def split(ax: Axes, rows: int, cols: int, projection: str | None = None, **kw: Any) -> AxesArray:
    """ax's area as rows x cols new axes, flat and row by row; ax itself is removed. The panels stay inside ax's
    cell, so a kind with several panels works in a kx.grid panel too. kw: subgridspec (wspace=, width_ratios=)."""
    spec = ax.get_subplotspec()
    if spec is None:
        raise TypeError("a kind with several panels needs axes from plt.subplots or kx.grid, not fig.add_axes")
    fig = ax.figure
    ax.remove()
    cells = spec.subgridspec(rows, cols, **kw)
    return np.array([fig.add_subplot(cells[r, c], projection=projection) for r in range(rows) for c in range(cols)])


ENDLAB_GAP = 1.2
ENDLAB_PAD = 6


class _BeforeDraw(mpl.artist.Artist):
    """Draws nothing; drawn before the rest of its axes (lowest zorder), it calls place(), which arranges labels for
    the final limits, scales and size, only known at draw time."""

    def __init__(self, place: Callable[[], None]) -> None:
        super().__init__()
        self.place = place
        self.set_in_layout(False)
        self.set_zorder(-np.inf)

    def draw(self, renderer: Any) -> None:
        self.place()


def _reach(text: mpl.text.Text) -> tuple[float, float]:
    """The stretch of the x axis, in pixels, that a tick label needs for itself, with a little air."""
    box = text.get_window_extent()
    size = float(text.get_fontsize()) * text.figure.dpi / 72
    turn = abs(np.sin(np.radians(text.get_rotation())))
    if turn > 0.1:
        # turned labels run side by side: what counts is the distance between their lines
        middle = (box.x0 + box.x1) / 2
        return middle - 0.6 * size / turn, middle + 0.6 * size / turn
    return box.x0 - 0.2 * size, box.x1 + 0.2 * size


def _thin(ax: Axes, tiers: list[list[int]], hidden: list[mpl.text.Text]) -> None:
    if not ax.xaxis.get_tick_params().get("labelbottom", True):
        # turned off since, for a shared axis
        hidden.clear()
        return
    for text in hidden:
        text.set_visible(True)
    hidden.clear()
    # puts every tick in its place; it leaves out the labels that are not visible
    labels = ax.get_xticklabels()
    if len(labels) != sum(map(len, tiers)):
        # other ticks than the kind set
        return
    taken: list[tuple[float, float]] = []
    for tier in tiers:
        spans = [_reach(labels[i]) for i in tier]
        if any(a < right and left < b for k, (a, b) in enumerate(spans) for left, right in [*taken, *spans[:k]]):
            hidden += [labels[i] for i in tier]
        else:
            taken += spans
    for text in hidden:
        text.set_visible(False)


def thin_labels(ax: Axes, tiers: list[list[int]]) -> None:
    """Hide x tick labels that would overlap, at each draw. tiers: the positions of all the labels, the most
    important first; a tier shows when all of it fits beside the tiers already shown."""
    ax.add_artist(_BeforeDraw(partial(_thin, ax, tiers, [])))


def spread(labels: list[mpl.text.Annotation]) -> None:
    """Each label's vertical offset from its line's end, so labels are at least ENDLAB_GAP label heights apart:
    overlapping labels merge into a block centred on where their lines end, until no blocks overlap."""
    if not labels:
        return
    ax = labels[0].axes
    if ax is None:
        return
    to_pt = 72 / ax.figure.dpi
    # in points, where each line ends; y alone, x may be a category
    ends = np.array([ax.transData.transform((ax.viewLim.x0, float(a.xy[1])))[1] * to_pt
                     for a in labels])
    gap = ENDLAB_GAP * max(float(a.get_fontsize()) for a in labels)
    # bottom to top
    blocks = [[i] for i in np.argsort(ends, kind="stable")]

    def place(block: list[int]) -> np.ndarray:
        return ends[block].mean() + gap * (np.arange(len(block)) - (len(block) - 1) / 2)

    # a merge can make the new block reach its neighbours, so start over; there are only a few labels
    merged = True
    while merged:
        merged = False
        for k in range(len(blocks) - 1):
            if place(blocks[k])[-1] + gap > place(blocks[k + 1])[0]:
                blocks[k:k + 2] = [blocks[k] + blocks[k + 1]]
                merged = True
                break
    for block in blocks:
        for i, at in zip(block, place(block), strict=True):
            labels[i].xyann = (ENDLAB_PAD, at - ends[i])


def endlabels(ax: Axes) -> list[mpl.text.Annotation]:
    """endlab: each labelled line's name at its last finite point, in its colour, instead of a legend."""
    labels = []
    for ln in ax.lines:
        name = str(ln.get_label())
        ys = np.asarray(ln.get_ydata(), dtype=float)
        keep = np.flatnonzero(np.isfinite(ys))
        if name.startswith("_") or not len(keep):
            continue
        xy = (np.asarray(ln.get_xdata())[keep[-1]], ys[keep[-1]])
        labels.append(ax.annotate(name, xy, xytext=(ENDLAB_PAD, 0), textcoords="offset points", ha="left",
                                  va="center", color=ln.get_color(), annotation_clip=False))
    if (legend := ax.get_legend()) is not None:
        legend.remove()
    # once now, so that a layout measured before the first draw sees them spaced; _BeforeDraw repeats it at each draw
    spread(labels)
    ax.add_artist(_BeforeDraw(partial(spread, labels)))
    return labels
