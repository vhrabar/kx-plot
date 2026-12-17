"""Time-series kinds: one series of values over time. Given dates as x, a kind reads them itself (text dates are
parsed), so the date flag is not needed."""
from statistics import NormalDist
from typing import Any

import matplotlib as mpl
import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.ticker import MaxNLocator
from numpy.typing import ArrayLike

from .. import _stats
from .._frame import column, name, wrap
from .._spec import kind
from .._util import COLOUR, endlabels, norm, options, own_figure, same_length, split
from .basic import _mk

MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def _one_series(y: ArrayLike | None, z: ArrayLike | None, flags: set[str]) -> None:
    if z is not None:
        raise ValueError("this kind takes one series: kx.plot(values, kind), or kx.plot(dates, values, kind)")


def _numbers(v: ArrayLike, what: str, kind: str) -> np.ndarray:
    """v as floats, checked to be numbers with no gaps: a time-series kind cannot drop a value without shifting
    every value after it."""
    s = column(v)
    if not s.dtype.is_numeric():
        raise ValueError(f"{kind} needs numbers, and {what} holds {s.dtype}")
    # nulls first: a pandas Int64 with a gap holds pd.NA, not a float
    gaps = s.null_count()
    out = np.empty(0) if gaps else s.to_numpy().astype(float)
    gaps = gaps or int(np.count_nonzero(~np.isfinite(out)))
    if gaps:
        raise ValueError(f"{kind} needs evenly spaced values with no gaps, and {what} has {gaps}: fill them first")
    return out


def _parsed(x: ArrayLike, kind: str) -> nw.Series[Any]:
    """x as a Series, text parsed as dates, and Python dates (pandas holds them as objects, as .dt.date gives)
    read as dates."""
    s = column(x)
    pandas_objects = s.dtype == nw.Object and s.implementation.is_pandas_like()
    if s.dtype != nw.String and not pandas_objects:
        return s
    try:
        return wrap(pd.to_datetime(s.to_native())) if pandas_objects else s.str.to_datetime()
    except Exception as exc:
        raise ValueError(f"{kind} reads x as dates, and some of it is not a date: "
                         "parse x into dates first") from exc


def _dates(x: ArrayLike, kind: str) -> nw.Series[Any]:
    """x as a Series of dates: dates as they are, text and Python dates parsed."""
    s = _parsed(x, kind)
    if s.dtype not in (nw.Date, nw.Datetime):
        raise ValueError(f"{kind} needs dates as x, and x holds {s.dtype}")
    return s


def _dated(x: ArrayLike, y: ArrayLike, kind: str) -> tuple[nw.Series[Any], np.ndarray]:
    """x as dates and y as floats, only the rows with both: kinds that aggregate by date leave out a missing
    value, as a group-by does."""
    t = _dates(x, kind)
    s = column(y)
    if not s.dtype.is_numeric():
        raise ValueError(f"{kind} needs numbers as y, and y holds {s.dtype}")
    v = s.cast(nw.Float64).to_numpy()
    same_length(len(t), len(v), what="dates")
    keep = ~t.is_null().to_numpy() & np.isfinite(v)
    if not keep.any():
        raise ValueError(f"{kind} found no date with a value to draw")
    return t.filter(keep.tolist()), v[keep]


def _times(x: ArrayLike, kind: str) -> np.ndarray:
    """x as values that sort in time order: dates and numbers as they are, text parsed as dates. Checked to have
    no gaps and no time twice, since each time has one value."""
    s = _parsed(x, kind)
    if s.null_count():
        raise ValueError(f"{kind} needs a time for every value, and x has {s.null_count()} missing")
    t = s.to_numpy()
    if len(np.unique(t)) < len(t):
        raise ValueError(f"{kind} takes one value per time, and x repeats {len(t) - len(np.unique(t))}: "
                         "aggregate first, for example the mean per date")
    return t


def _in_time_order(x: ArrayLike, y: ArrayLike | None, kind: str) -> tuple[np.ndarray, Any]:
    """The values in time order and the name of the series they come from: x as it is, or y sorted by the times in
    x when both are given."""
    if y is None:
        return _numbers(x, "x", kind), name(x)
    values = _numbers(y, "y", kind)
    t = _times(x, kind)
    same_length(len(t), len(values), what="times")
    return values[np.argsort(t, kind="stable")], name(y)


def _lags(lags: Any, n: int) -> int:
    """lags=, or min(40, n // 2 - 1): checked to be a whole number from 1 to n - 1."""
    if lags is None:
        if n < 4:
            raise ValueError(f"acf needs at least 4 values, got {n}")
        return min(40, n // 2 - 1)
    if isinstance(lags, bool) or not isinstance(lags, (int, float, np.integer, np.floating)) \
            or not float(lags).is_integer() or not 1 <= lags < n:
        raise ValueError(f"lags= must be a whole number from 1 to {n - 1} (one less than the number of values), "
                         f"got {lags!r}")
    return int(lags)


@kind("acf", flags=("partial",), keywords=("lags",), needs_y=False, check=_one_series)
def acf(ax: Axes, x: ArrayLike, y: ArrayLike | None, z: None, flags: set[str], lags: int | None = None,
        **kw: Any) -> None:
    """Autocorrelation: how closely each value follows the value some steps before it, as a stem per lag from 1 up. The
    shaded band is where 95% of the stems of a series with no autocorrelation fall, so a stem outside it is unlikely
    to be chance; it is Bartlett's band, widening with the lag, as statsmodels draws it.
    kx.plot(values, 'acf'), or kx.plot(dates, values, 'acf') to sort the values by date first. The values must be evenly
    spaced, with no gaps. partial shows how many lags an autoregressive model needs.
    kw: the dots (ax.plot)."""
    values, series = _in_time_order(x, y, "acf")
    n = len(values)
    lags = _lags(lags, n)
    steps = np.arange(1, lags + 1)
    if "partial" in flags:
        r = _stats.pacf(values, lags)[1:]
        half = np.full(lags, NormalDist().inv_cdf(0.975) / np.sqrt(n))
    else:
        full = _stats.acf(values, lags)
        r, half = full[1:], _stats.bartlett(full, n)
    # a flat step of band per lag
    edges, top = np.arange(lags + 1) + 0.5, np.r_[half, half[-1]]
    ax.fill_between(edges, -top, top, step="post", color=mpl.rcParams["grid.color"], alpha=0.6, linewidth=0,
                    zorder=0)
    ax.axhline(0, color=mpl.rcParams["text.color"], linewidth=0.8, alpha=0.6, zorder=1)
    dots, = ax.plot(steps, r, **options({"linestyle": "", "marker": "o", "color": "C0", "zorder": 3,
                                         "label": "y" if series is None else str(series), **kw}))
    ax.vlines(steps, 0, r, color=dots.get_color(), linewidth=1.5, zorder=2)
    ax.set_xlim(0, lags + 1)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("lag")
    what = "partial autocorrelation" if "partial" in flags else "autocorrelation"
    ax.set_ylabel(what if series is None else f"{what} of {series}")


@kind("season", flags=("week", "sum", "mk", "endlab"), check=_one_series)
def season(ax: Axes, x: ArrayLike, y: ArrayLike, z: None, flags: set[str], **kw: Any) -> None:
    """One line per year across the months, Jan to Dec, at the mean of that year's values in each month: the years side
    by side at the same time of year. kx.plot(dates, values, 'season'). Missing values are left out, and a month with
    none leaves a gap, so a year that starts mid-way draws only its months. kw: ax.plot."""
    t, v = _dated(x, y, "season")
    names = WEEKDAYS if "week" in flags else MONTHS
    years = t.dt.year().to_numpy().astype(int)
    slots = (t.dt.weekday() if "week" in flags else t.dt.month()).to_numpy().astype(int) - 1
    steps = np.arange(1, len(names) + 1)
    for year in np.unique(years):
        here = years == year
        total = np.bincount(slots[here], weights=v[here], minlength=len(names))
        count = np.bincount(slots[here], minlength=len(names))
        with np.errstate(invalid="ignore", divide="ignore"):
            out = np.where(count > 0, total if "sum" in flags else total / count, np.nan)
        ax.plot(steps, out, **options({"label": str(year), **_mk(flags), **kw}))
    ax.set_xticks(steps, names)
    ax.set_xlabel("weekday" if "week" in flags else "month")
    what = "total" if "sum" in flags else "mean"
    series = name(y)
    ax.set_ylabel(what if series is None else f"{what} {series}")
    if "endlab" in flags:
        endlabels(ax)
    else:
        ax.legend(title="year")


# calendar: inches a day, in a figure of its own
CELL = 0.2
# and for the names of the months over a year
MONTH_ROW = 0.4


def _days(t: nw.Series[Any]) -> np.ndarray:
    """Each date's day as datetime64[D], from its year, month and day: a time-zoned date stays on its own day."""
    year, month, day = (getattr(t.dt, part)().to_numpy().astype(int) for part in ("year", "month", "day"))
    months = (year - 1970).astype("datetime64[Y]").astype("datetime64[M]") + (month - 1).astype("timedelta64[M]")
    return months.astype("datetime64[D]") + (day - 1).astype("timedelta64[D]")


def _weekday(days: np.ndarray) -> np.ndarray:
    """Monday 0 to Sunday 6 (1970-01-01 was a Thursday)."""
    return (days.astype(int) + 3) % 7


def _year_grid(year: int) -> tuple[np.datetime64, int, int]:
    """A year's 1 January, the row it falls on (its weekday) and the number of days."""
    first = np.datetime64(year - 1970, "Y").astype("datetime64[D]")
    after = np.datetime64(year - 1969, "Y").astype("datetime64[D]")
    return first, int(_weekday(first)), int((after - first).astype(int))


def _place(days: np.ndarray, first: np.datetime64, start: int) -> tuple[np.ndarray, np.ndarray]:
    """The row (weekday) and column (week) of each day in its year's grid, week 0 holding 1 January."""
    return _weekday(days), ((days - first).astype(int) + start) // 7


def _month_borders(ax: Axes, first: np.datetime64, start: int) -> list[float]:
    """A thin line between each month and the next, stepping where a week holds both, and the centre column of
    each month for its name."""
    months = first.astype("datetime64[M]") + np.arange(13).astype("timedelta64[M]")
    firsts = months.astype("datetime64[D]")
    rows, cols = _place(firsts, first, start)
    line = {"color": mpl.rcParams["text.color"], "linewidth": 0.8, "alpha": 0.6, "zorder": 3,
            "solid_capstyle": "butt"}
    for r, c in zip(rows[1:12], cols[1:12], strict=True):
        if r == 0:
            ax.plot([c - 0.5, c - 0.5], [-0.5, 6.5], **line)
        else:
            ax.plot([c + 0.5, c + 0.5, c - 0.5, c - 0.5], [-0.5, r - 0.5, r - 0.5, 6.5], **line)
    lasts = _place(firsts[1:] - np.timedelta64(1, "D"), first, start)[1]
    return [(a + b) / 2 for a, b in zip(cols[:12], lasts, strict=True)]


def _heights(ax: Axes, weeks: int, years: int, bar: bool) -> list[float] | None:
    """The heights of the years, and of what a tall cell of a bigger figure has left under them, so that they sit
    together at its top. None in a figure of its own, which is sized to them, and in a low cell."""
    fig = ax.figure
    if len(fig.axes) == 1:
        return None
    engine = fig.get_layout_engine()
    if engine is not None:
        engine.execute(fig.figure)
    box = ax.get_window_extent()
    width, height = box.width / fig.dpi, box.height / fig.dpi
    # days are square, and a colorbar takes about a tenth of the width
    year = 7 * width * (0.9 if bar else 1) / weeks
    spare = height - years * (year + MONTH_ROW)
    if spare <= 0:
        return None
    # a constrained layout makes the room for the names of the months itself
    row = year if isinstance(engine, ConstrainedLayoutEngine) else year + MONTH_ROW
    return [row] * years + [spare]


@kind("calendar", flags=("sum", *COLOUR), check=_one_series, panels=True)
def calendar(ax: Axes, x: ArrayLike, y: ArrayLike, z: None, flags: set[str], **kw: Any) -> np.ndarray:
    """A heat map of days, one panel per year: a column per week, Mon to Sun down it, each day coloured by its value.
    kx.plot(dates, values, 'calendar'). Days of the year with no value are grey, so a gap shows; many values on one
    day are averaged. The years share one colour scale and one colorbar, and thin lines mark the months. Returns a
    panel per year. kw: ax.imshow."""
    t, v = _dated(x, y, "calendar")
    days, where = np.unique(_days(t), return_inverse=True)
    total, count = np.bincount(where, weights=v), np.bincount(where)
    values = total if "sum" in flags else total / count
    scale = norm(values, flags) or mpl.colors.Normalize()
    # one scale for every year
    scale.autoscale_None(values)
    years = np.unique(days.astype("datetime64[Y]").astype(int) + 1970)
    grids = [_year_grid(int(year)) for year in years]
    weeks = max((n - 1 + start) // 7 + 1 for _, start, n in grids)
    heights = _heights(ax, weeks, len(years), "nocb" not in flags)
    # sized to the days
    own_figure(ax, weeks * CELL + 2.2, len(years) * (7 * CELL + 0.6) + 0.3)
    if heights:
        axs = split(ax, len(heights), 1, hspace=0, height_ratios=heights)
        axs[-1].remove()
        axs = axs[:-1]
        for a in axs:
            a.set_anchor("S")
    else:
        axs = split(ax, len(years), 1, hspace=0.15)
    blank = mpl.colors.ListedColormap([mpl.rcParams["grid.color"]])
    for a, year, (first, start, n) in zip(axs, years, grids, strict=True):
        image, background = np.full((7, weeks), np.nan), np.full((7, weeks), np.nan)
        background[_place(first + np.arange(n).astype("timedelta64[D]"), first, start)] = 1
        here = (days >= first) & (days < first + np.timedelta64(n, "D"))
        image[_place(days[here], first, start)] = values[here]
        a.imshow(background, cmap=blank, alpha=0.5, interpolation="nearest", zorder=0)
        a.imshow(image, **options({"norm": scale, "interpolation": "nearest", "zorder": 1, **kw}))
        centres = _month_borders(a, first, start)
        a.set_xticks(centres, MONTHS)
        a.xaxis.tick_top()
        # every other day: seven labels overlap in a small cell
        a.set_yticks(range(0, 7, 2), WEEKDAYS[::2], fontsize="small")
        a.tick_params(length=0)
        a.set_ylabel(str(year))
        for spine in a.spines.values():
            spine.set_visible(False)
        a.set_xlim(-0.5, weeks - 0.5)
        a.set_ylim(6.5, -0.5)
    if "nocb" not in flags:
        series = name(y)
        what = "total" if "sum" in flags else None
        text = " ".join(str(w) for w in (what, series) if w is not None)
        axs[0].figure.colorbar(axs[-1].images[-1], ax=list(axs), label=text, shrink=min(1.0, 0.5 + 0.25 * len(axs)))
    return axs
