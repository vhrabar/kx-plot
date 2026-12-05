"""Time-series kinds: one series of values over time. Given dates as x, a kind reads them itself (text dates are
parsed), so the date flag is not needed."""
from statistics import NormalDist
from typing import Any

import matplotlib as mpl
import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator
from numpy.typing import ArrayLike

from .. import _stats
from .._frame import column, name, wrap
from .._spec import kind
from .._util import endlabels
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
    gaps = s.null_count()                       # first: a pandas Int64 with a gap holds pd.NA, not a float
    if not gaps:
        out = s.to_numpy().astype(float)
        gaps = int(np.count_nonzero(~np.isfinite(out)))
    if gaps:
        raise ValueError(f"{kind} needs evenly spaced values with no gaps, and {what} has {gaps}: fill them first")
    return out


def _parsed(x: ArrayLike, kind: str) -> nw.Series:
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


def _dates(x: ArrayLike, kind: str) -> nw.Series:
    """x as a Series of dates: dates as they are, text and Python dates parsed."""
    s = _parsed(x, kind)
    if s.dtype not in (nw.Date, nw.Datetime):
        raise ValueError(f"{kind} needs dates as x, and x holds {s.dtype}")
    return s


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
    if len(t) != len(values):
        raise ValueError(f"x has {len(t)} times but y has {len(values)} values")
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


@kind("acf", flags=("partial",), needs_y=False, check=_one_series)
def acf(ax: Axes, x: ArrayLike, y: ArrayLike | None, z: None, flags: set[str], lags: int | None = None,
        **kw: Any) -> None:
    """Autocorrelation: how closely each value follows the value lags steps before it, as a stem per lag from 1 to
    lags= (min(40, n // 2 - 1)). The shaded band is where 95% of the stems of a series with no autocorrelation
    fall, so a stem outside it is unlikely to be chance; it is Bartlett's band, widening with the lag, as
    statsmodels draws it. kx.plot(values, 'acf'), or kx.plot(dates, values, 'acf') to sort the values by date
    first. The values must be evenly spaced, with no gaps.
    partial = the partial autocorrelation (Durbin-Levinson), each lag with the shorter lags taken out, which shows
    how many lags an autoregressive model needs; its band is a flat ±1.96 / √n. kw: the dots (ax.plot)."""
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
    edges, top = np.arange(lags + 1) + 0.5, np.r_[half, half[-1]]      # a flat step of band per lag
    ax.fill_between(edges, -top, top, step="post", color=mpl.rcParams["grid.color"], alpha=0.6, linewidth=0,
                    zorder=0)
    ax.axhline(0, color=mpl.rcParams["text.color"], linewidth=0.8, alpha=0.6, zorder=1)
    dots, = ax.plot(steps, r, **{"linestyle": "", "marker": "o", "color": "C0", "zorder": 3,
                                 "label": "y" if series is None else str(series), **kw})
    ax.vlines(steps, 0, r, color=dots.get_color(), linewidth=1.5, zorder=2)
    ax.set_xlim(0, lags + 1)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("lag")
    what = "partial autocorrelation" if "partial" in flags else "autocorrelation"
    ax.set_ylabel(what if series is None else f"{what} of {series}")


@kind("season", flags=("week", "sum", "mk", "endlab"), check=_one_series)
def season(ax: Axes, x: ArrayLike, y: ArrayLike, z: None, flags: set[str], **kw: Any) -> None:
    """One line per year across the months, Jan to Dec, at the mean of that year's values in each month: the
    years side by side at the same time of year. kx.plot(dates, values, 'season'). Missing values are left out,
    and a month with none leaves a gap, so a year that starts mid-way draws only its months.
    week = across the weekdays, Mon to Sun, sum = the total instead of the mean (for counts, such as sales),
    mk = a marker on every point, endlab = each year's name at its line's end instead of a legend. kw: ax.plot."""
    t = _dates(x, "season")
    values = column(y)
    if not values.dtype.is_numeric():
        raise ValueError(f"season needs numbers as y, and y holds {values.dtype}")
    v = values.cast(nw.Float64).to_numpy()
    if len(t) != len(v):
        raise ValueError(f"x has {len(t)} dates but y has {len(v)} values")
    names = WEEKDAYS if "week" in flags else MONTHS
    keep = ~t.is_null().to_numpy() & np.isfinite(v)
    years = t.dt.year().to_numpy()[keep].astype(int)
    slots = (t.dt.weekday() if "week" in flags else t.dt.month()).to_numpy()[keep].astype(int) - 1
    v = v[keep]
    if not len(v):
        raise ValueError("season found no date with a value to draw")
    steps = np.arange(1, len(names) + 1)
    for year in np.unique(years):
        here = years == year
        total = np.bincount(slots[here], weights=v[here], minlength=len(names))
        count = np.bincount(slots[here], minlength=len(names))
        with np.errstate(invalid="ignore", divide="ignore"):
            out = np.where(count > 0, total if "sum" in flags else total / count, np.nan)
        ax.plot(steps, out, **{"label": str(year), **_mk(flags), **kw})
    ax.set_xticks(steps, names)
    ax.set_xlabel("weekday" if "week" in flags else "month")
    what = "total" if "sum" in flags else "mean"
    series = name(y)
    ax.set_ylabel(what if series is None else f"{what} {series}")
    if "endlab" in flags:
        endlabels(ax)
    else:
        ax.legend(title="year")
