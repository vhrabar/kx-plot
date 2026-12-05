"""Time-series kinds: one series of evenly spaced values in time order. Given dates as x, a kind sorts the values by
them first (text dates are parsed), so the date flag is not needed."""
from statistics import NormalDist
from typing import Any

import matplotlib as mpl
import narwhals.stable.v2 as nw
import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator
from numpy.typing import ArrayLike

from .. import _stats
from .._frame import column, name
from .._spec import kind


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


def _times(x: ArrayLike, kind: str) -> np.ndarray:
    """x as values that sort in time order: dates and numbers as they are, text parsed as dates. Checked to have
    no gaps and no time twice, since each time has one value."""
    s = column(x)
    if s.dtype == nw.String:
        s = s.str.to_datetime()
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
