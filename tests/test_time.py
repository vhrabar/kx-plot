"""Time-series kinds: acf."""
import numpy as np
import pandas as pd
import pytest
from helpers import _drawn, _same, _to_polars
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import to_hex

import kx
import kx._stats

DAILY = kx.load("daily")
WALK = np.random.default_rng(1).normal(size=120).cumsum()


def _dots(ax: object) -> tuple[np.ndarray, np.ndarray]:
    """The lags and the values acf drew, from its dots."""
    dots = next(ln for ln in ax.lines if ln.get_marker() == "o")
    return np.asarray(dots.get_xdata()), np.asarray(dots.get_ydata())


def _inside_band(ax: object, lag: int, y: float) -> bool:
    band = next(c for c in ax.collections if isinstance(c, PolyCollection))
    return band.get_paths()[0].contains_point((lag, y))


# ---------- acf ----------

def test_acf_draws_a_stem_per_lag_at_the_autocorrelation() -> None:
    ax = kx.plot(WALK, "acf", lags=12)
    lags, r = _dots(ax)
    assert lags.tolist() == list(range(1, 13))
    assert r == pytest.approx(kx._stats.acf(WALK, 12)[1:])
    stems = next(c for c in ax.collections if isinstance(c, LineCollection)).get_segments()
    assert [s[:, 0].tolist() for s in stems] == [[k, k] for k in range(1, 13)]
    assert np.array([s[:, 1] for s in stems]) == pytest.approx(np.column_stack([np.zeros(12), r]))
    assert ax.get_xlabel() == "lag"


@pytest.mark.parametrize(("n", "lags"), [(200, 40), (30, 14), (4, 1)])
def test_acf_default_lags(n: int, lags: int) -> None:
    v = np.random.default_rng(n).normal(size=n)
    assert len(_dots(kx.plot(v, "acf"))[0]) == lags


def test_acf_lags_may_be_a_whole_float() -> None:
    assert len(_dots(kx.plot(WALK, "acf", lags=5.0))[0]) == 5


def test_acf_band_widens_by_bartlett() -> None:
    ax = kx.plot(WALK, "acf", lags=10)
    half = kx._stats.bartlett(kx._stats.acf(WALK, 10), len(WALK))
    assert half[0] == pytest.approx(1.959964 / np.sqrt(len(WALK)))
    assert np.all(np.diff(half) > 0)
    for lag, h in enumerate(half, 1):
        assert _inside_band(ax, lag, 0.999 * h)
        assert _inside_band(ax, lag, -0.999 * h)
        assert not _inside_band(ax, lag, 1.001 * h)


def test_acf_partial_draws_the_pacf_in_a_flat_band() -> None:
    ax = kx.plot(WALK, "acf-partial", lags=10)
    assert _dots(ax)[1] == pytest.approx(kx._stats.pacf(WALK, 10)[1:])
    h = 1.959964 / np.sqrt(len(WALK))
    for lag in range(1, 11):
        assert _inside_band(ax, lag, 0.999 * h)
        assert not _inside_band(ax, lag, 1.001 * h)


def test_acf_of_daily_temperature_follows_itself() -> None:
    ax = kx.plot(DAILY, "date", "temp", "acf")
    assert _dots(ax)[1][0] > 0.9


def test_acf_labels_the_series() -> None:
    assert kx.plot(DAILY, "temp", "acf").get_ylabel() == "autocorrelation of temp"
    assert kx.plot(DAILY, "date", "sales", "acf-partial").get_ylabel() == "partial autocorrelation of sales"
    assert kx.plot(WALK, "acf").get_ylabel() == "autocorrelation"


def test_acf_keywords_style_the_dots_and_their_stems() -> None:
    ax = kx.plot(WALK, "acf", color="red", markersize=3)
    dots = next(ln for ln in ax.lines if ln.get_marker() == "o")
    stems = next(c for c in ax.collections if isinstance(c, LineCollection))
    assert dots.get_markersize() == 3
    assert to_hex(dots.get_color()) == to_hex(stems.get_color()[0]) == "#ff0000"


SHUFFLED = DAILY.sample(frac=1, random_state=0)


@pytest.mark.parametrize("dates", [
    SHUFFLED["date"],
    pd.to_datetime(SHUFFLED["date"]),
    SHUFFLED["date"].tolist(),
    pd.to_datetime(SHUFFLED["date"]).to_numpy(),
])
def test_acf_sorts_the_values_by_date_first(dates: object) -> None:
    want = _dots(kx.plot(DAILY["temp"], "acf"))[1]
    assert _dots(kx.plot(dates, SHUFFLED["temp"], "acf"))[1] == pytest.approx(want)


def test_acf_sorts_by_numbers_too() -> None:
    steps = np.random.default_rng(3).permutation(len(WALK))
    assert _dots(kx.plot(steps, WALK[steps], "acf"))[1] == pytest.approx(_dots(kx.plot(WALK, "acf"))[1])


@pytest.mark.parametrize(("args", "kw", "match"), [
    ((np.r_[WALK, np.nan],), {}, "no gaps, and x has 1: fill them first"),
    ((pd.Series([1, 2, None, 4, 5], dtype="Int64"),), {}, "no gaps"),
    ((["a", "b", "c", "d"],), {}, "needs numbers"),
    ((WALK,), {"lags": 0}, "lags= must be a whole number from 1 to 119"),
    ((WALK,), {"lags": 2.5}, "lags= must be"),
    ((WALK,), {"lags": len(WALK)}, "lags= must be"),
    ((WALK,), {"lags": True}, "lags= must be"),
    ((np.ones(10),), {}, "constant series"),
    ((np.arange(3.0),), {}, "at least 4 values"),
    ((np.arange(5), np.arange(5.0), np.arange(5.0)), {}, "one series"),
    ((["2025-01-01", "2025-01-01", "2025-01-02", "2025-01-03"], np.arange(4.0)), {}, "repeats 1"),
    ((["2025-01-01", None, "2025-01-02", "2025-01-03"], np.arange(4.0)), {}, "needs a time for every value"),
    ((np.arange(5), np.arange(4.0)), {}, "x has 5 times but y has 4"),
])
def test_acf_errors(args: tuple, kw: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        kx.plot(*args, "acf", **kw)


def test_acf_takes_no_date_flag() -> None:
    with pytest.raises(ValueError, match="flag 'date' only works with kind"):
        kx.plot(DAILY, "date", "temp", spec="acf-date")


# ---------- pandas and polars draw the same ----------

@pytest.mark.parametrize("spec", ["acf", "acf-partial"])
def test_acf_draws_the_same_from_polars(spec: str) -> None:
    pytest.importorskip("polars")
    assert _drawn(kx.plot(_to_polars(SHUFFLED), "date", "sales", spec)) == _drawn(
        kx.plot(_same(SHUFFLED), "date", "sales", spec))


def test_acf_finds_polars_nulls() -> None:
    pl = pytest.importorskip("polars")
    with pytest.raises(ValueError, match="no gaps, and x has 1"):
        kx.plot(pl.Series("v", [1.0, 2.0, None, 4.0, 5.0]), "acf")
