"""Time-series kinds: acf, season and calendar."""
import matplotlib.pyplot as plt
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
    # Python dates, held as objects
    pd.to_datetime(SHUFFLED["date"]).dt.date,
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
    ((["a", "b", "c", "d"], np.arange(4.0)), {}, "some of it is not a date"),
])
def test_acf_errors(args: tuple, kw: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        kx.plot(*args, "acf", **kw)


def test_acf_takes_no_date_flag() -> None:
    with pytest.raises(ValueError, match="flag 'date' only works with kind"):
        kx.plot(DAILY, "date", "temp", spec="acf-date")


# ---------- season ----------

DATES = pd.to_datetime(DAILY["date"])


def _years(ax: object) -> dict[str, np.ndarray]:
    """Each year's line: its label and its values."""
    return {ln.get_label(): np.asarray(ln.get_ydata(), dtype=float) for ln in ax.lines}


def test_season_draws_each_year_at_its_monthly_mean() -> None:
    ax = kx.plot(DAILY, "date", "temp", "season")
    want = DAILY.groupby([DATES.dt.year, DATES.dt.month])["temp"].mean().unstack()
    assert list(_years(ax)) == ["2025", "2026"]
    for year, got in _years(ax).items():
        assert got == pytest.approx(want.loc[int(year)].to_numpy())
    assert [t.get_text() for t in ax.get_xticklabels()] == ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug",
                                                            "Sep", "Oct", "Nov", "Dec"]
    assert ax.lines[0].get_xdata().tolist() == list(range(1, 13))
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("month", "mean temp")
    leg = ax.get_legend()
    assert leg.get_title().get_text() == "year"
    assert [t.get_text() for t in leg.texts] == ["2025", "2026"]
    assert ax.lines[0].get_color() != ax.lines[1].get_color()


def test_season_week_sum_totals_each_weekday() -> None:
    ax = kx.plot(DAILY, "date", "sales", "season-week-sum")
    want = DAILY.groupby([DATES.dt.year, DATES.dt.dayofweek])["sales"].sum().unstack()
    for year, got in _years(ax).items():
        assert got == pytest.approx(want.loc[int(year)].to_numpy())
    assert [t.get_text() for t in ax.get_xticklabels()] == ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("weekday", "total sales")


def test_season_draws_only_the_months_a_year_has() -> None:
    late = DAILY[DATES >= "2025-04-15"]
    got = _years(kx.plot(late, "date", "temp", "season"))["2025"]
    assert np.isnan(got[:3]).all()
    # April from the 15th on
    assert got[3] == pytest.approx(late.temp[DATES < "2025-05-01"].mean())
    assert np.isfinite(got[3:]).all()


def test_season_leaves_out_missing_values() -> None:
    temp = DAILY["temp"].mask(DATES.dt.day == 1)
    ax = kx.plot(DAILY["date"], temp, "season-sum")
    want = temp.groupby([DATES.dt.year, DATES.dt.month]).sum().unstack()
    assert _years(ax)["2026"] == pytest.approx(want.loc[2026].to_numpy())


def test_season_endlab_names_each_year_at_its_end() -> None:
    ax = kx.plot(DAILY, "date", "temp", "season-endlab")
    assert ax.get_legend() is None
    assert [(t.get_text(), t.xy[0]) for t in ax.texts] == [("2025", 12), ("2026", 12)]


def test_season_mk_and_keywords_style_every_year() -> None:
    ax = kx.plot(DAILY, "date", "temp", "season-mk", linewidth=3)
    assert [(ln.get_marker(), ln.get_linewidth()) for ln in ax.lines] == [("o", 3), ("o", 3)]


@pytest.mark.parametrize("dates", [
    # text, parsed
    DAILY["date"],
    DATES,
    # Python dates, held as objects
    DATES.dt.date,
    DATES.dt.date.tolist(),
    DATES.to_numpy(),
    # the dates in their own time zone
    DATES.dt.tz_localize("Europe/Zagreb"),
])
def test_season_reads_dates_however_given(dates: object) -> None:
    want = _years(kx.plot(DAILY, "date", "temp", "season"))
    got = _years(kx.plot(dates, DAILY["temp"].to_numpy(), "season"))
    assert got.keys() == want.keys()
    for year in want:
        assert got[year] == pytest.approx(want[year])


@pytest.mark.parametrize(("args", "spec", "match"), [
    ((np.arange(10), np.arange(10.0)), "season", "needs dates as x, and x holds Int64"),
    ((["2025-01-01", "soon"], [1.0, 2.0]), "season", "some of it is not a date"),
    ((DAILY["date"], DAILY["date"]), "season", "needs numbers as y"),
    ((DAILY["date"], DAILY["temp"], DAILY["sales"]), "season", "one series"),
    ((DAILY["date"], DAILY["temp"][:10]), "season", "x has 730 dates but y has 10"),
    ((["2025-01-01", None], [np.nan, 1.0]), "season", "no date with a value"),
    ((DAILY["date"],), "season", "needs both x and y"),
    ((DAILY["date"], DAILY["temp"]), "season-endlab-leg", "do not go together"),
])
def test_season_errors(args: tuple, spec: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        kx.plot(*args, spec)


def test_season_takes_no_date_flag() -> None:
    with pytest.raises(ValueError, match="flag 'date' only works with kind"):
        kx.plot(DAILY, "date", "temp", spec="season-date")


# ---------- calendar ----------

def _cells(ax: object) -> np.ndarray:
    """The day values a calendar panel drew: its coloured image, 7 rows by a column per week."""
    return np.ma.filled(ax.images[-1].get_array().astype(float), np.nan)


def test_calendar_puts_each_day_under_its_weekday_and_week() -> None:
    cells = _cells(kx.plot(DAILY, "date", "temp", "calendar")[0])
    assert cells.shape == (7, 53)
    # 2025-01-01 is a Wednesday in week 0; the Monday and Tuesday before it are not in the year
    assert cells[2, 0] == DAILY.temp[0]
    assert np.isnan(cells[:2, 0]).all()
    # 2025-01-06 is the Monday after
    assert cells[0, 1] == DAILY.temp[5]
    assert np.count_nonzero(np.isfinite(cells)) == 365


def test_calendar_shows_a_missing_day_as_a_grey_cell() -> None:
    # 2025-01-08 is a Wednesday in week 1
    ax = kx.plot(DAILY[DAILY.date != "2025-01-08"], "date", "temp", "calendar")[0]
    assert np.isnan(_cells(ax)[2, 1])
    # the grey image under the values covers every day of the year, the missing one too
    year = np.isfinite(np.ma.filled(ax.images[0].get_array().astype(float), np.nan))
    assert year[2, 1]
    assert year.sum() == 365


def test_calendar_draws_a_panel_per_year_on_one_colour_scale() -> None:
    axs = kx.plot(DAILY, "date", "temp", "calendar")
    assert [a.get_ylabel() for a in axs] == ["2025", "2026"]
    assert axs[0].images[-1].get_clim() == axs[1].images[-1].get_clim() == (DAILY.temp.min(), DAILY.temp.max())
    # the two panels and one colorbar
    assert len(axs[0].figure.axes) == 3


def test_calendar_averages_a_day_or_sums_it() -> None:
    # 48 hours from Monday 2025-03-03, which is in week 9
    hours = pd.date_range("2025-03-03", periods=48, freq="h")
    v = np.arange(48.0)
    assert _cells(kx.plot(hours, v, "calendar")[0])[:2, 9].tolist() == [v[:24].mean(), v[24:].mean()]
    assert _cells(kx.plot(hours, v, "calendar-sum")[0])[:2, 9].tolist() == [v[:24].sum(), v[24:].sum()]


def test_calendar_names_and_borders_the_months() -> None:
    ax = kx.plot(DAILY, "date", "temp", "calendar")[0]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug",
                                                            "Sep", "Oct", "Nov", "Dec"]
    assert len(ax.lines) == 11
    # 2025-02-01 is a Saturday in week 4: the border steps around it
    assert ax.lines[0].get_xydata().tolist() == [[4.5, -0.5], [4.5, 4.5], [3.5, 4.5], [3.5, 6.5]]


@pytest.mark.parametrize("layout", ["constrained", None])
def test_calendar_keeps_its_years_together_at_the_top_of_a_tall_cell(layout: str | None) -> None:
    fig, (left, _) = plt.subplots(1, 2, figsize=(16, 9), layout=layout)
    top = left.get_position().y1
    first, second = kx.plot(DAILY, "date", "temp", "calendar", ax=left)
    fig.canvas.draw()
    a, b = first.get_position(), second.get_position()
    assert a.y1 > top - 0.12
    assert 0 < a.y0 - b.y1 < a.height
    assert max(t.get_window_extent().y1 for t in second.get_xticklabels()) <= first.get_window_extent().y0 + 1


# ---------- pandas and polars draw the same ----------

@pytest.mark.parametrize("spec", ["acf", "acf-partial"])
def test_acf_draws_the_same_from_polars(spec: str) -> None:
    pytest.importorskip("polars")
    assert _drawn(kx.plot(_to_polars(SHUFFLED), "date", "sales", spec)) == _drawn(
        kx.plot(_same(SHUFFLED), "date", "sales", spec))


@pytest.mark.parametrize("spec", ["season", "season-week-sum-mk", "season-endlab"])
def test_season_draws_the_same_from_polars(spec: str) -> None:
    pytest.importorskip("polars")
    assert _drawn(kx.plot(_to_polars(SHUFFLED), "date", "temp", spec)) == _drawn(
        kx.plot(_same(SHUFFLED), "date", "temp", spec))


def test_season_reads_polars_dates() -> None:
    pl = pytest.importorskip("polars")
    frame = _to_polars(DAILY).with_columns(pl.col("date").str.to_date())
    assert _drawn(kx.plot(frame, "date", "temp", "season")) == _drawn(kx.plot(DAILY, "date", "temp", "season"))


def test_calendar_draws_the_same_from_polars() -> None:
    pytest.importorskip("polars")
    assert _drawn(kx.plot(_to_polars(SHUFFLED), "date", "sales", "calendar-sum")) == _drawn(
        kx.plot(_same(SHUFFLED), "date", "sales", "calendar-sum"))


def test_acf_finds_polars_nulls() -> None:
    pl = pytest.importorskip("polars")
    with pytest.raises(ValueError, match="no gaps, and x has 1"):
        kx.plot(pl.Series("v", [1.0, 2.0, None, 4.0, 5.0]), "acf")
