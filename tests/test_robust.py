import time
import traceback
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from helpers import PASSENGERS, _same, _to_polars

import kx
from kx._spec import KINDS

PACKAGE = Path(kx.__file__).parent
WAVES, CLOUD, MONTHLY, DISTS, DAILY = (kx.load(n) for n in ("waves", "cloud", "monthly", "dists", "daily"))
BINARY, MULTI, REG, IMP, CURVES = (kx.load(n) for n in ("binary", "multiclass", "regression", "importance", "curves"))
SHAP, SHAPES = kx.load("shap"), kx.load("shapes")
SAMPLES = (DISTS.normal, DISTS.skewed, DISTS.bimodal)
DATE = pd.to_datetime(DAILY.date)
MONTHS = (MONTHLY.month, MONTHLY.y2025, MONTHLY.y2026)
SCORES = (BINARY.y, BINARY.gbm, BINARY.logreg)
PROFILE = PASSENGERS[["age", "fare", "pclass", "survived"]]
CLASSES = (PASSENGERS.pclass, PASSENGERS.sex, PASSENGERS.survived)
IMAGES, LABELS = SHAPES["images"], SHAPES["labels"]
KS = np.arange(1, 11)

# the data of one good plot per kind, as in scripts/make_previews.py: x, y, z, and by= where the kind takes it
CASES: dict[str, tuple[tuple, Any]] = {
    "line": ((WAVES.x, WAVES.y, WAVES.z), None),
    "step": (MONTHS, None),
    "area": (MONTHS, None),
    "band": ((WAVES.x, WAVES.y, (0.1 + WAVES.x / 40).rename("std")), None),
    "scatter": ((CLOUD.x, CLOUD.y, CLOUD.z), None),
    "bar": (MONTHS, None),
    "barh": (MONTHS, None),
    "lollipop": (MONTHS, None),
    "hist": (SAMPLES, None),
    **{k: ((PASSENGERS.fare,), PASSENGERS.pclass) for k in ("kde", "ridge", "ecdf", "box", "violin", "strip",
                                                            "errbar", "qq")},
    "count": ((PASSENGERS.pclass,), PASSENGERS.survived),
    "acf": ((DATE, DAILY.temp), None),
    "season": ((DATE, DAILY.sales), None),
    "calendar": ((DATE, DAILY.temp), None),
    "heat": ((CLOUD,), None),
    "cluster": ((CLOUD,), None),
    "crosstab": ((PASSENGERS.pclass, PASSENGERS.port), None),
    "missing": ((PASSENGERS,), None),
    "nullmap": ((PASSENGERS,), None),
    "hexbin": ((CLOUD.x, CLOUD.y, CLOUD.z), None),
    **{k: ((PASSENGERS.port,), None) for k in ("pie", "donut", "waffle")},
    **{k: ((PROFILE,), PASSENGERS.sex) for k in ("radar", "parallel")},
    "pair": ((PROFILE[["age", "fare", "survived"]],), PASSENGERS.sex),
    **{k: (CLASSES, None) for k in ("mosaic", "treemap", "sunburst")},
    "joint": ((PASSENGERS.age, PASSENGERS.fare, PASSENGERS.sex), None),
    "target": ((PASSENGERS.age, PASSENGERS.survived), None),
    "cm": ((MULTI.y, MULTI.pred), None),
    **{k: (SCORES, None) for k in ("roc", "pr", "calib", "gain", "lift")},
    **{k: (SCORES[:2], None) for k in ("proba", "thresh")},
    "pva": ((REG.actual, REG.predicted), None),
    "resid": ((REG.actual, REG.predicted, REG.x), None),
    "imp": ((IMP.feature, IMP.importance, IMP["std"]), None),
    "loss": ((kx.load("history"),), None),
    "folds": ((kx.load("cv"),), None),
    "shap": ((SHAP["values"], pd.DataFrame(SHAP["data"], columns=SHAP["features"])), None),
    **{k: ((CURVES["size"], CURVES.filter(like="train_"), CURVES.filter(like="val_")), None)
       for k in ("lcurve", "vcurve")},
    "elbow": ((KS, 1000 / KS ** 1.2 + 40, 0.6 - 0.04 * np.abs(KS - 3)), None),
    "embed": ((kx.load("embedding").x, kx.load("embedding").y), kx.load("embedding").label),
    **{k: ((IMAGES, LABELS), None) for k in ("imgrid", "meanimg", "colorhist", "imhist")},
    "segmask": ((IMAGES, SHAPES["masks"], np.roll(SHAPES["masks"], 2, axis=2)), None),
    "saliency": ((IMAGES, SHAPES["saliency"]), None),
    "miscls": ((IMAGES, LABELS, SHAPES["proba"]), None),
}
SORTED = {"line", "step", "area", "band", "lcurve", "vcurve", "elbow"}
IMAGE_KINDS = {"imgrid", "meanimg", "colorhist", "imhist", "segmask", "saliency", "miscls"}

# each kind with pandas, and with polars unless its data is all arrays, which are the same for both
every_input = pytest.mark.parametrize(("name", "native"), [
    pytest.param(name, native, id=f"{name}-{backend}")
    for name, (data, by) in CASES.items()
    for native, backend in ((_same, "pandas"), (_to_polars, "polars"))
    if native is _same or any(isinstance(v, (pd.Series, pd.DataFrame)) for v in (*data, by))])


def _inputs(name: str) -> list:
    data, by = CASES[name]
    return [*data, by] if by is not None else list(data)


def _take(v: Any, rows: np.ndarray) -> Any:
    return v.iloc[rows].reset_index(drop=True) if isinstance(v, (pd.Series, pd.DataFrame)) else v[rows]


def _plot(name: str, inputs: list, native: Callable) -> None:
    """Draw the kind, to the last text, with every warning an error."""
    inputs = [native(v) if isinstance(v, (pd.Series, pd.DataFrame)) else v for v in inputs]
    by = {"by": inputs.pop()} if CASES[name][1] is not None else {}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        kx.plot(*inputs, spec=name, **by)
        plt.gcf().canvas.draw()


def _survives(name: str, inputs: list, native: Callable) -> None:
    """The kind draws, or raises a ValueError or TypeError that a line of kx's own code raises."""
    try:
        _plot(name, inputs, native)
    except (ValueError, TypeError) as e:
        last = traceback.extract_tb(e.__traceback__)[-1]
        if PACKAGE not in Path(last.filename).parents or not (last.line or "").startswith("raise "):
            raise


def test_every_kind_has_a_case() -> None:
    assert set(CASES) == set(KINDS)


@every_input
def test_empty(name: str, native: Callable) -> None:
    with pytest.raises(ValueError, match="has no rows"):
        _plot(name, [_take(v, np.arange(0)) for v in _inputs(name)], native)


@every_input
def test_single_row(name: str, native: Callable) -> None:
    _survives(name, [_take(v, np.arange(1)) for v in _inputs(name)], native)


def _replaced(v: Any, how: str) -> list:
    """v with one column at a time, then every column, all null, constant or with gaps."""
    if isinstance(v, pd.DataFrame):
        def fill(cols: list) -> pd.DataFrame:
            return v.assign(**{c: _replaced(v[c], how)[0] for c in cols})
        return [*(fill([c]) for c in v.columns), fill(list(v.columns))]
    if how == "gaps":                           # every third value
        keep = np.arange(len(v)) % 3 > 0
        if isinstance(v, pd.Series):
            return [v.where(keep)]
        return [np.where(keep.reshape(-1, *[1] * (v.ndim - 1)), v, np.nan)] if v.dtype.kind == "f" else []
    if how == "constant":
        return [_take(v, np.zeros(len(v), dtype=int)), v * 0 if _numeric(v) else v]
    if isinstance(v, pd.Series):
        return [v.where(np.zeros(len(v), dtype=bool))]
    return [np.full(v.shape, np.nan)] if v.dtype.kind == "f" or v.ndim == 1 else []


def _numeric(v: Any) -> bool:
    return v.dtype.kind in "iuf"


@every_input
@pytest.mark.parametrize("how", ["null", "gaps", "constant"])
def test_one_input_null_gapped_or_constant(name: str, native: Callable, how: str) -> None:
    """Each input in turn (each column of a table) all null, with gaps, or one value throughout."""
    inputs = _inputs(name)
    for i, v in enumerate(inputs):
        for new in _replaced(v, how):
            _survives(name, [*inputs[:i], new, *inputs[i + 1:]], native)
            plt.close("all")


@every_input
def test_every_input_constant(name: str, native: Callable) -> None:
    _survives(name, [_replaced(v, "constant")[0] for v in _inputs(name)], native)


ROWS = {**dict.fromkeys(IMAGE_KINDS, 10_000),
        "bar": 10_000, "barh": 10_000,
        "acf": 730, "cluster": 1_000}
BUDGET = {"lcurve": 60, "vcurve": 60, "bar": 60, "barh": 60, "pair": 45, "parallel": 45}


def _large(name: str) -> list:
    """The kind's data repeated to 100,000 rows (or ROWS), its floats nudged so that they all differ."""
    rng = np.random.default_rng(0)
    n = ROWS.get(name, 100_000)

    def nudged(v: pd.Series) -> pd.Series:
        if v.dtype.kind != "f":
            return v
        return (v + rng.normal(0, 1e-3 * v.std(), len(v))).clip(v.min(), v.max())

    out = []
    for v in _inputs(name):
        rows = np.arange(n) % len(v)
        big = _take(v, np.sort(rows) if name in SORTED else rows)
        out.append(big.apply(nudged) if isinstance(big, pd.DataFrame) else
                   nudged(big) if isinstance(big, pd.Series) else big)
    if name in SORTED and isinstance(out[0], pd.Series) and out[0].dtype.kind == "f":
        out[0] = out[0].sort_values(ignore_index=True)
    return out


@pytest.mark.slow
@pytest.mark.parametrize("name", CASES)
def test_large_input_in_time(name: str) -> None:
    inputs = _large(name)
    start = time.perf_counter()
    _plot(name, inputs, _same)
    assert time.perf_counter() - start < BUDGET.get(name, 30)


def test_thousands_of_categories_are_labelled_now_and_then() -> None:
    n = 2_000
    ax = kx.plot(np.arange(n), np.ones(n), "lollipop")
    assert [t.get_text() for t in ax.get_yticklabels()[:3]] == ["0", "40", "80"]
    ax = kx.plot(np.ones((n, 2)), "heat")
    assert len(ax.get_yticks()) == 50
    assert len(kx.plot(np.arange(1_000), np.ones(1_000), "lollipop").get_yticks()) == 1_000


TEXT_GAP = pd.DataFrame({"m": ["a", None, "c"], "v": [1.0, 2.0, 3.0], "w": [0.1, 0.2, 0.3]})


@pytest.mark.parametrize(("draw", "match"), [
    (lambda: kx.plot(PASSENGERS[PASSENGERS.age > 200], "fare", spec="hist"), "fare has no rows to plot"),
    (lambda: kx.plot(PASSENGERS[:0], "missing"), "the table has no rows to plot"),
    (lambda: kx.plot([], "imgrid"), "x has no rows to plot"),
    (lambda: kx.plot(TEXT_GAP, "m", "v", "line"), r"x \(m\) is text with missing values"),
    (lambda: kx.plot(TEXT_GAP, "v", "m", "scatter"), r"y \(m\) is text with missing values"),
    (lambda: kx.plot(TEXT_GAP, "m", "v", "w", "band"), r"x \(m\) is text with missing values"),
    (lambda: kx.plot([1, 2], spec="kde", by=[None, None]), "only missing values, so there is no group"),
    (lambda: kx.plot([1, 2], [1, 2], np.array([None, None]), "scatter"), "no point has a category"),
    (lambda: kx.plot(["a", None], [None, "b"], "crosstab"), "no row has both"),
    (lambda: kx.plot(np.array([[1.0, np.nan]]), spec="shap"), "SHAP values have NaN or inf"),
    (lambda: kx.plot(IMAGES[:1], np.full((1, 4, 4), np.nan), "saliency"), "map 0 has only NaN"),
])
def test_bad_data_says_what_is_wrong(draw: Callable, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        draw()


def test_proba_with_negatives_only_draws_one_class() -> None:
    ax = kx.plot([0, 0, 0], [0.1, 0.2, 0.9], "proba")
    assert [t.get_text() for t in ax.get_legend().texts] == ["0"]


def test_lcurve_leaves_a_gap_where_every_fold_failed() -> None:
    ax = kx.plot([10, 20, 30], np.array([[0.5, 0.7], [np.nan, np.nan], [0.8, np.nan]]), "lcurve")
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [0.6, np.nan, 0.8])
