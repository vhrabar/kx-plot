"""Renamed names: the old one works until 2.0, draws the same and warns once per session."""
import inspect
import subprocess
import sys
import warnings
from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
import pytest
from helpers import DF, PASSENGERS, _drawn

import kx
from kx import _deprecate
from kx._spec import ALIASES, all_flags, problems


@pytest.fixture(autouse=True)
def new_session(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_deprecate, "_WARNED", set())


def _used(use: Callable) -> dict:
    """The rcParams a kx.use or kx.context call sets."""
    got = use()
    if got is None:
        return dict(plt.rcParams)
    with got:
        return dict(plt.rcParams)


RENAMED = {
    "sd": (lambda: _drawn(kx.plot(DF, "speed", "accel", "errbar-sd-ann")),
           lambda: _drawn(kx.plot(DF, "speed", "accel", "errbar-std-ann")), "'sd' is now 'std'"),
    "sd in a Spec": (lambda: _drawn(kx.plot(DF, "speed", kx.Spec("errbar", None, frozenset({"sd"})))),
                     lambda: _drawn(kx.plot(DF, "speed", "errbar-std")), "'sd' is now 'std'"),
    "pair cols": (lambda: _drawn(kx.plot(DF, "pair", cols=["t", "speed"])),
                  lambda: _drawn(kx.plot(DF, "pair", columns=["t", "speed"])), "cols= is now columns="),
    "cramers cols": (lambda: kx.cramers(PASSENGERS, cols=["sex", "port"], plot=False).to_numpy().tolist(),
                     lambda: kx.cramers(PASSENGERS, columns=["sex", "port"], plot=False).to_numpy().tolist(),
                     "cols= is now columns="),
    "use name": (lambda: _used(lambda: kx.use(name="paper")),
                 lambda: _used(lambda: kx.use(theme="paper")), "name= is now theme="),
    "context name": (lambda: _used(lambda: kx.context(name="paper")),
                     lambda: _used(lambda: kx.context(theme="paper")), "name= is now theme="),
    "show name": (lambda: kx.show(name="paper"), lambda: kx.show(theme="paper"), "name= is now theme="),
    "styles": (lambda: kx.styles(), lambda: kx.themes(), r"kx.styles is now kx.themes\(\)"),
    **{c: (lambda c=c: getattr(kx, c), lambda c=c: getattr(kx._theme, c), rf"kx.{c} is now kx.cmaps\(\)")
       for c in ("BREWER_CMAPS", "BUILTIN_CMAPS", "VENDORED_CMAPS")},
}


@pytest.mark.parametrize(("old", "new", "match"), RENAMED.values(), ids=RENAMED)
def test_old_name_does_the_same_and_warns_once(old: Callable, new: Callable, match: str) -> None:
    with pytest.warns(kx.KxDeprecationWarning, match=match) as seen:
        was = old()
    assert len(seen) == 1
    assert seen[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert old() == was == new()


def test_the_warning_is_a_future_warning() -> None:
    assert issubclass(kx.KxDeprecationWarning, FutureWarning)


def test_both_names_at_once_raise() -> None:
    with pytest.raises(TypeError, match="both columns= and its old name cols="):
        kx.plot(DF, "pair", cols=["t", "speed"], columns=["t", "speed"])


def test_alias_is_a_problem_but_not_an_error() -> None:
    found, = problems("errbar-sd-dark")
    assert (found.code, found.token, found.start, found.end, found.hints) == ("deprecated", "sd", 7, 9, ("std",))
    with pytest.warns(kx.KxDeprecationWarning):
        assert str(kx.parse("errbar-sd-dark")) == "errbar-dark-std"


def test_alias_on_the_wrong_kind_is_an_error_without_a_warning() -> None:
    with pytest.raises(kx.SpecError, match="flag 'sd' only works with kind") as e:
        kx.parse("line-sd")
    assert [p.code for p in e.value.problems] == ["wrong-kind"]


def test_a_column_with_an_old_name_is_a_column() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ax = kx.plot(DF.rename(columns={"speed": "sd"}), "t", "sd")
    np.testing.assert_allclose(ax.lines[0].get_ydata(), DF.speed)


def test_aliases_point_at_names_that_exist_and_are_not_listed() -> None:
    assert set(ALIASES.values()) <= all_flags()
    assert not ALIASES.keys() & all_flags()
    assert not {"styles", "BREWER_CMAPS", "BUILTIN_CMAPS", "VENDORED_CMAPS"} & set(kx.__all__)
    assert "name" not in inspect.signature(kx.use).parameters
    with pytest.raises(AttributeError, match="no attribute 'nope'"):
        kx.nope  # noqa: B018


def test_from_import_of_an_old_name_points_at_the_import() -> None:
    out = subprocess.run([sys.executable, "-c", "from kx import styles; print(len(styles()))"],
                         capture_output=True, text=True, check=True)
    assert out.stderr.count("KxDeprecationWarning") == 1
    assert "<string>:1" in out.stderr
