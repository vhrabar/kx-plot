"""The public API is frozem: what tests/api_surface.json records stays, and additions are recorded."""
import copy
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

import json

import api_surface

RECORDED = json.loads(Path(api_surface.PATH).read_text(encoding="utf-8"))


def test_nothing_public_is_removed_or_changed() -> None:
    gone = api_surface.breaking(RECORDED, api_surface.surface())
    assert not gone, "breaking: " + "; ".join(gone) + ". Deprecate it instead (kx/_deprecate.py, docs/stability.rst)"


def test_every_addition_is_recorded() -> None:
    assert api_surface.surface() == RECORDED, "run scripts/api_surface.py and commit tests/api_surface.json"


def _rename_flag(s: dict[str, Any]) -> None:
    s["kinds"]["hist"]["flags"].remove("cum")
    s["kinds"]["hist"]["flags"].append("total")


CHANGES: dict[str, tuple[Callable[[dict[str, Any]], Any], str | None]] = {
    "a function gone": (lambda s: s["names"].remove("grid"), "names: grid is gone"),
    "a theme gone": (lambda s: s["themes"].remove("nord"), "themes: nord is gone"),
    "an alias gone": (lambda s: s["aliases"].pop("sd"), "aliases: sd is gone"),
    "a parameter gone": (lambda s: s["functions"]["embed"]["parameters"].pop("seed"), "parameters: seed is gone"),
    "a default changed": (lambda s: s["kinds"]["donut"]["keywords"].update(hole="0.5"), "hole was 0.55 and is 0.5"),
    "a parameter moved": (lambda s: s["functions"]["grid"]["parameters"]["cols"].update(position=2), "position was 1"),
    "a flag renamed": (_rename_flag, "kinds: hist: flags: cum is gone"),
    "a flag renamed with an alias": (lambda s: (_rename_flag(s), s["aliases"].update(cum="total")), None),
    "a parameter without a default": (lambda s: s["functions"]["grid"]["parameters"].update(
        size={"kind": "KEYWORD_ONLY"}), "the new parameter size has no default"),
    "flags that no longer go together": (lambda s: s["exclusive"].append("ann / sort"), "ann / sort worked together"),
    "a new flag with an exclusive partner": (lambda s: (s["common flags"].append("new"),
                                                       s["exclusive"].append("ann / new")), None),
    "a new kind": (lambda s: s["kinds"].update(slope=s["kinds"]["line"]), None),
}


@pytest.mark.parametrize(("change", "found"), CHANGES.values(), ids=CHANGES)
def test_what_counts_as_breaking(change: Callable, found: str | None) -> None:
    new = copy.deepcopy(RECORDED)
    change(new)
    gone = api_surface.breaking(RECORDED, new)
    assert (len(gone) == 1 and found in gone[0]) if found else not gone
