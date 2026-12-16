"""The registry describes every kind, flag and keyword, and kx._grammar.snapshot gives it as plain data."""
import inspect
import json

import pytest

import kx
from kx._grammar import snapshot
from kx._spec import COMMON, COMMON_FLAGS, FLAGS, KEYWORDS, KINDS, all_flags, kind


def _parameters(name: str) -> dict[str, inspect.Parameter]:
    """The keywords of the kind's draw function: what follows flags, without by= (kx.plot's own), the private
    ones and **kw."""
    after = list(inspect.signature(KINDS[name].draw).parameters.values())[5:]
    return {p.name: p for p in after if p.kind is not p.VAR_KEYWORD and p.name != "by" and p.name[0] != "_"}


@pytest.mark.parametrize("name", KINDS)
def test_a_kind_describes_its_flags_and_keywords(name: str) -> None:
    k = KINDS[name]
    assert k.doc
    assert all(text.strip() for text in k.flags.values())
    assert all(w.text.strip() for w in k.keywords)
    assert {w.name: w.default for w in k.keywords} == {n: p.default for n, p in _parameters(name).items()}
    assert k.takes_by == ("by" in inspect.signature(k.draw).parameters)
    # the text is in the registry only
    for flag in k.flags:
        assert f"{flag} = " not in k.doc


def test_the_general_texts_are_all_used() -> None:
    assert set(FLAGS) == all_flags()
    assert set(KEYWORDS) == {w.name for k in KINDS.values() for w in k.keywords}
    assert set(COMMON) == COMMON_FLAGS
    assert not any(COMMON_FLAGS & k.flags.keys() for k in KINDS.values())


def test_a_kind_can_word_a_flag_its_own_way() -> None:
    assert KINDS["pie"].flags == {"ann": "the percent in each slice", "sort": FLAGS["sort"]}


def test_a_flag_without_a_text_does_not_register() -> None:
    with pytest.raises(ValueError, match=r"flags \['sparkle'\] have no text"):
        kind("dummy", flags=("ann", "sparkle"))(lambda ax, x, y, z, flags: None)
    with pytest.raises(ValueError, match=r"keywords \['glow'\] have no text"):
        kind("dummy", keywords=("glow",))(lambda ax, x, y, z, flags, glow=1: None)
    assert "dummy" not in KINDS


def test_snapshot_is_plain_data_with_everything() -> None:
    found = snapshot()
    assert json.loads(json.dumps(found)) == found
    assert set(found["kinds"]) == set(KINDS)
    assert found["flags"] == COMMON
    assert list(found["themes"]) == kx.themes()
    assert found["palettes"]["okabe"] == kx.palette("okabe")
    assert found["cmaps"] == kx.cmaps()
    assert found["datasets"] == kx.datasets()
    assert found["aliases"] == {"sd": "std"}
    assert ["pct", "si"] in found["exclusive"]
    donut = found["kinds"]["donut"]
    assert donut["keywords"]["hole"] == {"default": 0.55, "text": KEYWORDS["hole"]}
    assert (donut["group"], donut["needs_y"], donut["takes_table"]) == ("basic", False, False)
    assert found["themes"]["thesis"].startswith("thesis: 6.3 in")
