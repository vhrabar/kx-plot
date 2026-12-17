"""The docs are complete: every public function has a field per parameter, return value and error, and every kind
has a section, a preview and its flags in kx's docstring. test_grammar.py checks the registry's texts."""
import ast
import inspect
import re
import runpy
from pathlib import Path

import pytest

import kx
from kx._spec import COMMON_FLAGS, KINDS

ROOT = Path(__file__).parent.parent

FUNCTIONS = [n for n in kx.__all__ if inspect.isfunction(getattr(kx, n))]


def _fields(name: str, field: str) -> list[str]:
    """What the fields of that type in the function's docstring name: ':param x: ...' gives 'x'."""
    return re.findall(rf"^:{field}\s*([^:]*):\s+\S", inspect.getdoc(getattr(kx, name)) or "", re.MULTILINE)


@pytest.mark.parametrize("name", FUNCTIONS)
def test_every_parameter_has_a_field(name: str) -> None:
    assert _fields(name, "param") == list(inspect.signature(getattr(kx, name)).parameters)


@pytest.mark.parametrize("name", FUNCTIONS)
def test_the_return_value_has_a_field_unless_it_is_none(name: str) -> None:
    gives = inspect.signature(getattr(kx, name)).return_annotation not in (None, "None")
    assert len(_fields(name, "returns")) == gives


@pytest.mark.parametrize("name", FUNCTIONS)
def test_the_fields_are_of_one_form_and_name_errors_that_exist(name: str) -> None:
    doc = inspect.getdoc(getattr(kx, name)) or ""
    found = re.findall(r"^:(\w+)", doc, re.MULTILINE)
    assert set(found) <= {"param", "returns", "raises"}
    assert found == sorted(found, key=["param", "returns", "raises"].index)
    errors = _fields(name, "raises")
    assert len(errors) == len(set(errors))
    assert set(errors) <= {"kx.SpecError", "ValueError", "TypeError", "ImportError"}


def test_every_kind_has_a_docs_page() -> None:
    pages = runpy.run_path(str(ROOT / "docs" / "gen_kinds.py"))["PAGES"]
    assert {k.draw.__module__ for k in KINDS.values()} == set(pages)
    index = (ROOT / "docs" / "index.rst").read_text(encoding="utf-8")
    assert [page for page, _ in pages.values() if f"kinds/{page}\n" not in index] == []


def _previewed() -> set[str]:
    """The kinds that scripts/make_previews.py draws, read from its calls: gen_kinds.py makes their images."""
    tree = ast.parse((ROOT / "scripts" / "make_previews.py").read_text(encoding="utf-8"))
    kinds = set()
    for call in (n for n in ast.walk(tree) if isinstance(n, ast.Call)):
        if ast.unparse(call.func) == "kx.embed":
            kinds.add("embed")
        elif ast.unparse(call.func) == "kx.plot":
            spec = next((k.value for k in call.keywords if k.arg == "spec"), call.args[-1])
            kinds.add(kx.parse(ast.literal_eval(spec)).kind)
    return kinds


def test_every_kind_has_a_preview() -> None:
    assert _previewed() == set(KINDS)


def test_the_package_docstring_lists_every_kind_and_its_flags() -> None:
    doc = kx.__doc__ or ""
    kinds = doc.partition("  kind  :")[2].partition("  theme :")[0]
    assert sorted(re.findall(r"\w+", kinds)) == sorted(KINDS)
    common, _, own = doc.partition("  flags :")[2].partition("kx.grammar(kind)")[0].partition("and per kind:")
    assert sorted(re.findall(r"\w+", common)) == sorted(COMMON_FLAGS)
    listed: dict[str, set[str]] = {name: set() for name in KINDS}
    for flags, takers in re.findall(r"([\w\s]+)\(([^)]+)\)", own):
        for name in re.findall(r"\w+", takers):
            listed[name] |= set(flags.split())
    assert listed == {name: set(k.flags) for name, k in KINDS.items()}
