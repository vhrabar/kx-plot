"""The docstrings of the public functions: a field for every parameter, the return value and the errors."""
import inspect
import re

import pytest

import kx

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
