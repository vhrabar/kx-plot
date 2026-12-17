"""Write tests/api_surface.json: every public name of kx that code written for 1.0 may use"""
import ast
import inspect
import json
import os
import sys
import textwrap
from collections.abc import Callable
from typing import Any, get_args

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]

import gen_typing  # noqa: E402

import kx  # noqa: E402
from kx._deprecate import RENAMED  # noqa: E402
from kx._grammar import snapshot  # noqa: E402
from kx._spec import KINDS, Problem  # noqa: E402

PATH = os.path.join(ROOT, "tests", "api_surface.json")
TRAITS = ("needs_y", "takes_by", "takes_table", "value_axis", "panels", "projection")


def _returns(fn: Callable[..., Any]) -> str:
    """The return annotation as it is written: its repr differs between Python versions."""
    node = ast.parse(textwrap.dedent(inspect.getsource(inspect.unwrap(fn)))).body[0]
    assert isinstance(node, ast.FunctionDef)
    return ast.unparse(node.returns) if node.returns else ""


def _function(fn: Callable[..., Any]) -> dict[str, Any]:
    params: dict[str, dict[str, Any]] = {}
    for at, (name, p) in enumerate(inspect.signature(fn).parameters.items()):
        params[name] = {"kind": p.kind.name}
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD):
            params[name]["position"] = at
        if p.default is not p.empty:
            params[name]["default"] = repr(p.default)
    return {"parameters": params, "returns": _returns(fn), "renamed": RENAMED.get(fn, {})}


def surface() -> dict[str, Any]:
    """The public API as plain data, with what kx ships and not what kx.register adds in a session."""
    grammar, shipped = snapshot(), gen_typing.names()
    functions = [n for n in kx.__all__ if inspect.isfunction(getattr(kx, n))]
    return {
        "names": sorted(kx.__all__),
        "moved": dict(sorted(kx._MOVED.items())),
        "functions": {n: _function(getattr(kx, n)) for n in sorted(functions)},
        "Spec": [*kx.Spec._fields, "slug"],
        "SpecError": ["problems", "spec"],
        "Problem": list(Problem._fields),
        "problem codes": sorted(get_args(inspect.get_annotations(Problem)["code"])),
        "typing": sorted(kx.typing.__all__),
        "kinds": {name: {"flags": sorted(k["flags"]),
                         "keywords": {w: repr(v["default"]) for w, v in sorted(k["keywords"].items())},
                         "renamed": RENAMED.get(KINDS[name].draw, {}),
                         "traits": {t: k[t] for t in TRAITS}}
                  for name, k in grammar["kinds"].items()},
        "common flags": sorted(grammar["flags"]),
        "exclusive": sorted(" / ".join(group) for group in grammar["exclusive"]),
        "aliases": grammar["aliases"],
        "themes": shipped["ThemeName"],
        "palettes": shipped["PaletteName"],
        "cmaps": shipped["CmapName"],
        "datasets": shipped["DatasetName"],
    }


def _renewed(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """The old surface under the names that new has aliases for: a rename whose old name still works breaks nothing."""
    old = json.loads(json.dumps(old))

    def swap(names: list[str], to: dict[str, str]) -> list[str]:
        return [to.get(n, n) for n in names]

    old["names"] = swap(old["names"], new["moved"])
    old["common flags"] = swap(old["common flags"], new["aliases"])
    for part, values in (("functions", "parameters"), ("kinds", "keywords")):
        for name, entry in old[part].items():
            to = new[part].get(name, {}).get("renamed", {})
            entry[values] = {to.get(n, n): v for n, v in entry[values].items()}
    for entry in old["kinds"].values():
        entry["flags"] = swap(entry["flags"], new["aliases"])
    return old


def breaking(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """What new takes away from old or changes in it, a line each; additions that old code never meets are fine."""
    found: list[str] = []

    def compare(a: Any, b: Any, where: str) -> None:
        if isinstance(a, dict):
            for key in a:
                if key in b:
                    compare(a[key], b[key], f"{where}: {key}" if where else key)
                else:
                    found.append(f"{where}: {key} is gone")
        elif isinstance(a, list):
            found.extend(f"{where}: {name} is gone" for name in a if name not in b)
        elif a != b:
            found.append(f"{where} was {a} and is {b}")

    renewed = _renewed(old, new)
    compare(renewed, new, "")
    for name, fn in renewed["functions"].items():
        for p, got in new["functions"].get(name, {"parameters": {}})["parameters"].items():
            if p not in fn["parameters"] and "default" not in got and not got["kind"].startswith("VAR_"):
                found.append(f"functions: {name}: the new parameter {p} has no default")
    flags = {*renewed["common flags"], *(f for k in renewed["kinds"].values() for f in k["flags"])}
    found += [f"exclusive: {pair} worked together" for pair in new["exclusive"]
              if pair not in renewed["exclusive"] and len(flags & set(pair.split(" / "))) > 1]
    return found


def render() -> str:
    """The text of tests/api_surface.json."""
    return json.dumps(surface(), indent=1) + "\n"


if __name__ == "__main__":
    if os.path.exists(PATH) and "--force" not in sys.argv:
        with open(PATH, encoding="utf-8") as f:
            gone = breaking(json.load(f), surface())
        if gone:
            raise SystemExit("\n".join(["breaking, so not written:", *gone, "deprecate it instead: kx/_deprecate.py"]))
    with open(PATH, "w", encoding="utf-8") as f:
        f.write(render())
    print(f"wrote {PATH}")
