"""The whole grammar as plain data, for the docs, kx-lsp and the snapshot of the public API."""
from typing import Any

# importing kinds registers every kind
from . import _files, _theme, kinds  # noqa: F401
from ._data import datasets
from ._spec import ALIASES, COMMON, EXCLUSIVE, KINDS, Kind


def snapshot() -> dict[str, Any]:
    """Every name a spec or a keyword can hold, with its text: dicts, lists, strings and numbers only, so it can
    be written as JSON. Palettes and colormaps added with kx.register are in it too."""
    return {
        "kinds": {name: _kind(k) for name, k in sorted(KINDS.items())},
        "flags": dict(COMMON),
        "exclusive": [sorted(group) for group in EXCLUSIVE],
        "aliases": dict(ALIASES),
        "themes": {name: _first_comment(name) for name in _theme.themes()},
        "palettes": {name: _theme.palette(name) for name in _theme.palettes()},
        "cmaps": _theme.cmaps(),
        "datasets": datasets(),
    }


def _kind(k: Kind) -> dict[str, Any]:
    return {
        "doc": k.doc,
        "group": k.draw.__module__.rpartition(".")[2],
        "flags": dict(k.flags),
        "keywords": {w.name: {"default": w.default, "text": w.text} for w in k.keywords},
        "needs_y": k.needs_y,
        "takes_by": k.takes_by,
        "takes_table": k.takes_table,
        "value_axis": k.value_axis,
        "panels": k.panels,
        "projection": k.projection,
    }


def _first_comment(theme: str) -> str:
    """The first line of a theme's file if it is a comment, which describes the theme, else ''."""
    with open(_files.path("styles", f"{theme}.mplstyle"), encoding="utf-8") as f:
        line = f.readline()
    return line.lstrip("#").strip() if line.startswith("#") else ""
