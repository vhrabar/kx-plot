"""Write kx/_names.py: every name kx ships as a Literal, so editors complete them and type checkers catch typos."""
import os
import sys
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from kx import _files, _theme, kinds  # noqa: E402, F401
from kx._spec import KINDS  # noqa: E402

PATH = os.path.join(ROOT, "kx", "_names.py")


def names() -> dict[str, list[str]]:
    """The names of each Literal: what ships, without what kx.register adds in a session."""
    tables, arrays = _files.names("data", ".csv"), _files.names("data", ".npz")
    return {
        "KindName": sorted(KINDS),
        "ThemeName": _files.names("styles", ".mplstyle"),
        "PaletteName": _files.names("styles/palettes", ".txt"),
        "CmapName": sorted({*_theme.BUILTIN_CMAPS, *_theme.BREWER_CMAPS, *_theme.VENDORED_CMAPS}),
        "TableName": tables,
        "ArraysName": arrays,
        "DatasetName": sorted(tables + arrays),
    }


def render() -> str:
    """The text of kx/_names.py."""
    out = ['"""The names kx ships, written by scripts/gen_typing.py: do not edit."""', "from typing import Literal", ""]
    for name, values in names().items():
        listed = textwrap.fill(", ".join(f'"{v}"' for v in values), 116, break_long_words=False,
                               break_on_hyphens=False)
        out += [f"{name} = Literal[", textwrap.indent(listed, "    ") + ",", "]"]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    with open(PATH, "w", encoding="utf-8") as f:
        f.write(render())
    print(f"wrote {PATH}")
