"""kx.overview: a first look at a table in one call."""
from __future__ import annotations

import contextlib
from typing import Any

import matplotlib.pyplot as plt
import narwhals.stable.v2 as nw

from ._cramers import MAX_LEVELS
from ._frame import wrap
from ._grid import grid
from ._plot import plot
from ._spec import parse
from ._theme import style_path
from .kinds.table import _gaps
from .typing import AxesArray, DataFrame


def overview(df: DataFrame, target: str | None = None, spec: str = "", top: int = 12, **kw: Any) -> AxesArray:
    """A first look at a table in one figure: kx.overview(df), or kx.overview(df, target='survived').
    The title counts the rows and the columns of each type. Then the panels:

    - missing-ann, when anything is missing
    - heat-corr of the numeric columns, when there are 2 or more
    - one per column, in the table's order: count for text, categories, booleans and whole numbers with at most
      20 values (text sorted, most common first), hist for other numbers

    Skipped, and named under the title: constant columns, text with more than 20 values (ids, tickets, free text),
    dates, and the columns past top=.

    :param df: the table
    :param target: a column name. Its own panel then comes before the columns, each column is drawn with the kind
        target against it instead, and it is the last column of heat-corr
    :param spec: a theme and flags for every panel
    :param top: how many columns to draw at most
    :param kw: go to kx.grid (figsize=...)
    :returns: the flat array of axes; the figure is axs[0].figure
    :raises kx.SpecError: if the spec has a token that is wrong
    :raises ValueError: if target is not a column or cannot be drawn, or every column was skipped
    :raises TypeError: if df is not a dataframe, or is a lazy one
    """
    table = wrap(df)
    if not isinstance(table, nw.DataFrame):
        raise TypeError(f"kx.overview takes a dataframe (pandas, polars, ...), not {type(table).__name__}")
    if target is not None and target not in table.columns:
        raise ValueError(f"target={target!r} is not a column. Columns: {list(table.columns)}")
    if target is not None and (why := _kind(table.get_column(target))[1]):
        raise ValueError(f"target={target!r} cannot be drawn: it is {why}")
    kinds: dict[str, str] = {}
    skipped: list[str] = []
    for c in table.columns:
        kind, why = _kind(table.get_column(c))
        if why:
            skipped.append(f"{c} ({why})")
        elif c != target:
            kinds[c] = kind
    shown = list(kinds)[:top]
    if len(kinds) > top:
        skipped.append(f"{len(kinds) - top} past top={top}: {', '.join(map(str, list(kinds)[top:]))}")
    numeric = [c for c in shown if table.get_column(c).dtype.is_numeric()]
    if target is not None and table.get_column(target).dtype.is_numeric():
        numeric.append(target)
    panels: list[tuple[str, tuple[Any, ...], str]] = []
    if _gaps(table).any():
        panels.append(("missing values", (table,), "missing-ann"))
    if len(numeric) >= 2:
        panels.append(("correlation", (table.select(numeric),), "heat-corr"))
    if target is not None:
        panels.append((str(target), (table, target), _kind(table.get_column(target))[0]))
        # text tick labels broken into lines, as count-sort-wrap has them
        panels += [(str(c), (table, c, target), "target-wrap" if table.get_column(c).dtype == nw.String else "target")
                   for c in shown]
    else:
        panels += [(str(c), (table, c), kinds[c]) for c in shown]
    if not panels:
        raise ValueError("kx.overview found nothing to draw: every column was skipped (" + "; ".join(skipped) + ")")
    theme = parse(spec).theme if spec else None
    style = plt.style.context(["default", style_path(theme)]) if theme else contextlib.nullcontext()
    with style:
        axs = grid(len(panels), **kw)
        for ax, (title, args, kind) in zip(axs, panels, strict=True):
            plot(*args, spec="-".join([kind, *([spec] if spec else [])]), ax=ax, title=title)
        note = f"\nskipped: {'; '.join(skipped)}" if skipped else ""
        axs[0].figure.suptitle(_headline(table) + note)
    return axs


def _kind(s: nw.Series[Any]) -> tuple[str, str | None]:
    """The panel for a column, or why it is skipped."""
    levels = s.drop_nulls().n_unique()
    if s.dtype in (nw.Date, nw.Datetime, nw.Duration):
        return "", "dates"
    if levels <= 1:
        return "", "constant"
    if not s.dtype.is_numeric() and s.dtype != nw.Boolean and levels > MAX_LEVELS:
        return "", f"{levels} values"
    if s.dtype == nw.String:
        return "count-sort-wrap", None
    if s.dtype.is_float() or (s.dtype.is_numeric() and levels > MAX_LEVELS):
        return "hist", None
    return "count", None


def _headline(df: nw.DataFrame[Any]) -> str:
    """'500 rows, 8 columns: 4 numeric, 4 categorical; 3 with missing values'."""
    types = {"numeric": 0, "categorical": 0, "boolean": 0, "date": 0}
    for c in df.columns:
        dtype = df.get_column(c).dtype
        if dtype == nw.Boolean:
            types["boolean"] += 1
        elif dtype.is_numeric():
            types["numeric"] += 1
        elif dtype in (nw.Date, nw.Datetime, nw.Duration):
            types["date"] += 1
        else:
            types["categorical"] += 1
    kinds = ", ".join(f"{n} {t}" for t, n in types.items() if n)
    gaps = int(_gaps(df).any(axis=0).sum())
    return (f"{len(df)} rows, {len(df.columns)} columns: {kinds}"
            + (f"; {gaps} with missing values" if gaps else ""))
