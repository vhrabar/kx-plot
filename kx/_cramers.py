"""kx.cramers: how strongly each pair of categorical columns goes together, as a heat map."""
from __future__ import annotations

from typing import Any, Literal, cast, overload

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from . import _stats
from ._deprecate import renamed
from ._frame import wrap
from ._plot import plot as draw
from ._util import options
from .typing import DataFrame

MAX_LEVELS = 20


@overload
def cramers(df: DataFrame, columns: list[str] | None = None, spec: str = "", cluster: bool = False,
            plot: Literal[True] = True, **kw: Any) -> Axes: ...
@overload
def cramers(df: DataFrame, columns: list[str] | None = None, spec: str = "", cluster: bool = False, *,
            plot: Literal[False], **kw: Any) -> pd.DataFrame: ...
@overload
def cramers(df: DataFrame, columns: list[str] | None = None, spec: str = "", cluster: bool = False,
            plot: bool = True, **kw: Any) -> Axes | pd.DataFrame: ...
@renamed(cols="columns")
def cramers(df: DataFrame, columns: list[str] | None = None, spec: str = "", cluster: bool = False,
            plot: bool = True, **kw: Any) -> Axes | pd.DataFrame:
    """Cramér's V (bias-corrected, 0 = independent, 1 = one fixes the other) for every pair of categorical
    columns, drawn with heat-ann on 0..1, the names turned (rot, tight): kx.cramers(df).

    :param df: the table
    :param columns: the columns to compare, else every one that is not a float and has at most 20 values (text,
        bool, small integers such as a class)
    :param spec: a theme and flags
    :param cluster: True puts the columns that go together side by side
    :param plot: False returns the matrix instead of drawing it
    :param kw: go to kx.plot (title=, ax=)
    :returns: the axes, or with plot=False the matrix as a pandas DataFrame
    :raises kx.SpecError: if the spec has a token that is wrong
    :raises ValueError: if columns names one the table does not have, or there are fewer than two to compare
    :raises TypeError: if df is a lazy frame
    """
    table = wrap(df)
    if columns is None:
        columns = [c for c in table.columns if not table.get_column(c).dtype.is_float()
                   and table.get_column(c).drop_nulls().n_unique() <= MAX_LEVELS]
    else:
        missing = [c for c in columns if c not in table.columns]
        if missing:
            raise ValueError(f"columns= names {missing}, which the table does not have. Columns: {list(table.columns)}")
    if len(columns) < 2:
        raise ValueError(f"Cramér's V compares pairs of categorical columns; found {list(columns)}. Pass columns=[...]")
    v = pd.DataFrame(np.nan, index=columns, columns=columns, dtype=float)
    for i, a in enumerate(columns):
        for b in columns[i:]:
            v.loc[a, b] = v.loc[b, a] = _stats.cramers_v(table.get_column(a), table.get_column(b))
    if cluster:
        far = (1 - v.fillna(0)).to_numpy(copy=True)
        np.fill_diagonal(far, 0)
        order = _stats.leaves(_stats.linkage(far, distances=True))
        v = v.iloc[order, order]
    if not plot:
        return v
    ax = cast("Axes", draw(v, "-".join(["heat", "ann", "rot", "tight", *([spec] if spec else [])]),
              **options({"cmap": "blues", "norm": mpl.colors.Normalize(0, 1), "fmt": "{:.2f}", **kw})))
    bar = ax.images[0].colorbar
    if bar is not None:
        bar.set_label("Cramér's V")
    return ax
