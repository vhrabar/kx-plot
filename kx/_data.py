"""Demo data that ships in data/."""
from __future__ import annotations

from typing import TYPE_CHECKING, Literal, cast, overload

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd

from . import _files
from .typing import ArraysName, DataFrame, DatasetName, TableName

if TYPE_CHECKING:
    import polars as pl

Backend = Literal["pandas", "polars", "pyarrow", "modin", "cudf"]


def datasets() -> list[DatasetName]:
    """List the names available to kx.load(): tables (CSV) and array sets (NPZ, such as images).

    :returns: the names, sorted
    """
    return cast("list[DatasetName]", sorted(_files.names("data", ".csv") + _files.names("data", ".npz")))


@overload
def load(name: ArraysName, backend: Backend = "pandas") -> dict[str, np.ndarray]: ...
@overload
def load(name: TableName, backend: Literal["pandas"] = "pandas") -> pd.DataFrame: ...
@overload
def load(name: TableName, backend: Literal["polars"]) -> pl.DataFrame: ...
@overload
def load(name: TableName, backend: Backend) -> DataFrame: ...
@overload
def load(name: DatasetName, backend: Backend = "pandas") -> DataFrame | dict[str, np.ndarray]: ...
def load(name: DatasetName, backend: Backend = "pandas") -> DataFrame | dict[str, np.ndarray]:
    """Demo data: kx.load('passengers') is a table, images = kx.load('shapes')['images'] an array from a set.

    :param name: one of kx.datasets()
    :param backend: the dataframe library of a table, such as 'polars' or 'pyarrow' (installed separately), with the
        gaps as nulls; a set of arrays stays a dict
    :returns: a dataframe, or a dict of arrays
    :raises ValueError: if there is no such dataset
    :raises ImportError: if the backend is not installed
    """
    if name not in datasets():
        raise ValueError(f"unknown dataset {name!r}. Available: {datasets()}")
    if name in _files.names("data", ".npz"):
        with np.load(_files.path("data", f"{name}.npz"), allow_pickle=False) as arrays:
            return dict(arrays)
    df = pd.read_csv(_files.path("data", f"{name}.csv"))
    if backend == "pandas":
        return df
    columns = {c: [None if gap else v for v, gap in zip(df[c].tolist(), df[c].isna(), strict=True)]
               if df[c].isna().any() else df[c].to_numpy() for c in df.columns}
    try:
        return nw.to_native(nw.from_dict(columns, backend=backend))
    except ModuleNotFoundError as err:
        raise ImportError(f"backend={backend!r} needs {backend}: pip install {backend}") from err
