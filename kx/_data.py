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
    """List the names available to kx.load(): tables (CSV) and array sets (NPZ, such as images)."""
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
    """Read data/<name>.csv as a DataFrame, or data/<name>.npz as a dict of arrays:
    images = kx.load('shapes')['images']. backend= reads a table into another dataframe library that kx takes,
    such as 'polars' or 'pyarrow' (installed separately), with the gaps as nulls; a dict of arrays stays one."""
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
