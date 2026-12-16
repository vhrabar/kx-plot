"""
The types in kx's signatures: the data it takes, the axes it returns, and the names it ships.
"""
import numpy as np
from narwhals.typing import IntoDataFrame, IntoSeries
from numpy.typing import ArrayLike, NDArray

from ._names import ArraysName, CmapName, DatasetName, KindName, PaletteName, TableName, ThemeName

__all__ = ["ArraysName", "AxesArray", "CmapName", "Column", "DataFrame", "DatasetName", "KindName",
           "PaletteName", "Series", "TableName", "ThemeName"]

DataFrame = IntoDataFrame
"""A dataframe of any library narwhals supports: pandas, polars, pyarrow, modin, cuDF, ..."""

Series = IntoSeries
"""One column of any of those libraries: a pandas or polars ``Series``, a pyarrow ``ChunkedArray``, ..."""

Column = Series | ArrayLike
"""One column of data: a ``Series``, a numpy array or a list."""

AxesArray = NDArray[np.object_]
"""A flat array of matplotlib ``Axes``, one per panel."""
