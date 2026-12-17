"""kx.embed: project a table or images to 2-D (PCA, t-SNE or UMAP) and plot it with the embed kind."""
from __future__ import annotations

from typing import Any, cast

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from numpy.typing import ArrayLike

from ._frame import wrap
from ._image import images
from ._plot import plot
from .typing import Column, DataFrame

METHODS = ("pca", "tsne", "umap")
NEEDS = {"tsne": ("sklearn.manifold", "TSNE", "scikit-learn"), "umap": ("umap", "UMAP", "umap-learn")}


def embed(data: DataFrame | ArrayLike, method: str = "pca", by: Column | str | None = None, spec: str = "",
          seed: int = 0, ax: Axes | None = None, title: str | None = None, **kw: Any) -> Axes:
    """kx.embed(df, by='label') or kx.embed(images, labels): the rows in 2-D, coloured by label.

    :param data: a dataframe (its numeric columns, standardised), a 2-D array of features, or images (an
        (N, H, W[, C]) array or a list, flattened; all one size)
    :param method: 'pca' (numpy, the explained variance in the axis labels), 'tsne' (scikit-learn) or 'umap'
        (umap-learn); the last two need pip install 'kx-plot[embed]'
    :param by: a label per row, or the name of a column, which is then left out of the features
    :param spec: a theme and flags: kx.embed(df, by='label', spec='dark-ann')
    :param seed: the random seed of t-SNE and UMAP
    :param ax: the axes to draw on, else a new figure
    :param title: the title
    :param kw: go to t-SNE or UMAP (perplexity=, n_neighbors=, ...)
    :returns: the axes; the coordinates are ax.embedding
    :raises kx.SpecError: if the spec has a token that is wrong
    :raises ValueError: if the method is unknown, by is not a column, or the data cannot be projected: a missing
        value, fewer than 3 rows, fewer than 2 features for PCA, no numeric column, or images of different sizes
    :raises TypeError: if by names a column but data is not a dataframe, data is a lazy frame, or 'pca' gets options
    :raises ImportError: if the method's library is not installed
    """
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; use one of {list(METHODS)}")
    if kw and method == "pca":
        raise TypeError(f"method='pca' takes no options, got {sorted(kw)}")
    features, by = _features(wrap(data), wrap(by))
    coords, names = _project(features, method, seed, kw)
    axes = cast("Axes", plot(pd.Series(coords[:, 0], name=names[0]), pd.Series(coords[:, 1], name=names[1]),
                spec="-".join(["embed", *([spec] if spec else [])]), by=by, ax=ax, title=title))
    # pyrefly: ignore[missing-attribute]
    axes.embedding = coords
    return axes


def _features(data: Any, by: ArrayLike | str | None) -> tuple[np.ndarray, ArrayLike | None]:
    """The rows as a float matrix to project, and by= as labels (a column name taken out of a table)."""
    if isinstance(data, nw.DataFrame):
        if isinstance(by, str):
            if by not in data.columns:
                raise ValueError(f"no column {by!r} in the DataFrame. Columns: {list(data.columns)}")
            data, by = data.drop(by), data.get_column(by)
        cols = [data.get_column(c) for c in data.columns if data.get_column(c).dtype.is_numeric()]
        if not cols:
            raise ValueError("kx.embed needs numeric columns to project; this table has none")
        values = np.column_stack([np.asarray(s.cast(nw.Float64).to_numpy(), dtype=float) for s in cols])
        spread = values.std(axis=0)
        # one unit per column
        values = (values - values.mean(axis=0)) / np.where(spread > 0, spread, 1)
    elif isinstance(by, str):
        raise TypeError(f"by={by!r} names a column, which needs a DataFrame: kx.embed(df, by={by!r})")
    elif isinstance(data, np.ndarray) and data.dtype != object and data.ndim == 2:
        values = data.astype(float)
    else:
        found = images(data)
        if len({im.shape for im in found}) > 1:
            raise ValueError("kx.embed compares images pixel by pixel; they need one size and one channel count")
        values = np.stack([im.ravel() for im in found])
    if not np.isfinite(values).all():
        raise ValueError("kx.embed needs every value; fill or drop the NaNs first (df.dropna())")
    if len(values) < 3:
        raise ValueError(f"kx.embed needs at least 3 rows, got {len(values)}")
    if by is not None and np.size(by) != len(values):
        raise ValueError(f"there are {len(values)} rows but {np.size(by)} labels")
    return values, by


def _project(values: np.ndarray, method: str, seed: int, kw: dict[str, Any]) -> tuple[np.ndarray, list[str]]:
    """2-D coordinates and the axis names."""
    if method == "pca":
        if values.shape[1] < 2:
            raise ValueError("PCA to 2-D needs at least 2 features")
        centred = values - values.mean(axis=0)
        u, s, vt = np.linalg.svd(centred, full_matrices=False)
        big = np.argmax(np.abs(vt[:2]), axis=1)
        signs = np.sign(vt[[0, 1], big])
        coords = u[:, :2] * s[:2] * signs
        share = s ** 2 / (s ** 2).sum()
        return coords, [f"PC{k + 1} ({share[k]:.0%})" for k in range(2)]
    module, cls, package = NEEDS[method]
    try:
        model = getattr(__import__(module, fromlist=[cls]), cls)
    except ImportError as err:
        raise ImportError(f"method={method!r} needs {package}: pip install 'kx-plot[embed]'") from err
    found = model(n_components=2, random_state=seed, **kw).fit_transform(values)
    name = "t-SNE" if method == "tsne" else "UMAP"
    return np.asarray(found, dtype=float), [f"{name} 1", f"{name} 2"]
