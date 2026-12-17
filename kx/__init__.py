"""
kx: tiny matplotlib helper.

Token grammar for kx.plot(spec):   kind-theme-flag-flag-...
  kind  : line | step | area | band | scatter | bar | barh | lollipop | hist | kde | ridge | ecdf | box | violin
          | strip | errbar | qq | heat | crosstab | count | missing | nullmap | hexbin | pie | donut | waffle
          | radar | parallel | pair | cluster | mosaic | treemap | sunburst | target | joint
          | cm | roc | pr | calib | proba | thresh | gain | lift | pva | resid | imp | loss
          | lcurve | vcurve | elbow | embed | folds | shap
          | imgrid | meanimg | colorhist | imhist | segmask | saliency | miscls
          | acf | season | calendar
  theme : any file name in styles/
  flags : grid | leg | legout | tight | rot | wrap | logx | logy | logxy | symlogy | zero | eq | pct | si | facet
          and per kind: date mk endlab (line, step, area, band), date (scatter), ci (line, step, bar, barh),
          stack (area, bar, barh, count, hist), norm (area, count, hist), cum (hist),
          sort ann (bar, barh, lollipop, count, pie, donut, waffle, target),
          mean (hist, kde, ridge, ecdf, box, violin, strip), median (hist, kde, ridge, ecdf),
          ann (hist, kde, ecdf, box, violin, strip, errbar), sig (box, violin, errbar), std (errbar),
          nocb sym logc (scatter, heat, hexbin, cluster, joint), corr ann (heat, cluster),
          norm ann nocb logc (crosstab), ann all (missing), sort (nullmap), diag (scatter, hexbin, joint),
          fit (scatter, joint), norm ann nocb (cm), norm (proba), best (thresh, loss, elbow),
          nocb sym logc (resid), ann (mosaic, treemap, sunburst), raw (radar), mean (parallel), std (meanimg),
          hsv map (colorhist), hsv (imhist), ann nocb sym logc (embed), partial (acf),
          week sum mk endlab (season), sum nocb sym logc (calendar), sort ann paired (folds), nocb (shap).
          kx.grammar(kind) lists them.
by=    : group labels for x, one series per group (kde, ridge, ecdf, box, violin, strip, errbar, qq, count);
         for radar, parallel and pair a column of the table: kx.plot(df, 'radar', by='class')
images : image kinds take an (N, H, W[, C]) array or a list of arrays or file paths, labels as y:
         kx.plot(images, labels, 'imgrid')
facet= : with the flag facet, one panel per value of a column, on shared axes and one colour scale:
         kx.plot(df, 'pclass', 'port', 'crosstab-facet', facet='sex')
data   : a dataframe of any library narwhals reads (pandas, polars, pyarrow, ...) and column names, or arrays;
         kx.typing names the types: DataFrame, Series, Column.
time   : acf takes values in time order, or dates and values: kx.plot(df, 'date', 'temp', 'acf');
         season and calendar take dates and values: kx.plot(df, 'date', 'temp', 'calendar')
table  : heat, cluster, missing, nullmap, loss, folds, radar, parallel, pair take a whole DataFrame or 2-D array:
         kx.plot(df, 'heat-corr'); a dict or a Keras History works too: kx.plot(model.fit(...), 'loss')
shap   : SHAP values and feature values, or a shap.Explanation: kx.plot(explanation, 'shap')

Palettes (kx.use(theme, palette="okabe")): any file name in styles/palettes/
Colormaps (kx.use(theme, cmap="magma")):  kx.cmaps()
kx.register("brand", colors): a palette (cmap=True: a colormap) of your own for this session, then as above.
with kx.context(theme, ...): the same as kx.use, for one block only.
kx.save("fig.png"): saves to /kaggle/working on Kaggle, the current folder elsewhere.
kx.load("passengers"): a demo table (backend="polars" for polars); kx.load("shapes"): a dict of image arrays.
kx.datasets() lists them.
kx.missing(df): the share of missing values per column, the same as kx.plot(df, 'missing-ann').
kx.grid(5): a figure of 5 panels as a flat array of axes, for kx.plot(..., ax=).
kx.roc_auc(y_true, score) and kx.pr_ap(y_true, score): area under the ROC curve and average precision, in numpy.
kx.overview(df, target='survived'): a first look at a table: missing values, correlations, a panel per column.
kx.evaluate(y_true, score): a model report, the panels picked from the data (binary, multiclass or regression).
pos=   : the positive label for the binary kinds (roc, pr, calib, proba, thresh, gain, lift, target), kx.roc_auc,
         kx.pr_ap and kx.evaluate: kx.plot(y, score, 'roc', pos='died'); else 1/True, else the later label.
kx.embed(df, by='label'): the rows in 2-D (PCA; method='tsne' or 'umap' with pip install 'kx-plot[embed]').
kx.cramers(df): how strongly each pair of categorical columns goes together (Cramér's V), as a heat map.
kx.grammar("area") and kx.source("area") explain one kind; kx.parse(spec) shows how a spec is read.
"""
from __future__ import annotations

import glob
import importlib.metadata
import inspect
import os
import re
from typing import TYPE_CHECKING, Any

from matplotlib.axes import Axes

from . import _theme, typing
from ._cramers import cramers
from ._data import datasets, load
from ._deprecate import KxDeprecationWarning, warn
from ._embed import embed
from ._evaluate import evaluate
from ._grid import grid
from ._metrics import pr_ap, roc_auc
from ._overview import overview
from ._plot import plot
from ._save import save
from ._spec import COMMON, KINDS, Kind, Spec, SpecError, all_flags, parse
from ._theme import (
    cmaps,
    context,
    palette,
    palettes,
    register,
    show,
    themes,
    use,
)
from .typing import AxesArray, DataFrame, KindName

__all__ = ["KxDeprecationWarning", "Spec", "SpecError", "__version__", "cmaps", "context",
           "cramers", "datasets", "embed", "evaluate", "grammar", "grid", "load", "missing", "overview", "palette",
           "palettes", "parse", "plot", "pr_ap", "register", "roc_auc", "save", "show", "source", "themes", "typing",
           "use"]


def _version() -> str:
    """project.version from pyproject.toml, the only place it is written.

    """
    toml = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pyproject.toml")
    if os.path.isfile(toml):
        with open(toml) as f:
            m = re.search(r'^version\s*=\s*"([^"]+)"', f.read(), re.MULTILINE)
        if m:
            return m.group(1)
    try:
        return importlib.metadata.version("kx-plot")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


__version__ = _version()

_MOVED = {"styles": "themes", **dict.fromkeys(("BREWER_CMAPS", "BUILTIN_CMAPS", "VENDORED_CMAPS"), "cmaps")}


# hidden from type checkers, which would take any name on kx as found
if not TYPE_CHECKING:
    def __getattr__(name: str) -> Any:
        """The names that left kx for 1.0, with a warning: they work until 2.0."""
        if name not in _MOVED:
            raise AttributeError(f"module 'kx' has no attribute {name!r}")
        warn(f"kx.{name}", f"kx.{_MOVED[name]}()")
        return themes if name == "styles" else getattr(_theme, name)


def _kind(name: str) -> Kind:
    if name not in KINDS:
        raise ValueError(f"unknown kind {name!r}. Available: {sorted(KINDS)}")
    return KINDS[name]


def grammar(kind: KindName | None = None) -> None:
    """Print the valid tokens for kx.plot specs, or what one kind draws and the flags and keywords it takes.

    :param kind: the kind to explain; every token if not given
    :raises ValueError: if there is no such kind
    """
    if kind:
        k = _kind(kind)
        print(f"{k.name}: {k.doc}")
        _table("flags", k.flags)
        _table("keywords", {f"{w.name}={w.default!r}": w.text for w in k.keywords})
        _table("flags of every kind", COMMON)
        if k.takes_table:
            print("data : takes a dataframe (pandas, polars, ...) or 2-D array")
        if k.takes_by:
            print("by=  : group labels for x, one per group")
        if k.panels:
            print("axes : draws several panels; kx.plot returns them as a flat array")
        if k.projection:
            print(f"axes : {k.projection}; kx.plot swaps a given ax for {k.projection} axes in its place")
        return
    print("kind :", sorted(KINDS))
    print("theme:", themes())
    print("flags:", sorted(all_flags()))
    print("palettes (kx.use):", palettes())
    print("cmaps    (kx.use):", cmaps())


def _table(title: str, texts: dict[str, str]) -> None:
    """A title and a line per name with its text, the texts under each other; nothing for no names."""
    if texts:
        width = max(map(len, texts))
        print(f"{title}:", *(f"  {name:{width}}  {text}" for name, text in texts.items()), sep="\n")


def source(kind: KindName | None = None) -> None:
    """Print the code that draws one kind, or every file in this package.

    :param kind: the kind; every file if not given
    :raises ValueError: if there is no such kind
    """
    if kind:
        print(inspect.getsource(_kind(kind).draw))
        return
    here = os.path.dirname(os.path.abspath(__file__))
    for p in sorted(glob.glob(os.path.join(here, "**", "*.py"), recursive=True)):
        with open(p) as f:
            print(f"# ---------- kx/{os.path.relpath(p, here)} ----------\n{f.read()}")


def missing(df: DataFrame, spec: str = "", **kw: Any) -> Axes | AxesArray:
    """The share of missing values in each column, labelled: kx.plot(df, 'missing-ann-' + spec).
    kx.missing(df, 'dark-wrap') adds a theme and flags.

    :param df: the table
    :param spec: a theme and flags
    :param kw: go to kx.plot (title=, ax=, ...)
    :returns: the axes; with the flag facet, a flat array of them
    :raises kx.SpecError: if the spec has a token that is wrong
    :raises ValueError: if the table has no rows
    :raises TypeError: if df is a lazy frame
    """
    return plot(df, "-".join(["missing", "ann", *([spec] if spec else [])]), **kw)
