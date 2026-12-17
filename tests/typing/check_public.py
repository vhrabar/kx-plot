"""User code for the type checkers, not pytest: the public calls give the types that kx promises."""
from typing import assert_type

import numpy as np
import pandas as pd
import polars as pl
from matplotlib.axes import Axes

import kx
from kx.typing import AxesArray

df = kx.load("passengers")
assert_type(df, pd.DataFrame)
assert_type(kx.load("passengers", backend="polars"), pl.DataFrame)
assert_type(kx.load("shapes"), dict[str, np.ndarray])

assert_type(kx.plot(df, "age", "hist"), Axes | AxesArray)
assert_type(kx.plot([1, 2], [3, 4], spec="line-dark"), Axes | AxesArray)
assert_type(kx.missing(df), Axes | AxesArray)
assert_type(kx.overview(df, target="survived"), AxesArray)
assert_type(kx.evaluate([0, 1], [0.1, 0.9]), AxesArray)
assert_type(kx.grid(4), AxesArray)
assert_type(kx.embed(df, by="survived"), Axes)
assert_type(kx.cramers(df), Axes)
assert_type(kx.cramers(df, plot=False), pd.DataFrame)

assert_type(kx.parse("hist-dark"), kx.Spec)
assert_type(kx.palette("okabe"), list[str])
assert_type(kx.roc_auc([0, 1], [0.1, 0.9]), float)

# a shipped name, or any string: kx.register adds more
name: str = "brand"
kx.use("dark", palette="okabe", cmap="magma")
kx.use("dark", palette=name)
with kx.context("paper", figure__figsize=(8, 4)):
    pass
