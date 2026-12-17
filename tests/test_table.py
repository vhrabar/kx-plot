"""Table and 2-D kinds: heat, crosstab, missing, nullmap, hexbin, pair, cluster, mosaic, treemap, sunburst,
target, joint."""
from collections.abc import Callable

import matplotlib as mpl
import numpy as np
import pandas as pd
import pytest
from helpers import PASSENGERS, _drawn, _same, _to_polars
from matplotlib.axes import Axes
from matplotlib.colors import to_hex

import kx
import kx._stats
from kx.kinds.table import _hierarchy, squarify

# ---------- table kinds ----------
HEAT = pd.DataFrame({"a": [1.0, 2, 3], "b": [4.0, 5, 6], "c": [9.0, 7, 8]}, index=["r1", "r2", "r3"])


def test_heat_draws_the_frame_with_its_labels() -> None:
    ax = kx.plot(HEAT, "heat")
    im = ax.images[0]
    assert im.get_array().shape == HEAT.shape
    assert (im.get_array() == HEAT.to_numpy()).all()
    assert [t.get_text() for t in ax.get_xticklabels()] == ["a", "b", "c"]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["r1", "r2", "r3"]
    assert len(ax.figure.axes) == 2             # the colorbar


def test_heat_takes_a_2d_array() -> None:
    ax = kx.plot(np.arange(6).reshape(2, 3), "heat")
    assert ax.images[0].get_array().shape == (2, 3)
    assert [t.get_text() for t in ax.get_xticklabels()] == ["0", "1", "2"]


def test_heat_corr_is_symmetric_from_minus_one_to_one() -> None:
    p = kx.load("passengers")
    ax = kx.plot(p, "heat-corr")
    r = ax.images[0].get_array()
    assert r.shape == (4, 4)                    # the numeric columns only
    assert np.allclose(r, r.T)
    assert np.allclose(np.diag(r), 1)
    assert ax.images[0].get_clim() == (-1, 1)
    assert ax.images[0].get_cmap().name == "rdbu"
    assert ax.figure.axes[1].get_ylabel() == "r"
    assert kx.plot(p, "heat-corr-sym").images[0].get_clim() == (-1, 1)


def test_heat_ann_writes_every_cell_in_contrasting_ink() -> None:
    ax = kx.plot(HEAT, "heat-ann", cmap="greys")
    texts = ax.texts
    assert len(texts) == HEAT.size
    assert texts[0].get_text() == "1"
    assert texts[0].get_color() == "black"      # lowest value: white cell on greys
    assert texts[2].get_color() == "white"      # 9, the highest: black cell


def test_heat_ann_keeps_three_digits_and_corr_two_decimals() -> None:
    texts = [t.get_text() for t in kx.plot(HEAT * 40, "heat-ann").texts]
    assert texts[:3] == ["40", "160", "360"]    # not 1.6e+02
    corr = [t.get_text() for t in kx.plot(HEAT, "heat-corr-ann").texts]
    assert corr[0] == "1.00"
    assert all(len(t.lstrip("-")) == 4 for t in corr)


def test_heat_colour_flags() -> None:
    lo, hi = kx.plot(HEAT - 5, "heat-sym").images[0].get_clim()
    assert lo == -hi == -4
    assert isinstance(kx.plot(HEAT, "heat-logc").images[0].norm, mpl.colors.LogNorm)
    assert len(kx.plot(HEAT, "heat-nocb").figure.axes) == 1


@pytest.mark.parametrize(("spec", "data", "match"), [
    ("heat-corr-logc", HEAT, "do not go together"),
    ("heat-logc", HEAT - 5, "needs z > 0"),
    ("heat", HEAT.assign(g=["x", "y", "z"]), r"columns \['g'\] are not"),
])
def test_heat_errors(spec: str, data: pd.DataFrame, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        kx.plot(data, spec)


def test_crosstab_counts_match_pandas() -> None:
    ax = kx.plot(PASSENGERS, "sex", "pclass", "crosstab-ann")
    want = pd.crosstab(PASSENGERS.pclass, PASSENGERS.sex)
    assert (ax.images[0].get_array() == want.to_numpy()).all()
    assert [t.get_text() for t in ax.get_xticklabels()] == ["female", "male"]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["1", "2", "3"]
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("sex", "pclass")
    assert [t.get_text() for t in ax.texts] == [str(v) for v in want.to_numpy().ravel()]
    assert ax.figure.axes[1].get_ylabel() == "count"


def test_crosstab_norm_gives_shares_within_each_x() -> None:
    ax = kx.plot(PASSENGERS, "pclass", "deck", "crosstab-norm-ann")
    shares = ax.images[0].get_array()
    assert np.allclose(shares.sum(axis=0), 1)
    assert all(t.get_text().endswith("%") for t in ax.texts)
    cb = ax.figure.axes[1]
    assert cb.get_ylabel() == "share"
    assert isinstance(cb.yaxis.get_major_formatter(), mpl.ticker.PercentFormatter)


def test_crosstab_logc_leaves_empty_pairs_blank() -> None:
    x, y = ["a", "a", "b"], ["u", "v", "u"]     # (b, v) never occurs
    ax = kx.plot(x, y, "crosstab-logc-ann-nocb")
    assert np.ma.is_masked(ax.images[0].get_array()[1, 1])
    assert len(ax.texts) == 3
    assert len(ax.figure.axes) == 1


@pytest.mark.parametrize(("call", "match"), [
    (lambda: kx.plot(PASSENGERS, "sex", spec="crosstab"), "needs both x and y"),
    (lambda: kx.plot(PASSENGERS, "sex", "pclass", "port", "crosstab"), "takes no z"),
])
def test_crosstab_errors(call: Callable[[], Axes], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        call()


def test_missing_shows_columns_with_nans_most_missing_on_top() -> None:
    ax = kx.plot(PASSENGERS, "missing")
    assert [t.get_text() for t in ax.get_yticklabels()] == ["deck", "age", "port"]
    assert ax.yaxis_inverted()                      # deck, the first label, is drawn on top
    want = PASSENGERS.isna().mean()
    assert [p.get_width() for p in ax.patches] == pytest.approx([want.deck, want.age, want.port])
    assert isinstance(ax.xaxis.get_major_formatter(), mpl.ticker.PercentFormatter)


def test_missing_all_and_ann() -> None:
    ax = kx.plot(PASSENGERS, "missing-all-ann")
    labels = [t.get_text() for t in ax.get_yticklabels()]
    assert len(labels) == PASSENGERS.shape[1]
    assert labels[:3] == ["deck", "age", "port"]
    assert labels[3:] == ["fare", "sex", "pclass", "ticket_type", "survived"]   # ties keep column order
    texts = [t.get_text() for t in ax.texts]
    assert texts[0] == f"{PASSENGERS.deck.isna().mean():.1%}"
    assert all(t.endswith("%") for t in texts)


def test_missing_without_nans_says_so() -> None:
    ax = kx.plot(HEAT, "missing-ann")
    assert not ax.patches
    assert [t.get_text() for t in ax.texts] == ["no missing values"]


def _bars_and_texts(ax: Axes) -> tuple:
    return ([t.get_text() for t in ax.get_yticklabels()], [p.get_width() for p in ax.patches],
            [t.get_text() for t in ax.texts])


def test_missing_shortcut_is_the_long_form() -> None:
    assert _bars_and_texts(kx.missing(PASSENGERS)) == _bars_and_texts(kx.plot(PASSENGERS, "missing-ann"))
    assert "missing" in kx.__all__


def test_missing_shortcut_passes_theme_flags_and_keywords() -> None:
    ax = kx.missing(PASSENGERS, "dark-all-wrap", title="gaps", color="red")
    assert len(ax.patches) == PASSENGERS.shape[1]
    assert ax.get_title() == "gaps"
    assert to_hex(ax.patches[0].get_facecolor()) == "#ff0000"
    assert to_hex(ax.get_facecolor()) == "#111418"          # the dark theme, for this plot only
    with pytest.raises(ValueError, match="unknown tokens"):
        kx.missing(PASSENGERS, "dakr")


def test_nullmap_image_is_where_the_nans_are() -> None:
    ax = kx.plot(PASSENGERS, "nullmap")
    im = ax.images[0]
    assert (im.get_array() == PASSENGERS.isna().to_numpy()).all()
    assert [t.get_text() for t in ax.get_xticklabels()] == list(PASSENGERS.columns)
    assert len(ax.get_yticks()) <= 12           # row positions, not 500 ticks
    assert im.get_interpolation() == "nearest"
    assert ax.get_aspect() == "auto"


def test_nullmap_sort_puts_most_missing_rows_first_and_groups_patterns() -> None:
    gaps = kx.plot(PASSENGERS, "nullmap-sort").images[0].get_array().astype(bool)
    counts = gaps.sum(axis=1)
    assert (np.diff(counts) <= 0).all()
    assert sorted(map(tuple, gaps)) == sorted(map(tuple, PASSENGERS.isna().to_numpy()))   # the same rows
    patterns = [tuple(r) for r in gaps]
    runs = [p for i, p in enumerate(patterns) if i == 0 or p != patterns[i - 1]]
    assert len(runs) == len(set(patterns))      # each pattern is one block


def test_nullmap_colours_follow_theme_and_palette() -> None:
    with kx.context("dark", palette=["#e9c46a", "#264653"]):
        ax = kx.plot(PASSENGERS, "nullmap")
        cmap = ax.images[0].get_cmap()
        assert to_hex(cmap(0.0)) == to_hex(ax.get_facecolor())     # present: the background
        assert to_hex(cmap(1.0)) == "#e9c46a"                       # missing: the first palette colour
    assert ax.images[0].get_clim() == (0, 1)


def test_nullmap_without_nans_is_all_background() -> None:
    im = kx.plot(HEAT, "nullmap").images[0]
    assert not im.get_array().any()
    assert to_hex(im.to_rgba(im.get_array())[0, 0]) == to_hex(im.get_cmap()(0.0))


CLUMPS = pd.DataFrame({"x": [0, 0, 0, 10, 10, np.nan], "y": [0, 0, 0, 10, 10, 5],
                       "heat": [1, 2, 3, 4, 6, 100]})       # two clumps of points, and a row with a NaN


def test_hexbin_counts_points_per_hexagon() -> None:
    cloud = kx.load("cloud")
    ax = kx.plot(cloud, "x", "y", "hexbin", gridsize=10)
    assert ax.collections[0].get_array().sum() == len(cloud)
    assert ax.figure.axes[1].get_ylabel() == "count"
    counts = kx.plot(CLUMPS, "x", "y", "hexbin").collections[0].get_array()
    assert sorted(counts) == [2, 3]                 # the NaN row is left out, empty cells are not drawn


def test_hexbin_z_is_the_mean_per_hexagon() -> None:
    ax = kx.plot(CLUMPS, "x", "y", "heat", "hexbin")
    assert sorted(ax.collections[0].get_array()) == [2, 5]
    assert ax.figure.axes[1].get_ylabel() == "heat"


def test_hexbin_colour_flags() -> None:
    cloud = kx.load("cloud")
    ax = kx.plot(cloud, "x", "y", "hexbin-logc-nocb")
    assert isinstance(ax.collections[0].norm, mpl.colors.LogNorm)
    assert ax.collections[0].get_array().sum() == len(cloud)       # counts, not log10 counts
    assert len(ax.figure.axes) == 1
    lo, hi = kx.plot(cloud, "x", "y", "z", "hexbin-sym").collections[0].get_clim()
    assert lo == -hi


@pytest.mark.parametrize(("spec", "cols", "match"), [
    ("hexbin-logc", ("x", "y", "z"), "needs z > 0"),
    ("hexbin-sym", ("x", "y"), "counts are never below 0"),
    ("hexbin", ("x",), "needs both x and y"),
])
def test_hexbin_errors(spec: str, cols: tuple[str, ...], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        kx.plot(kx.load("cloud"), *cols, spec)


# ---------- pair ----------
EMBEDDING = kx.load("embedding")
FOUR = ["x", "y", "size", "f0"]


def _offsets(ax: Axes) -> list[np.ndarray]:
    return [c.get_offsets() for c in ax.collections]


def test_pair_scatters_off_the_diagonal_one_colour_per_group() -> None:
    axs = kx.plot(EMBEDDING, "pair", by="label", columns=FOUR)
    assert isinstance(axs, np.ndarray)
    assert axs.shape == (16,)
    groups = sorted(EMBEDDING.label.unique())
    below = axs[2 * 4 + 1]                                   # row size, column y
    assert len(below.collections) == len(groups)
    alpha = EMBEDDING[EMBEDDING.label == groups[0]]
    assert np.array_equal(_offsets(below)[0], alpha[["y", "size"]].to_numpy())
    assert len({to_hex(c.get_facecolor()[0]) for c in below.collections}) == len(groups)
    for i in range(4):
        assert not axs[i * 5].collections                     # the diagonal holds densities, not points


def test_pair_diagonal_density_per_group_on_an_inset_sharing_x() -> None:
    axs = kx.plot(EMBEDDING, "pair", by="label", columns=FOUR)
    diag = axs[0]
    inset = diag.child_axes[0]
    assert len(inset.lines) == EMBEDDING.label.nunique()
    assert inset.get_shared_x_axes().joined(inset, diag)
    lo, hi = diag.get_xlim()
    assert all(lo <= ln.get_xdata().min() and ln.get_xdata().max() <= hi for ln in inset.lines)
    assert inset.get_ylim()[0] == 0
    assert diag.get_ylim() == axs[1].get_ylim()                # the diagonal keeps its row's y, for the labels


def test_pair_shares_x_down_columns_and_y_along_rows_labels_outside() -> None:
    axs = kx.plot(EMBEDDING, "pair", columns=FOUR).reshape(4, 4)
    for r in range(4):
        for c in range(4):
            assert axs[r, c].get_shared_x_axes().joined(axs[r, c], axs[0, c])
            assert axs[r, c].get_shared_y_axes().joined(axs[r, c], axs[r, 0 if r else 1])
    assert [a.get_xlabel() for a in axs[-1]] == FOUR
    assert [a.get_ylabel() for a in axs[:, 0]] == FOUR
    assert not any(a.get_xlabel() or a.get_ylabel() for a in axs[:-1, 1:].ravel())


def test_pair_takes_numeric_columns_and_legends_groups_beside() -> None:
    axs = kx.plot(PASSENGERS, "pair", by="sex", title="passengers")
    assert [a.get_xlabel() for a in axs[-4:]] == ["age", "fare", "pclass", "survived"]
    legend = axs[3].get_legend()
    assert [t.get_text() for t in legend.get_texts()] == ["female", "male"]
    assert legend.get_title().get_text() == "sex"
    assert all(h.get_alpha() == 1 for h in legend.legend_handles)
    fig = axs[0].figure
    assert fig.get_suptitle() == "passengers"
    assert fig.get_figwidth() > fig.get_figheight() >= 4 * 1.8    # sized to the matrix, room for the legend
    assert kx.plot(PASSENGERS, "pair")[3].get_legend() is None


def test_pair_in_a_grid_cell_keeps_the_figure() -> None:
    left, right = kx.grid(2)
    fig = left.figure
    size = tuple(fig.get_size_inches())
    axs = kx.plot(EMBEDDING, "pair", columns=["x", "y"], ax=right)
    assert tuple(fig.get_size_inches()) == size
    assert len(fig.axes) == 1 + 4
    assert all(a.get_subplotspec().get_topmost_subplotspec() == right.get_subplotspec() for a in axs)


def test_pair_constant_column_draws_no_density() -> None:
    frame = pd.DataFrame({"a": [1.0, 2, 3, 4], "b": [5.0, 5, 5, 5]})
    axs = kx.plot(frame, "pair")
    assert len(axs[0].child_axes[0].lines) == 1
    assert not axs[3].child_axes[0].lines


@pytest.mark.parametrize(("frame", "kw", "match"), [
    (EMBEDDING, {"columns": ["x", "nope"]}, r"columns= names \['nope'\]"),
    (EMBEDDING, {"columns": ["x", "label"]}, r"columns= \['label'\] are not"),
    (EMBEDDING[["x", "label"]], {}, "at least 2 numeric columns"),
    (EMBEDDING, {}, "13 numeric columns is 169 panels"),
])
def test_pair_errors(frame: pd.DataFrame, kw: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        kx.plot(frame, "pair", **kw)


# ---------- cluster ----------
MEANS = EMBEDDING.groupby("label")[[f"f{k}" for k in range(6)]].mean()


def _labels(axis: mpl.axis.Axis) -> list[str]:
    return [t.get_text() for t in axis.get_majorticklabels()]


def test_cluster_orders_rows_and_columns_by_their_linkage() -> None:
    *_, cells = kx.plot(MEANS, "cluster")
    values = MEANS.to_numpy()
    rows = kx._stats.leaves(kx._stats.linkage(values))
    cols = kx._stats.leaves(kx._stats.linkage(values.T))
    assert _labels(cells.yaxis) == [MEANS.index[i] for i in rows]
    assert _labels(cells.xaxis) == [MEANS.columns[j] for j in cols]
    assert np.array_equal(cells.images[0].get_array(), values[np.ix_(rows, cols)])
    assert cells.yaxis.get_ticks_position() == "right"           # the left side is the tree's


def test_cluster_trees_have_one_join_per_merge_on_the_cells() -> None:
    top, left, cells = kx.plot(MEANS, "cluster")
    (cols,), (rows,) = top.collections, left.collections
    assert len(cols.get_segments()) == MEANS.shape[1] - 1
    assert len(rows.get_segments()) == len(MEANS) - 1
    ends = np.concatenate(cols.get_segments())
    assert set(ends[ends[:, 1] == 0, 0]) == set(range(MEANS.shape[1]))   # every leaf sits on a column centre
    ends = np.concatenate(rows.get_segments())
    assert set(ends[ends[:, 0] == 0, 1]) == set(range(len(MEANS)))
    assert top.get_shared_x_axes().joined(top, cells)
    assert left.get_shared_y_axes().joined(left, cells)
    assert not top.axison
    assert not left.axison


def test_cluster_corr_one_symmetric_order_with_r_colorbar() -> None:
    frame = EMBEDDING.select_dtypes("number")
    *_, cells = kx.plot(frame, "cluster-corr-ann")
    r = frame.corr().to_numpy()
    order = kx._stats.leaves(kx._stats.linkage(1 - np.abs(r), distances=True))
    assert _labels(cells.xaxis) == _labels(cells.yaxis) == [frame.columns[i] for i in order]
    shown = cells.images[0].get_array()
    assert np.allclose(shown, shown.T)
    assert cells.images[0].norm.vmin == -1
    assert len(cells.texts) == frame.shape[1] ** 2
    bar = cells.images[0].colorbar
    assert bar.ax.get_ylabel() == "r"
    assert bar.ax.get_position().x1 < cells.get_position().x0   # in the corner, left of the cells


def test_cluster_nocb_and_method_and_title_over_the_block() -> None:
    top, _, cells = kx.plot(MEANS, "cluster-nocb", method="ward", title="means")
    assert len(cells.figure.axes) == 3
    assert top.get_title() == ""
    assert cells.figure.get_suptitle() == "means"
    ward = kx._stats.leaves(kx._stats.linkage(MEANS.to_numpy(), "ward"))
    assert _labels(cells.yaxis) == [MEANS.index[i] for i in ward]
    _, grid_cell = kx.grid(2)
    axs = kx.plot(MEANS, "cluster", title="cell", ax=grid_cell)
    assert axs[0].get_title() == "cell"                          # in a bigger figure: over the top tree


def test_cluster_one_row_keeps_its_place() -> None:
    top, left, cells = kx.plot(MEANS.iloc[:1], "cluster")
    assert _labels(cells.yaxis) == [MEANS.index[0]]
    assert not left.collections
    assert len(top.collections[0].get_segments()) == MEANS.shape[1] - 1


@pytest.mark.parametrize(("frame", "kw", "match"), [
    (EMBEDDING, {}, r"columns \['label', 'group'\] are not"),
    (MEANS.where(MEANS > 0), {}, "fill or drop the NaNs"),
    (MEANS, {"method": "median"}, "unknown method"),
])
def test_cluster_errors(frame: pd.DataFrame, kw: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        kx.plot(frame, "cluster", **kw)


# ---------- mosaic ----------
def _tiles(ax: Axes) -> list[mpl.patches.Rectangle]:
    """The drawn tiles, without the empty legend handles."""
    return [p for p in ax.patches if p.get_height() > 0 or p.get_width() > 0]


def test_mosaic_widths_follow_x_and_heights_y_within_x() -> None:
    x = ["a"] * 6 + ["b"] * 2
    y = ["u", "u", "v", "v", "v", "v", "u", "v"]
    ax = kx.plot(x, y, "mosaic")
    a_u, a_v, b_u, b_v = _tiles(ax)
    gap = kx.kinds.table.GAP
    assert a_u.get_width() / b_u.get_width() == pytest.approx(3)          # a is 6 rows, b is 2
    assert a_u.get_width() + b_u.get_width() == pytest.approx(1 - gap)
    assert a_v.get_height() / a_u.get_height() == pytest.approx(2)        # within a: 4 v, 2 u
    assert b_v.get_height() == pytest.approx(b_u.get_height())
    assert a_u.get_y() > a_v.get_y()                                      # the first y on top
    assert to_hex(a_u.get_facecolor()) == to_hex(b_u.get_facecolor()) != to_hex(a_v.get_facecolor())
    assert [t.get_text() for t in ax.get_xticklabels()] == ["a", "b"]
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["u", "v"]


def test_mosaic_tile_areas_are_counts() -> None:
    ax = kx.plot(PASSENGERS, "pclass", "sex", "mosaic-ann")
    counts = pd.crosstab(PASSENGERS.pclass, PASSENGERS.sex).to_numpy().ravel()
    areas = np.array([p.get_width() * p.get_height() for p in _tiles(ax)])
    assert areas / areas.sum() == pytest.approx(counts / counts.sum(), rel=0.1)   # gaps bend it a little
    assert [t.get_text() for t in ax.texts] == [f"{c:g}" for c in counts]
    assert all(t.get_color() in ("black", "white") for t in ax.texts)
    assert ax.get_xlabel() == "pclass"
    assert ax.get_legend().get_title().get_text() == "sex"


def test_mosaic_z_splits_tiles_in_shades_of_the_y_colour() -> None:
    ax = kx.plot(PASSENGERS, "pclass", "sex", "survived", spec="mosaic")
    tiles = _tiles(ax)
    assert len(tiles) == 3 * 2 * 2
    first, second = tiles[:2]                                             # pclass 1, female, survived 0 and 1
    assert first.get_y() == second.get_y()
    assert second.get_x() > first.get_x()
    want = pd.crosstab([PASSENGERS.pclass, PASSENGERS.sex], PASSENGERS.survived).iloc[0]
    assert first.get_width() / second.get_width() == pytest.approx(want[0] / want[1])
    assert first.get_facecolor() != second.get_facecolor()
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["female / 0", "female / 1", "male / 0",
                                                                   "male / 1"]
    assert ax.get_legend().get_title().get_text() == "sex / survived"


def test_mosaic_counts_nan_and_leaves_slivers_unlabelled() -> None:
    ax = kx.plot(PASSENGERS, "port", "sex", "survived", spec="mosaic-ann")
    assert [t.get_text() for t in ax.get_xticklabels()][-1] == "NaN"
    assert all(p.get_width() >= 0 for p in ax.patches)                   # a thin column never goes negative
    labelled = {t.get_text() for t in ax.texts}
    assert {"144", "73", "10"} <= labelled
    filled = [p for p in _tiles(ax) if p.get_width() * p.get_height() > 0]
    assert len(ax.texts) < len(filled)                                   # the NaN column's slivers stay bare


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_mosaic_keeps_an_unused_level_as_an_empty_column(backend: str) -> None:
    df = pd.DataFrame({"x": pd.Categorical(["a", "a", "b", "c"], categories=["a", "b", "z", "c"]),
                       "y": ["u", "v", "u", "v"]})
    ax = kx.plot(df if backend == "pandas" else _to_polars(df), "x", "y", "mosaic")
    assert [t.get_text() for t in ax.get_xticklabels()] == ["a", "b", "z", "c"]
    tiles = _tiles(ax)
    assert len(tiles) == 4
    assert all(np.isfinite([p.get_x(), p.get_y(), p.get_width(), p.get_height()]).all() for p in tiles)
    a, _, b, c = tiles
    assert a.get_width() == pytest.approx(2 * b.get_width()) == pytest.approx(2 * c.get_width())


def _shown(ax: Axes) -> list[str]:
    """The x tick labels that are visible once the figure is drawn."""
    ax.figure.canvas.draw()
    return [t.get_text() for t in ax.get_xticklabels() if t.get_visible()]


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_mosaic_drops_the_label_of_a_thin_column_that_would_overlap(backend: str) -> None:
    df = PASSENGERS if backend == "pandas" else _to_polars(PASSENGERS)
    ax = kx.plot(df, "port", "pclass", "mosaic")
    ax.figure.set_size_inches(4, 3)
    assert _shown(ax) == ["Cherbourg", "Southampton", "NaN"]
    # decided at each draw: a wider figure has room for all
    ax.figure.set_size_inches(14, 3)
    assert _shown(ax) == ["Cherbourg", "Queenstown", "Southampton", "NaN"]
    ax = kx.plot(df, "port", "pclass", "mosaic-rot")
    ax.figure.set_size_inches(4, 3)
    assert len(_shown(ax)) == 4


def test_clear_shades_towards_white_with_lines_between_the_tiles() -> None:
    kx.use("clear")
    first, second = _tiles(kx.plot(PASSENGERS, "pclass", "sex", "survived", spec="mosaic"))[:2]
    assert np.all(np.array(second.get_facecolor()[:3]) > first.get_facecolor()[:3])
    assert _tiles(kx.plot(PASSENGERS, "pclass", "sex", "treemap"))[0].get_edgecolor() == (1, 1, 1, 1)


def test_mosaic_alone_keeps_its_legend_and_in_a_grid_leaves_the_layout() -> None:
    ax = kx.plot(["a", "b"], ["u", "v"], "mosaic")
    assert ax.figure.get_layout_engine() is not None
    left, _ = kx.grid(2)
    engine = left.figure.get_layout_engine()
    kx.plot(["a", "b"], ["u", "v"], "mosaic", ax=left)
    assert left.figure.get_layout_engine() is engine


def test_mosaic_errors() -> None:
    with pytest.raises(ValueError, match="x has 2 values but y has 3"):
        kx.plot(["a", "b"], ["u", "v", "w"], "mosaic")
    with pytest.raises(ValueError, match="y has 2 values but z has 1"):
        kx.plot(["a", "b"], ["u", "v"], ["p"], "mosaic")


# ---------- treemap and sunburst ----------

@pytest.mark.parametrize("box", [(0, 0, 1, 1), (0.2, 0.1, 3, 0.5)])
def test_squarify_tiles_the_box_with_areas_in_proportion(box: tuple[float, ...]) -> None:
    sizes = [6, 6, 4, 3, 2, 2, 1]
    rects = squarify(sizes, *box)
    x0, y0, w, h = box
    areas = [r[2] * r[3] for r in rects]
    assert areas == pytest.approx([s * w * h / sum(sizes) for s in sizes])
    assert sum(areas) == pytest.approx(w * h)                      # no gaps, so no overlaps either
    for rx, ry, rw, rh in rects:
        assert x0 - 1e-9 <= rx
        assert rx + rw <= x0 + w + 1e-9
        assert y0 - 1e-9 <= ry
        assert ry + rh <= y0 + h + 1e-9
    worst = max(max(r[2] / r[3], r[3] / r[2]) for r in rects)
    strips = [(w * size / sum(sizes), h) for size in sizes]        # the plain layout, side by side
    assert worst <= max(max(a / b, b / a) for a, b in strips) + 1e-9   # never worse than strips
    if w == h:
        assert worst < 5                                           # in a square, strips run 24 to 1


def test_hierarchy_counts_largest_first_and_drops_empty_branches() -> None:
    tree = _hierarchy(PASSENGERS.pclass, PASSENGERS.sex, None)
    assert [n for n, _, _ in tree] == ["3", "1", "2"]
    assert [c for _, c, _ in tree] == list(PASSENGERS.pclass.value_counts())
    for _, count, children in tree:
        assert sum(c for _, c, _ in children) == count
        assert [c for _, c, _ in children] == sorted((c for _, c, _ in children), reverse=True)
    assert _hierarchy(["a", "a", "b"], ["u", "u", "v"], None) == [("a", 2, [("u", 2, [])]), ("b", 1, [("v", 1, [])])]


def test_treemap_areas_are_leaf_counts_and_colours_follow_x() -> None:
    ax = kx.plot(PASSENGERS, "pclass", "sex", spec="treemap-ann")
    tiles = [p for p in ax.patches if p.get_width() > 0]
    assert len(tiles) == 3 + 6                                     # 3 classes, 2 sexes each
    tree = _hierarchy(PASSENGERS.pclass, PASSENGERS.sex, None)
    leaves = [p for p in tiles if p.get_linewidth() == pytest.approx(1.5)]
    want = [c for _, _, kids in tree for _, c, _ in kids]
    assert [p.get_width() * p.get_height() for p in leaves] == pytest.approx([c / 500 for c in want])
    first_class, *_ = (p for p in tiles if p.get_linewidth() == pytest.approx(2.5))
    assert to_hex(first_class.get_facecolor()) == to_hex(mpl.rcParams["axes.prop_cycle"].by_key()["color"][0])
    assert to_hex(leaves[0].get_facecolor()) != to_hex(first_class.get_facecolor())   # lighter a level down
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["3", "1", "2"]
    assert ax.get_legend().get_title().get_text() == "pclass > sex"
    assert "male\n152" not in [t.get_text() for t in ax.texts]    # two levels: only the leaf's own name
    assert any(t.get_text().startswith("male\n") for t in ax.texts)


def test_treemap_ann_writes_the_path_below_x() -> None:
    ax = kx.plot(PASSENGERS, "pclass", "sex", "survived", spec="treemap-ann")
    assert "male / 0\n152" in [t.get_text() for t in ax.texts]
    assert not ax.axison


def test_sunburst_rings_from_twelve_with_the_total_inside() -> None:
    ax = kx.plot(PASSENGERS, "pclass", "sex", spec="sunburst-ann")
    assert ax.name == "polar"
    assert ax.get_theta_offset() == pytest.approx(np.pi / 2)
    assert ax.get_theta_direction() == -1
    segments = [p for p in ax.patches if p.get_width() > 0]
    inner = [p for p in segments if p.get_y() == pytest.approx(0.3)]
    outer = [p for p in segments if p.get_y() > 0.3]
    assert len(inner) == 3
    assert len(outer) == 6
    assert sum(p.get_width() for p in inner) == pytest.approx(2 * np.pi)
    assert sum(p.get_width() for p in outer) == pytest.approx(2 * np.pi)
    counts = PASSENGERS.pclass.value_counts()
    assert [p.get_width() for p in inner] == pytest.approx(list(2 * np.pi * counts / counts.sum()))
    assert "500" in [t.get_text() for t in ax.texts]
    assert {"3", "male"} <= {t.get_text() for t in ax.texts}


def test_sunburst_in_a_grid_cell_is_polar_in_place() -> None:
    _, right = kx.grid(2)
    ax = kx.plot(["a", "b", "b"], spec="sunburst", hole=0, ax=right)
    assert ax.name == "polar"
    assert ax.get_subplotspec() == right.get_subplotspec()
    assert not [t for t in ax.texts if t.get_text() == "3"]       # no hole, no total


@pytest.mark.parametrize(("call", "match"), [
    (lambda: kx.plot(["a"], spec="sunburst", hole=1), "hole="),
    (lambda: kx.plot(["a", "b"], ["u"], spec="treemap"), "different lengths"),
])
def test_tree_errors(call: Callable[[], Axes], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        call()


# ---------- target ----------

def _target(ax: Axes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The rates target drew (its dots), their intervals (the error bars) and the rows per bin (the twin's bars)."""
    dots = next(ln for ln in ax.lines if ln.get_marker() == "o")
    bars = np.array([seg[:, 1] for seg in ax.collections[0].get_segments()])
    counts = next(a for a in ax.figure.axes if a is not ax)
    return np.asarray(dots.get_ydata()), bars, np.array([b.get_height() for b in counts.patches])


def test_target_draws_the_rate_its_interval_and_the_rows_per_bin() -> None:
    ax = kx.plot(PASSENGERS, "port", "survived", "target")
    rate, bars, rows = _target(ax)
    groups = PASSENGERS.groupby(PASSENGERS.port.fillna("NaN"), sort=False)["survived"]
    names = [t.get_text() for t in ax.get_xticklabels()]
    assert names[-1] == "NaN"
    assert rate == pytest.approx(groups.mean()[names].to_numpy())
    assert rows.tolist() == groups.size()[names].tolist()
    lo, hi = kx._stats.wilson(groups.sum()[names], groups.size()[names])
    assert bars == pytest.approx(np.column_stack([lo, hi]))
    overall = next(ln for ln in ax.lines if ln.get_linestyle() == "--")
    assert overall.get_ydata()[0] == pytest.approx(PASSENGERS.survived.mean())


def test_target_cuts_a_numeric_x_at_its_quantiles() -> None:
    ax = kx.plot(PASSENGERS, "age", "survived", "target")
    rate, _, rows = _target(ax)
    edges = np.quantile(PASSENGERS.age.dropna(), np.linspace(0, 1, 11))
    assert [t.get_text() for t in ax.get_xticklabels()] == [f"{e:.3g}" for e in edges] + ["NaN"]
    assert rows[:-1].sum() == PASSENGERS.age.notna().sum()
    assert rows[:-1].max() - rows[:-1].min() <= 3
    assert rows[-1] == PASSENGERS.age.isna().sum()
    assert rate[-1] == pytest.approx(PASSENGERS.survived[PASSENGERS.age.isna()].mean())


def test_target_shows_every_other_edge_when_they_are_crowded() -> None:
    ax = kx.plot(PASSENGERS, "age", "survived", "target")
    ax.figure.set_size_inches(14, 4)
    every = _shown(ax)
    assert len(every) == 12
    ax.figure.set_size_inches(5, 4)
    assert _shown(ax) == [*every[:10:2], "NaN"]


def test_target_takes_the_mean_of_a_numeric_y() -> None:
    ax = kx.plot(PASSENGERS, "sex", "fare", "target")
    rate, bars, _ = _target(ax)
    assert rate == pytest.approx(PASSENGERS.groupby("sex")["fare"].mean().to_numpy())
    assert ((bars[:, 0] < rate) & (rate < bars[:, 1])).all()
    assert ax.get_ylabel() == "mean fare"


def test_target_sorts_categories_only() -> None:
    with pytest.raises(ValueError, match="the bins of a numeric x keep their order"):
        kx.plot(PASSENGERS, "age", "survived", "target-sort")


# ---------- joint ----------

def test_joint_draws_the_scatter_and_a_histogram_on_each_margin() -> None:
    main, top, right = kx.plot(PASSENGERS, "age", "fare", "joint")
    assert len(main.collections[0].get_offsets()) == len(PASSENGERS)
    assert top.get_xlim() == main.get_xlim()
    assert right.get_ylim() == main.get_ylim()
    assert sum(b.get_height() for b in top.patches) == PASSENGERS.age.notna().sum()
    assert sum(b.get_width() for b in right.patches) == len(PASSENGERS)
    assert (main.get_xlabel(), main.get_ylabel()) == ("age", "fare")


def test_joint_splits_the_margins_by_a_categorical_z() -> None:
    main, top, right = kx.plot(PASSENGERS, "age", "fare", "sex", spec="joint")
    colours = [to_hex(c.get_facecolor()[0]) for c in main.collections]
    assert [to_hex(p.get_edgecolor()) for p in top.patches] == colours
    assert len(right.patches) == 2


def test_joint_fills_a_grid_cell_with_the_scatter_flags() -> None:
    cells = kx.grid(2)
    main, top, _ = kx.plot(PASSENGERS, "age", "fare", "joint-fit-diag", ax=cells[1], title="age and fare")
    assert len(main.lines) == 2
    assert top.get_title() == "age and fare"
    assert len(main.figure.axes) == 4


# ---------- pandas and polars draw the same ----------
_rng = np.random.default_rng(2)
TABLE = pd.DataFrame({
    "a": _rng.normal(size=60).round(2),
    "b": _rng.normal(1, 2, size=60).round(2),
    "c": _rng.uniform(1, 5, size=60).round(2),
    "k": _rng.integers(0, 4, size=60),
    "flag": _rng.choice([True, False], size=60),
    "g": _rng.choice(["x", "y", "z"], size=60).astype(object),
    "h": _rng.choice(["p", "q"], size=60),
    "size": pd.Categorical(_rng.choice(["s", "l"], size=60), categories=["s", "m", "l"]),
})
TABLE.loc[[2, 9], "g"] = None
TABLE.loc[[4, 11, 12], "a"] = np.nan
TABLE.loc[[1, 4], "b"] = np.nan
FILLED = TABLE[["a", "b", "c", "k"]].fillna(0)

PARITY = {
    "heat": lambda f: kx.plot(f(FILLED.head(6)), "heat-ann"),
    "heat corr with gaps": lambda f: kx.plot(f(TABLE), "heat-corr-ann"),
    "crosstab enum": lambda f: kx.plot(f(TABLE), "size", "g", "crosstab-ann"),
    "missing": lambda f: kx.plot(f(TABLE), "missing-ann"),
    "nullmap sort": lambda f: kx.plot(f(TABLE), "nullmap-sort"),
    "hexbin z": lambda f: kx.plot(f(TABLE), "a", "b", "c", "hexbin", gridsize=5),
    "pair by": lambda f: kx.plot(f(TABLE[["a", "b", "c", "g"]]), "pair", by="g"),
    "cluster corr": lambda f: kx.plot(f(FILLED), "cluster-corr-ann"),
    "mosaic": lambda f: kx.plot(f(PASSENGERS), "sex", "pclass", "survived", "mosaic-ann"),
    "treemap enum": lambda f: kx.plot(f(TABLE), "size", "g", "treemap"),
    "sunburst": lambda f: kx.plot(f(PASSENGERS), "pclass", "sex", "sunburst"),
    "cramers": lambda f: kx.cramers(f(PASSENGERS)),
    "target": lambda f: kx.plot(f(PASSENGERS), "age", "survived", "target-ann"),
    "joint": lambda f: kx.plot(f(PASSENGERS), "age", "fare", "sex", spec="joint"),
}


@pytest.mark.parametrize("name", PARITY)
def test_table_kinds_draw_the_same_from_polars(name: str) -> None:
    pytest.importorskip("polars")
    assert _drawn(PARITY[name](_to_polars)) == _drawn(PARITY[name](_same))


def test_heat_corr_is_pandas_corr_with_gaps_dropped_pairwise() -> None:
    got = kx.plot(TABLE, "heat-corr").images[0].get_array()
    want = TABLE[["a", "b", "c", "k", "flag"]].corr().to_numpy()
    assert np.allclose(np.ma.filled(got, np.nan), want, equal_nan=True, rtol=0, atol=1e-12)


def test_heat_keeps_a_pandas_index_and_polars_rows_are_numbered() -> None:
    pl = pytest.importorskip("polars")
    named = HEAT.rename_axis("row")
    ax = kx.plot(named, "heat")
    assert [t.get_text() for t in ax.get_yticklabels()] == ["r1", "r2", "r3"]
    assert ax.get_ylabel() == "row"
    ax = kx.plot(pl.from_dict(HEAT.to_dict("list")), "heat")
    assert [t.get_text() for t in ax.get_yticklabels()] == ["0", "1", "2"]
    assert ax.get_ylabel() == ""


def test_missing_counts_pandas_nan_and_polars_null_and_nan_alike() -> None:
    pl = pytest.importorskip("polars")
    pandas = pd.DataFrame({"f": [1.0, np.nan, 3, 4], "s": ["a", None, None, "d"]})
    nulls = pl.DataFrame({"f": [1.0, None, 3, 4], "s": ["a", None, None, "d"]})
    nans = pl.DataFrame({"f": [1.0, float("nan"), 3, 4], "s": ["a", None, None, "d"]})
    shares = [[p.get_width() for p in kx.plot(f, "missing-all").patches] for f in (pandas, nulls, nans)]
    assert shares == [[0.5, 0.25]] * 3
