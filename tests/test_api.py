"""Transparency (show, grammar, source), kx.grid, kx.save and kx.overview."""
import inspect
import subprocess
import sys
import typing
from collections.abc import Callable
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import pytest
from helpers import DF, X, Y, Z, _drawn, _same, _to_polars

import kx
import kx._stats


# ---------- transparency ----------
def test_show_grammar_source(capsys: pytest.CaptureFixture[str]) -> None:
    kx.show("dark")
    assert "111418" in capsys.readouterr().out
    kx.grammar()
    out = capsys.readouterr().out
    assert "scatter" in out
    assert "dark" in out
    assert "logy" in out
    assert "okabe" in out
    assert "viridis" in out
    kx.source()
    assert "def plot(" in capsys.readouterr().out


def test_grammar_and_source_of_one_kind(capsys: pytest.CaptureFixture[str]) -> None:
    kx.grammar("area")
    out = capsys.readouterr().out
    assert "100% stack" in out
    assert "\n  norm    a 100% stack\n" in out
    assert "\n  grid     grid lines\n" in out
    assert "keywords" not in out
    kx.grammar("donut")
    out = capsys.readouterr().out
    assert "\n  hole=0.55  the hole's share of the radius\n" in out
    kx.source("band")
    out = capsys.readouterr().out
    assert out.lstrip().startswith("@kind(\"band\"")
    assert "def scatter(" not in out

# ---------- grid ----------
@pytest.mark.parametrize(("n", "cols", "shape"), [(5, 3, (2, 3)), (2, 3, (1, 2)), (12, 4, (3, 4)), (1, 3, (1, 1))])
def test_grid_is_flat_with_n_panels(n: int, cols: int, shape: tuple[int, int]) -> None:
    mpl.rcParams["figure.figsize"] = (4, 3)
    axs = kx.grid(n, cols=cols)
    assert isinstance(axs, np.ndarray)
    assert axs.shape == (n,)
    fig = axs[0].figure
    assert fig.axes == list(axs)                # unused cells are gone
    assert tuple(fig.get_size_inches()) == (4 * shape[1], 3 * shape[0])


def test_grid_passes_subplots_keywords() -> None:
    axs = kx.grid(4, cols=2, sharex=True, figsize=(6, 6))
    assert axs[0].get_shared_x_axes().joined(axs[0], axs[3])
    assert tuple(axs[0].figure.get_size_inches()) == (6, 6)


def test_grid_panels_take_kx_plots_with_tight_and_colorbars() -> None:
    a, b = kx.grid(2)
    kx.plot(X, Y, Z, "scatter", ax=a)           # a colorbar, then tight: no layout-engine clash
    kx.plot(X, Y, "line-tight", ax=b)
    assert len(a.figure.axes) == 3


@pytest.mark.parametrize(("n", "cols"), [(0, 3), (3, 0)])
def test_grid_rejects_empty(n: int, cols: int) -> None:
    with pytest.raises(ValueError, match="n >= 1 and cols >= 1"):
        kx.grid(n, cols=cols)


# ---------- saving ----------
@pytest.fixture
def kaggle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fake /kaggle/working, and a different current folder."""
    (tmp_path / "working").mkdir()
    (tmp_path / "cwd").mkdir()
    monkeypatch.setattr(kx._save, "KAGGLE", str(tmp_path / "working"))
    monkeypatch.chdir(tmp_path / "cwd")
    return tmp_path


def test_save_goes_to_kaggle_working(kaggle: Path) -> None:
    kx.plot(X, Y, "line")
    path = kx.save("plots/fig.png")
    assert path == str(kaggle / "working" / "plots" / "fig.png")
    assert Path(path).stat().st_size > 0


def test_save_outside_kaggle_uses_current_folder(kaggle: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kx._save, "KAGGLE", str(kaggle / "missing"))
    kx.plot(X, Y, "line")
    assert Path(kx.save("fig.png")).resolve() == kaggle / "cwd" / "fig.png"


def test_save_absolute_path_and_given_ax(kaggle: Path) -> None:
    import matplotlib.pyplot as plt
    ax = kx.plot(X, Y, "line")
    plt.figure()
    target = kaggle / "elsewhere" / "fig.png"
    assert kx.save(str(target), ax, dpi=50) == str(target)
    assert plt.imread(target).shape[1] == int(ax.figure.get_figwidth() * 50)


def test_save_without_extension_uses_theme_format(kaggle: Path) -> None:
    with kx.context("thesis"):
        kx.plot(X, Y, "line")
        path = kx.save("fig")
    assert path.endswith("fig.pdf")
    assert Path(path).read_bytes().startswith(b"%PDF")
    kx.plot(X, Y, "line")
    assert kx.save("fig2", format="svg").endswith("fig2.svg")


@pytest.mark.filterwarnings("error:Glyph")
def test_thesis_draws_the_letters_computer_modern_lacks() -> None:
    kx.use("thesis")
    ax = kx.cramers(kx.load("passengers"))
    assert ax.images[0].colorbar.ax.get_ylabel() == "Cramér's V"
    ax.figure.canvas.draw()


# every helper that draws takes a theme and flags in spec=
HELPERS = {
    "missing": lambda: kx.missing(kx.load("passengers"), spec="dark-grid"),
    "cramers": lambda: kx.cramers(kx.load("passengers"), spec="dark-grid"),
    "embed": lambda: kx.embed(FEATURES, spec="dark-eq"),
    "evaluate": lambda: kx.evaluate([0, 1, 0, 1], [0.1, 0.9, 0.4, 0.6], spec="dark-grid")[0],
    "overview": lambda: kx.overview(kx.load("passengers"), spec="dark-grid")[0],
}


@pytest.mark.parametrize("helper", HELPERS.values(), ids=HELPERS)
def test_every_helper_takes_a_spec(helper: Callable) -> None:
    ax = helper()
    with kx.context("dark"):
        assert ax.get_facecolor() == mpl.colors.to_rgba(mpl.rcParams["axes.facecolor"])
    # embed has no ticks, so no grid lines either
    assert not len(ax.get_xticks()) or any(line.get_visible() for line in ax.get_xgridlines())


# ---------- kx.embed ----------
EMBEDDING = kx.load("embedding")
FEATURES = EMBEDDING[[f"f{k}" for k in range(10)]]


def test_embed_pca_matches_svd_with_variance_in_the_labels() -> None:
    ax = kx.embed(FEATURES, by=EMBEDDING.label)
    z = (FEATURES - FEATURES.mean()) / FEATURES.std(ddof=0)
    u, s, _ = np.linalg.svd(z.to_numpy(), full_matrices=False)
    for k in range(2):                                            # the same axes up to sign
        assert abs(np.corrcoef(ax.embedding[:, k], u[:, k])[0, 1]) == pytest.approx(1)
    share = s ** 2 / (s ** 2).sum()
    assert ax.get_xlabel() == f"PC1 ({share[0]:.0%})"
    assert len(ax.collections) == EMBEDDING.label.nunique()
    again = kx.embed(FEATURES, by=EMBEDDING.label)
    assert np.array_equal(again.embedding, ax.embedding)         # signs fixed: the same picture each run


def test_embed_takes_a_column_name_spec_and_images() -> None:
    ax = kx.embed(EMBEDDING.drop(columns=["x", "y", "group"]), by="label", spec="ann", title="pca")
    assert ax.get_title() == "pca"
    assert {t.get_text() for t in ax.texts} == set(EMBEDDING.label)
    assert ax.embedding.shape == (600, 2)                         # label left out of the features
    shapes = kx.load("shapes")
    pics = kx.embed(shapes["images"], by=shapes["labels"])
    assert pics.embedding.shape == (210, 2)


def test_embed_tsne_and_umap_when_installed() -> None:
    pytest.importorskip("sklearn")
    ax = kx.embed(FEATURES.iloc[:100], method="tsne", by=EMBEDDING.label.iloc[:100], perplexity=10)
    assert ax.get_xlabel() == "t-SNE 1"
    assert ax.embedding.shape == (100, 2)
    pytest.importorskip("umap")
    ax = kx.embed(FEATURES.iloc[:100], method="umap", n_neighbors=10)
    assert ax.get_xlabel() == "UMAP 1"


def test_embed_says_what_to_install(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins
    real = builtins.__import__

    def missing(name: str, *args: object, **kw: object) -> object:
        if name.startswith("sklearn"):
            raise ImportError(name)
        return real(name, *args, **kw)
    monkeypatch.setattr(builtins, "__import__", missing)
    with pytest.raises(ImportError, match=r"needs scikit-learn: pip install 'kx-plot\[embed\]'"):
        kx.embed(FEATURES, method="tsne")


@pytest.mark.parametrize(("call", "error", "match"), [
    (lambda: kx.embed(FEATURES, method="mds"), ValueError, "unknown method"),
    (lambda: kx.embed(FEATURES, perplexity=5), TypeError, "takes no options"),
    (lambda: kx.embed(FEATURES.assign(f0=np.nan)), ValueError, "fill or drop the NaNs"),
    (lambda: kx.embed(EMBEDDING[["label"]]), ValueError, "needs numeric columns"),
    (lambda: kx.embed(FEATURES, by="nope"), ValueError, "no column 'nope'"),
    (lambda: kx.embed(FEATURES.to_numpy(), by="label"), TypeError, "needs a DataFrame"),
    (lambda: kx.embed(FEATURES.iloc[:2]), ValueError, "at least 3 rows"),
    (lambda: kx.embed([np.zeros((4, 4)), np.zeros((5, 5)), np.zeros((4, 4))]), ValueError, "one size"),
])
def test_embed_errors(call: Callable[[], object], error: type, match: str) -> None:
    with pytest.raises(error, match=match):
        call()


# ---------- kx.cramers ----------
PASSENGERS = kx.load("passengers")


def test_cramers_matrix_of_the_categorical_columns() -> None:
    v = kx.cramers(PASSENGERS, plot=False)
    assert list(v.columns) == ["sex", "pclass", "port", "deck", "ticket_type", "survived"]   # no age, no fare
    assert np.allclose(v.to_numpy(), v.to_numpy().T)
    assert np.allclose(np.diag(v), 1)
    assert v.loc["sex", "survived"] == pytest.approx(kx._stats.cramers_v(PASSENGERS.sex, PASSENGERS.survived))
    assert v.loc["sex", "survived"] > 0.3 > v.loc["sex", "port"]


def test_cramers_heat_map_on_0_1_with_two_decimals() -> None:
    ax = kx.cramers(PASSENGERS, columns=["sex", "survived", "pclass"], title="V")
    image = ax.images[0]
    assert image.norm.vmin == 0
    assert image.norm.vmax == 1
    assert image.colorbar.ax.get_ylabel() == "Cramér's V"
    assert "1.00" in [t.get_text() for t in ax.texts]
    assert ax.get_title() == "V"


def test_cramers_cluster_puts_associated_columns_together() -> None:
    order = list(kx.cramers(PASSENGERS, cluster=True, plot=False).columns)
    assert abs(order.index("pclass") - order.index("ticket_type")) == 1
    assert abs(order.index("sex") - order.index("survived")) == 1


def test_cramers_errors() -> None:
    with pytest.raises(ValueError, match=r"columns= names \['nope'\]"):
        kx.cramers(PASSENGERS, columns=["sex", "nope"])
    with pytest.raises(ValueError, match="compares pairs"):
        kx.cramers(PASSENGERS[["age", "fare", "sex"]])


# ---------- dataframe libraries (narwhals) ----------
BINARY = kx.load("binary")
SHAPES = kx.load("shapes")
_CLASSES = sorted(set(SHAPES["labels"][:30].tolist()))
_SCORES = pd.DataFrame(np.random.default_rng(0).dirichlet(np.ones(len(_CLASSES)), size=30), columns=_CLASSES)
PLOTS = {
    "line": lambda f: kx.plot(f(DF), "t", "speed", "accel", "line-leg"),
    "box by=": lambda f: kx.plot(f(DF), "speed", spec="box", by="group"),
    "heat-corr": lambda f: kx.plot(f(DF.drop(columns="group")), "heat-corr-ann"),
    "roc": lambda f: kx.plot(f(BINARY), "y", "gbm", "logreg", "roc"),
    "imgrid": lambda f: kx.plot(SHAPES["images"][:30], f(pd.Series(SHAPES["labels"][:30], name="label")), "imgrid",
                                n=2),
    "count": lambda f: kx.plot(f(kx.load("passengers")), "port", spec="count"),
    "miscls 2-D score": lambda f: kx.plot(SHAPES["images"][:30], f(pd.Series(SHAPES["labels"][:30], name="y")),
                                          f(_SCORES), "miscls", n=4),
}


@pytest.mark.parametrize("name", PLOTS)
def test_polars_input_draws_the_same_as_pandas(name: str) -> None:
    pytest.importorskip("polars")
    assert _drawn(PLOTS[name](_to_polars)) == _drawn(PLOTS[name](_same))


def test_wrap_passes_arrays_and_specs_through() -> None:
    from kx._frame import wrap

    assert wrap(X) is X
    assert wrap("line") == "line"


def test_lazy_frames_are_refused() -> None:
    pl = pytest.importorskip("polars")
    with pytest.raises(TypeError, match=r"\.collect\(\)"):
        kx.plot(pl.DataFrame({"x": [1, 2], "y": [3, 4]}).lazy(), "x", "y")


def test_polars_columns_by_name_with_typo_hint() -> None:
    pytest.importorskip("polars")
    with pytest.raises(ValueError, match="Did you mean"):
        kx.plot(_to_polars(DF), "t", "sped", "line")


def test_polars_reaches_evaluate_embed_and_cramers() -> None:
    pytest.importorskip("polars")
    pb = _to_polars(BINARY)
    assert _drawn(kx.evaluate(pb["y"], pb["gbm"])) == _drawn(kx.evaluate(BINARY["y"], BINARY["gbm"]))
    e = kx.load("embedding")
    assert np.allclose(kx.embed(_to_polars(e), by="label").embedding, kx.embed(e, by="label").embedding)
    p = kx.load("passengers")
    assert kx.cramers(_to_polars(p), plot=False).equals(kx.cramers(p, plot=False))


def test_load_into_polars() -> None:
    pl = pytest.importorskip("polars")
    p, pandas = kx.load("passengers", backend="polars"), kx.load("passengers")
    assert isinstance(p, pl.DataFrame)
    assert p.columns == list(pandas.columns)
    assert p.null_count().row(0) == tuple(pandas.isna().sum())
    assert isinstance(kx.load("shapes", backend="polars"), dict)
    with pytest.raises(ValueError, match="bogus"):
        kx.load("daily", backend="bogus")


def test_import_kx_does_not_import_polars() -> None:
    code = "import sys, kx; print('polars' in sys.modules, 'pyarrow' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["False", "False"]
    source = "".join(p.read_text() for p in Path(kx.__file__).parent.rglob("*.py"))
    assert "to_pandas" not in source


def test_typing_names_the_input_types() -> None:
    assert {"DataFrame", "Series", "Column"} <= set(kx.typing.__all__)
    hints = typing.get_type_hints(kx.plot)
    assert hints["by"] == kx.typing.Column | str | None
    assert typing.get_type_hints(kx.cramers)["df"] is kx.typing.DataFrame
    assert typing.get_type_hints(kx.evaluate)["y_true"] == kx.typing.Column
    # every public annotation resolves
    for name in kx.__all__:
        if inspect.isfunction(f := getattr(kx, name)):
            typing.get_type_hints(f)


def test_the_literal_names_are_the_names_kx_ships() -> None:
    sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
    import gen_typing
    assert gen_typing.render() == Path(gen_typing.PATH).read_text(encoding="utf-8"), "run scripts/gen_typing.py"
    for name, values in gen_typing.names().items():
        assert list(typing.get_args(getattr(kx.typing, name))) == values
    assert set(typing.get_args(kx.typing.KindName)) == set(kx._spec.KINDS)
    assert set(kx.cmaps()) <= set(typing.get_args(kx.typing.CmapName))


def test_kx_says_it_is_typed() -> None:
    assert (Path(kx.__file__).parent / "py.typed").is_file()


# ---------- overview ----------
PASSENGERS = kx.load("passengers")


def test_overview_draws_missing_correlation_and_a_panel_per_column() -> None:
    axs = kx.overview(PASSENGERS)
    assert [a.get_title() for a in axs] == ["missing values", "correlation", "age", "fare", "sex", "pclass", "port",
                                            "deck", "ticket_type", "survived"]
    assert axs[0].figure.get_suptitle() == "500 rows, 8 columns: 4 numeric, 4 categorical; 3 with missing values"
    # age a hist, sex a count, most common first
    assert axs[2].get_ylabel() == ""
    assert [t.get_text() for t in axs[4].get_xticklabels()] == ["male", "female"]


def test_overview_with_a_target_draws_each_column_against_it() -> None:
    axs = kx.overview(PASSENGERS, target="survived")
    assert [a.get_title() for a in axs][1:4] == ["correlation", "survived", "age"]
    assert {a.get_ylabel() for a in axs[3:]} == {"rate of survived"}
    assert axs[1].get_xticklabels()[-1].get_text() == "survived"


def test_overview_skips_and_names_what_it_cannot_draw() -> None:
    df = pd.DataFrame({"id": [f"r{i}" for i in range(30)], "c": 1.0, "a": np.arange(30.0), "b": np.ones(30) * 2,
                       "g": ["u", "v"] * 15})
    df.loc[0, "b"] = 3.0
    axs = kx.overview(df, top=1, spec="dark")
    # no missing panel and, with one numeric column shown, no correlation
    assert [a.get_title() for a in axs] == ["a"]
    assert axs[0].figure.get_suptitle().endswith("skipped: id (30 values); c (constant); 2 past top=1: b, g")
    assert mpl.colors.to_hex(axs[0].get_facecolor()) == "#111418"


def test_overview_draws_the_same_from_polars() -> None:
    pytest.importorskip("polars")
    assert _drawn(kx.overview(_to_polars(PASSENGERS), target="survived")) == _drawn(
        kx.overview(PASSENGERS, target="survived"))
