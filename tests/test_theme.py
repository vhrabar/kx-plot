"""Themes, palettes and colormaps."""
import re
from collections.abc import Iterator
from pathlib import Path

import matplotlib as mpl
import pandas as pd
import pytest
from helpers import X, Y, Z
from matplotlib.colors import to_hex

import kx


# ---------- themes ----------
def test_theme_in_spec_is_local() -> None:
    before = dict(mpl.rcParams)
    ax = kx.plot(X, Y, "line-dark")
    assert to_hex(ax.get_facecolor()) == "#111418"
    assert {k for k in before if str(before[k]) != str(mpl.rcParams[k])} == set()


def test_use_sets_global_theme() -> None:
    kx.use("dark")
    assert to_hex(mpl.rcParams["axes.facecolor"]) == "#111418"


def test_use_resets_before_applying() -> None:
    kx.use("dark")                              # dark sets bold titles, light does not
    kx.use("light")
    assert mpl.rcParams["axes.titleweight"] == "normal"


def test_context_applies_inside_and_restores_after() -> None:
    kx.use("light", palette="okabe")
    before = dict(mpl.rcParams)
    with kx.context("dark", palette=["#264653", "#e9c46a"], cmap="magma", figure__figsize=(5, 2)):
        assert to_hex(mpl.rcParams["axes.facecolor"]) == "#111418"
        assert mpl.rcParams["axes.prop_cycle"].by_key()["color"] == ["#264653", "#e9c46a"]
        assert mpl.rcParams["image.cmap"] == "magma"
        ax = kx.plot(X, Y, "line")
    assert to_hex(ax.get_facecolor()) == "#111418"          # the plot keeps the theme it was drawn in
    assert {k for k in before if str(before[k]) != str(mpl.rcParams[k])} == set()


def test_context_restores_after_an_error() -> None:
    kx.use("light")
    with pytest.raises(RuntimeError), kx.context("dark"):
        raise RuntimeError
    assert to_hex(mpl.rcParams["axes.facecolor"]) == "#ffffff"
    with pytest.raises(ValueError, match="unknown theme"), kx.context("nope"):
        pass
    assert to_hex(mpl.rcParams["axes.facecolor"]) == "#ffffff"


def test_use_palette_and_rc_overrides() -> None:
    kx.use("light", palette=["#264653", "#e9c46a"], figure__figsize=(5, 2))
    assert mpl.rcParams["axes.prop_cycle"].by_key()["color"] == ["#264653", "#e9c46a"]
    assert tuple(mpl.rcParams["figure.figsize"]) == (5, 2)


# ---------- palettes ----------
OKABE = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000"]


@pytest.mark.parametrize(("name", "mpl_name"), [("set1", "Set1"), ("set2", "Set2"), ("dark2", "Dark2"),
                                                ("paired", "Paired"), ("tab10", "tab10"), ("tab20", "tab20")])
def test_palettes_match_matplotlib(name: str, mpl_name: str) -> None:
    assert [c.lower() for c in kx.palette(name)] == [to_hex(c) for c in mpl.colormaps[mpl_name].colors]


def test_okabe_palette() -> None:
    assert "okabe" in kx.palettes()
    assert kx.palette("okabe") == OKABE


@pytest.mark.parametrize("name", kx.palettes())
def test_palette_file_is_valid(name: str) -> None:
    colors = kx.palette(name)
    assert len(colors) >= 3
    assert all(re.fullmatch(r"#[0-9A-F]{6}", c) for c in colors), colors
    assert len(set(colors)) == len(colors)
    assert "#FFFFFF" not in colors              # white vanishes on light themes


def test_use_named_palette() -> None:
    kx.use("light", palette="okabe")
    ax = kx.plot(X, Y, Z, "line")
    assert [to_hex(ln.get_color()).upper() for ln in ax.lines] == OKABE[:2]


def test_palette_keeps_theme_linestyles() -> None:
    kx.use("paper", palette="okabe")
    cycle = mpl.rcParams["axes.prop_cycle"].by_key()
    assert cycle["color"] == OKABE
    assert cycle["linestyle"][:6] == ["-", "--", ":", "-.", "-", "--"]
    assert len(cycle["linestyle"]) == len(OKABE)


def test_unknown_palette() -> None:
    with pytest.raises(ValueError, match="unknown palette"):
        kx.use("dark", palette="nope")


def test_palettes_discovers_new_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "styles" / "palettes").mkdir(parents=True)
    (tmp_path / "styles" / "palettes" / "mine.txt").write_text("# comment\n\n112233\n  AABBCC  \n")
    monkeypatch.setattr(kx._files, "root", str(tmp_path))
    assert kx.palettes() == ["mine"]
    assert kx.themes() == []                    # the subfolder is not a theme
    assert kx.palette("mine") == ["#112233", "#AABBCC"]


# ---------- colormaps ----------
def test_cmaps_lists_matplotlib_builtins() -> None:
    names = (*kx._theme.BUILTIN_CMAPS, *kx._theme.BREWER_CMAPS, *kx._theme.VENDORED_CMAPS)
    assert kx.cmaps() == sorted(n for n in names if n in mpl.colormaps)
    assert set(kx._theme.BUILTIN_CMAPS) - {"berlin", "managua", "vanimo"} <= set(kx.cmaps())   # only these need 3.10


def test_cmaps_skips_names_missing_from_matplotlib(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kx._theme, "BUILTIN_CMAPS", ("viridis", "notacmap"))
    monkeypatch.setattr(kx._theme, "VENDORED_CMAPS", ())
    monkeypatch.setattr(kx._theme, "BREWER_CMAPS", {})
    assert kx.cmaps() == ["viridis"]


@pytest.mark.parametrize("name", kx._theme.VENDORED_CMAPS)
def test_vendored_cmaps_are_registered(name: str) -> None:
    assert mpl.colormaps[name].N == 256
    assert name in kx.cmaps()


@pytest.mark.parametrize(("name", "brewer"), kx._theme.BREWER_CMAPS.items())
def test_brewer_cmaps_are_lowercase_copies(name: str, brewer: str) -> None:
    assert name in mpl.colormaps
    assert name in kx.cmaps()
    assert mpl.colormaps[name].name == name
    for v in (0, 0.5, 1):
        assert to_hex(mpl.colormaps[name](v)) == to_hex(mpl.colormaps[brewer](v))


@pytest.mark.parametrize("name", ["viridis", *kx._theme.BREWER_CMAPS, *kx._theme.VENDORED_CMAPS])
def test_use_reversed_cmap(name: str) -> None:
    kx.use("light", cmap=f"{name}_r")
    rev = kx.plot(X, Y, Z, "scatter").collections[0].get_cmap()
    assert rev.name == f"{name}_r"
    assert to_hex(rev(1.0)) == to_hex(mpl.colormaps[name](0.0))


@pytest.mark.parametrize("name", [*kx._theme.BUILTIN_CMAPS, *kx._theme.BREWER_CMAPS, *kx._theme.VENDORED_CMAPS])
def test_use_cmap_colours_scatter(name: str) -> None:
    if name not in mpl.colormaps:
        pytest.skip(f"{name} needs a newer matplotlib")
    kx.use("light", cmap=name)
    assert mpl.rcParams["image.cmap"] == name
    assert kx.plot(X, Y, Z, "scatter").collections[0].get_cmap().name == name


def test_unknown_cmap_leaves_theme_untouched() -> None:
    kx.use("dark")
    with pytest.raises(ValueError, match="unknown cmap"):
        kx.use("light", cmap="nope")
    with pytest.raises(ValueError, match="unknown cmap"):
        kx.use("light", cmap="nope_r")
    assert to_hex(mpl.rcParams["axes.facecolor"]) == "#111418"


@pytest.mark.parametrize("fn", [kx.use, kx.show])
def test_unknown_theme(fn) -> None:  # noqa: ANN001
    with pytest.raises(ValueError, match="unknown theme"):
        fn("nope")


def test_styles_discovers_new_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "styles").mkdir()
    (tmp_path / "styles" / "mine.mplstyle").write_text("lines.linewidth: 3\n")
    monkeypatch.setattr(kx._files, "root", str(tmp_path))
    assert kx.themes() == ["mine"]
    assert kx.plot(X, Y, "line-mine").lines[0].get_linewidth() == 3


def test_paper_cycles_linestyles_for_greyscale_print() -> None:
    ax = kx.plot(X, Y, Z, "line-paper")
    assert ax.lines[0].get_linestyle() != ax.lines[1].get_linestyle()


def _grid(axis: mpl.axis.Axis) -> bool:
    return any(line.get_visible() for line in axis.get_gridlines())


def test_minimal_has_no_box_and_a_grid_along_the_values() -> None:
    kx.use("minimal")
    assert not any(mpl.rcParams[f"axes.spines.{s}"] for s in ("left", "right", "top", "bottom"))
    assert (mpl.rcParams["xtick.major.size"], mpl.rcParams["ytick.major.size"]) == (0, 0)
    assert not mpl.rcParams["legend.frameon"]
    for spec, values, other in [("bar", "yaxis", "xaxis"), ("barh", "xaxis", "yaxis"),
                                ("lollipop", "xaxis", "yaxis")]:
        ax = kx.plot(["a", "b", "c"], [1, 2, 3], spec)
        ax.figure.canvas.draw()
        assert _grid(getattr(ax, values))
        assert not _grid(getattr(ax, other))


@pytest.mark.parametrize("spec", ["heat-minimal", "heat-minimal-grid"])
def test_minimal_grid_stays_off_cells(spec: str) -> None:
    ax = kx.plot(pd.DataFrame({"a": X, "b": Y, "c": Z}), spec)
    ax.figure.canvas.draw()
    assert _grid(ax.xaxis) == _grid(ax.yaxis) == spec.endswith("-grid")


def test_minimal_in_a_spec_is_local() -> None:
    ax = kx.plot(["a", "b"], [1, 2], "barh-minimal")
    ax.figure.canvas.draw()
    assert _grid(ax.xaxis)
    assert not mpl.rcParams["axes.grid"]
    assert not _grid(kx.plot(["a", "b"], [1, 2], "barh").xaxis)


COLORBLIND = ["#0072b2", "#e69f00", "#009e73", "#d55e00", "#56b4e9", "#cc79a7", "#000000"]


def test_colorblind_is_okabe_without_yellow_and_with_linestyles() -> None:
    kx.use("colorblind")
    cycle = mpl.rcParams["axes.prop_cycle"].by_key()
    assert [to_hex(c) for c in cycle["color"]] == COLORBLIND
    assert set(COLORBLIND) <= {to_hex(c) for c in OKABE}
    assert to_hex("#F0E442") not in COLORBLIND
    assert cycle["linestyle"][:4] == ["-", "--", ":", "-."]
    assert mpl.rcParams["image.cmap"] == "cividis"
    ax = kx.plot(X, Y, Z, "line")
    assert ax.lines[0].get_linestyle() != ax.lines[1].get_linestyle()


def test_colorblind_palette_swap_keeps_linestyles() -> None:
    kx.use("colorblind", palette="tab10")
    cycle = mpl.rcParams["axes.prop_cycle"].by_key()
    assert len(cycle["linestyle"]) == len(cycle["color"]) == 10
    assert cycle["linestyle"][:4] == ["-", "--", ":", "-."]


def test_scatter_size_follows_theme_markersize() -> None:
    small = kx.plot(X, Y, "scatter-science").collections[0].get_sizes()[0]
    large = kx.plot(X, Y, "scatter-poster").collections[0].get_sizes()[0]
    assert kx.plot(X, Y, "scatter").collections[0].get_sizes()[0] == 18
    assert small < 18 < large


def test_every_shipped_style_loads() -> None:
    for name in kx.themes():
        kx.use(name)


def _contrast(a: str, b: str) -> float:
    """WCAG contrast ratio of two colours, 1 to 21."""
    def lum(c: str) -> float:
        r, g, b = (v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in mpl.colors.to_rgb(c))
        return 0.2126 * r + 0.7152 * g + 0.0722 * b
    lo, hi = sorted([lum(a), lum(b)])
    return (hi + 0.05) / (lo + 0.05)


@pytest.mark.parametrize("name", kx.themes())
def test_theme_text_and_lines_stand_out(name: str) -> None:
    kx.use(name)
    rc = mpl.rcParams
    # clear has no background of its own: it must read on white and on black
    backs = ["#ffffff", "#000000"] if name == "clear" else [rc["figure.facecolor"]]
    least = 7 if name == "highcontrast" else 4.5
    for back in backs:
        assert _contrast(rc["text.color"], back) >= least
    # the scheme themes left out accents under 3:1, the WCAG minimum for graphics
    if name in {"sollight", "soldark", "nord", "dracula", "gruvbox"}:
        assert min(_contrast(c, rc["axes.facecolor"]) for c in rc["axes.prop_cycle"].by_key()["color"]) >= 3


def test_clear_saves_a_transparent_figure(tmp_path: Path) -> None:
    ax = kx.plot(X, Y, "line-clear")
    ax.figure.savefig(tmp_path / "clear.png")
    assert mpl.image.imread(tmp_path / "clear.png")[0, 0, 3] == 0


# ---------- kx.register ----------
@pytest.fixture(autouse=True)
def runtime_registry() -> Iterator[None]:
    """Each test starts and ends with nothing registered at runtime, so the theme tests stay independent."""
    yield
    kx._theme._RUNTIME_PALETTES.clear()
    for name in kx._theme._RUNTIME_CMAPS:
        for old in (name, f"{name}_r"):
            if old in mpl.colormaps:
                mpl.colormaps.unregister(old)
    kx._theme._RUNTIME_CMAPS.clear()


def test_register_palette() -> None:
    kx.register("brand", ["#0B3D91", "tab:red", (0, 0.5, 0)])
    assert "brand" in kx.palettes()
    assert kx.palette("brand") == ["#0b3d91", "#d62728", "#008000"]
    kx.use("light", palette="brand")
    assert [to_hex(c) for c in mpl.rcParams["axes.prop_cycle"].by_key()["color"]] == kx.palette("brand")
    with kx.context("dark", palette="brand"):
        assert to_hex(kx.plot(X, Y, "line").lines[0].get_color()) == "#0b3d91"


def test_register_palette_twice_replaces_it() -> None:
    kx.register("brand", ["red"])
    kx.register("brand", ["blue", "green"])
    assert kx.palette("brand") == ["#0000ff", "#008000"]
    assert kx.palettes().count("brand") == 1


@pytest.mark.parametrize("cmap", [True, False])
def test_register_cmap(cmap: bool) -> None:
    kx.register("ramp", ["white", "black"] if cmap else mpl.colormaps["viridis"], cmap=cmap)
    assert "ramp" in kx.cmaps()
    assert "ramp" not in kx.palettes()
    kx.use("light", cmap="ramp_r")
    rev = kx.plot(X, Y, Z, "scatter").collections[0].get_cmap()
    want = ("#000000", "#ffffff") if cmap else (to_hex(mpl.colormaps["viridis"](1.0)), "#440154")
    assert (to_hex(rev(0.0)), to_hex(rev(1.0))) == want


def test_register_cmap_twice_replaces_it_and_its_reverse() -> None:
    kx.register("ramp", ["white", "black"], cmap=True)
    kx.use("light", cmap="ramp_r")
    kx.register("ramp", ["red", "blue"], cmap=True)
    kx.use("light", cmap="ramp_r")
    assert to_hex(mpl.colormaps["ramp_r"](0.0)) == "#0000ff"


@pytest.mark.parametrize(("name", "colors", "cmap", "match"), [
    ("okabe", ["red"], False, "ships with kx"),
    ("viridis", ["red", "blue"], True, "exists in matplotlib"),
    ("batlow", ["red", "blue"], True, "exists in matplotlib"),
    ("brand", ["red", "notacolour"], False, "'notacolour' is not a colour"),
    ("brand", "red", False, "a list of at least 1"),
    ("brand", [], False, "a list of at least 1"),
    ("ramp", ["red"], True, "a list of at least 2"),
    ("brand_r", ["red"], False, "does not end in '_r'"),
    ("", ["red"], False, "needs a name"),
])
def test_register_errors(name: str, colors: list | str, cmap: bool, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        kx.register(name, colors, cmap=cmap)
    assert name not in kx.palettes() or name == "okabe"
