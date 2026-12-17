"""The names kx ships, written by scripts/gen_typing.py: do not edit."""
from typing import Literal

KindName = Literal[
    "acf", "area", "band", "bar", "barh", "box", "calendar", "calib", "cluster", "cm", "colorhist", "count", "crosstab",
    "donut", "ecdf", "elbow", "embed", "errbar", "folds", "gain", "heat", "hexbin", "hist", "imgrid", "imhist", "imp",
    "joint", "kde", "lcurve", "lift", "line", "lollipop", "loss", "meanimg", "miscls", "missing", "mosaic", "nullmap",
    "pair", "parallel", "pie", "pr", "proba", "pva", "qq", "radar", "resid", "ridge", "roc", "saliency", "scatter",
    "season", "segmask", "shap", "step", "strip", "sunburst", "target", "thresh", "treemap", "vcurve", "violin",
    "waffle",
]
ThemeName = Literal[
    "clear", "colorblind", "dark", "dracula", "greybg", "gruvbox", "highcontrast", "light", "minimal", "mono", "nord",
    "paper", "poster", "science", "soldark", "sollight", "talk", "thesis",
]
PaletteName = Literal[
    "dark2", "glasbey", "ibm", "kelly", "nord", "okabe", "paired", "petroff10", "petroff6", "petroff8", "set1", "set2",
    "tab10", "tab20", "tableaucb", "tolbright", "tolhc", "tollight", "tolmc", "tolmuted", "tolvibrant",
]
CmapName = Literal[
    "balance", "bam", "batlow", "berlin", "blues", "cividis", "coolwarm", "cork", "curl", "davos", "deep", "delta",
    "dense", "greys", "haline", "hawaii", "ice", "inferno", "lipari", "magma", "managua", "oslo", "plasma", "rainbow4",
    "rdbu", "roma", "romaO", "thermal", "topo", "turbo", "twilight", "vanimo", "vik", "viridis",
]
TableName = Literal[
    "binary", "cloud", "curves", "cv", "daily", "dists", "embedding", "history", "importance", "monthly", "multiclass",
    "passengers", "regression", "waves",
]
ArraysName = Literal[
    "shap", "shapes",
]
DatasetName = Literal[
    "binary", "cloud", "curves", "cv", "daily", "dists", "embedding", "history", "importance", "monthly", "multiclass",
    "passengers", "regression", "shap", "shapes", "waves",
]
