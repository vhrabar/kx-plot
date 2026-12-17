"""kx.save: savefig that knows where Kaggle keeps files."""
import os
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

KAGGLE = "/kaggle/working"

def save(name: str, fig: Figure | Axes | None = None, **kw: Any) -> str:
    """Save a figure and say where it went: kx.save('fig.png').

    A relative name goes to /kaggle/working on Kaggle and to the current folder elsewhere; missing folders
    are created. Call it before plt.show(), which leaves a new empty current figure, or pass fig.

    :param name: the file name or path. Without an extension the theme's savefig.format is used (thesis: PDF)
    :param fig: the figure, or axes in it; the current figure if not given
    :param kw: go to savefig (dpi=...)
    :returns: the path written
    """
    # .figure.figure: the whole figure, also for axes in a subfigure
    whole = plt.gcf() if fig is None else fig.figure.figure if isinstance(fig, Axes) else fig
    path = os.path.expanduser(name)
    if not os.path.isabs(path) and os.path.isdir(KAGGLE):
        path = os.path.join(KAGGLE, path)
    if not os.path.splitext(path)[1]:
        path += "." + (kw.get("format") or plt.rcParams["savefig.format"])
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    whole.savefig(path, **kw)
    return path
