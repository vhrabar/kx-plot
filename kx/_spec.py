"""Spec grammar (kind-theme-flag-flag-...) and the registry of kinds."""
import difflib
import inspect
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple, TypeVar

from . import _theme
from ._deprecate import warn

# what each flag does; the first group is handled by kx.plot for every kind
COMMON = {
    "grid": "grid lines",
    "leg": "a legend inside the axes",
    "legout": "a legend to the right of the axes",
    "tight": "a tight layout, so that no label is cut off",
    "rot": "the x tick labels turned by 45°",
    "wrap": "long tick labels broken into lines",
    "logx": "a log x axis",
    "logy": "a log y axis",
    "logxy": "both axes log",
    "symlogy": "a y axis that is log away from 0 and linear around it, for values of both signs",
    "zero": "the value axis stretched to include 0",
    "eq": "equal aspect: a unit is as long on x as on y",
    "pct": "the value axis in percent: 0.25 is 25%",
    "si": "the value axis with SI prefixes: 1500 is 1.5k",
    "facet": "one panel per value of facet=",
}
COMMON_FLAGS = set(COMMON)
# the rest belong to the kinds that list them; a kind where one means something else gives its own text
FLAGS = {
    **COMMON,
    "all": "the columns without missing values too",
    "ann": "the value written on each mark",
    "best": "a dashed line at the best x",
    "ci": "the mean of the rows at each x, with its bootstrap 95% interval as a band",
    "corr": "the correlations of the numeric columns, on a ±1 scale",
    "cum": "cumulative outlines; with norm, the CDF",
    "date": "x read as dates",
    "diag": "a dashed y = x line",
    "endlab": "each line's name at its right end instead of a legend",
    "fit": "a least-squares line with its slope and R² in the legend, one per group with a categorical z",
    "hsv": "hue, saturation and value instead of red, green and blue",
    "logc": "a log colour scale",
    "map": "a class x value heat map per channel instead of lines",
    "mean": "a dashed line at each series' mean",
    "median": "a dotted line at each series' median",
    "mk": "a marker on every point",
    "nocb": "no colorbar",
    "norm": "shares instead of counts",
    "paired": "a faint line joining each fold across the models, so a fold hard for every model stands apart",
    "partial": "the partial autocorrelation: each lag with the shorter lags taken out, in a flat ±1.96 / √n band",
    "raw": "the values as they are, for columns in one unit",
    "sig": "Kruskal-Wallis p in the corner, and brackets with stars over the pairs that differ (with ann, their p)",
    "sort": "largest first",
    "stack": "the series on top of each other",
    "std": "the standard deviation instead",
    "sum": "the total instead of the mean, for counts such as sales",
    "sym": "colours symmetric around 0",
    "week": "across the weekdays, Mon to Sun, instead of the months",
}
# what each keyword of a kind's draw function does, in the same way; the default is in its signature
KEYWORDS = {
    "alpha": "how opaque the map is, 0 to 1",
    "bins": "how many bins",
    "cols": "images per row",
    "columns": "the columns to show, in this order (at most 8)",
    "features": "the names of the features, for data without column names",
    "fmt": "the format of the ann text, such as '{:.0%}'",
    "hole": "the hole's share of the radius",
    "idx": "the positions of the images to show, instead of n= random ones",
    "jitter": "the half-width of the sideways spread",
    "lags": "how many lags to draw; min(40, n // 2 - 1) if not given",
    "method": "how clusters are joined: single, complete, average or ward",
    "metric": "the name of the scores, on the x label; higher is better unless it says loss or error",
    "n": "how many random images to show (4)",
    "n_boot": "how many bootstrap resamples the interval takes (1000)",
    "overlap": "the tallest ridge's height in rows",
    "pos": "the positive label; if not given 1 or True, else the later of the two labels in sorted order",
    "seed": "the random seed (0); the same one gives the same plot",
    "top": "how many categories to keep; the smallest past them fold into 'other'",
}
# pairs that ask for opposite things
EXCLUSIVE = ({"logy", "logxy", "symlogy"}, {"logx", "logxy"}, {"zero", "logy"}, {"zero", "logxy"},
             {"pct", "si"}, {"sym", "logc"}, {"corr", "logc"},
             {"ci", "stack"}, {"endlab", "leg"}, {"endlab", "legout"})

ALIASES = {"sd": "std"}


class Keyword(NamedTuple):
    """A keyword of a kind's draw function, for kx.plot(..., name=)."""
    name: str
    default: Any
    text: str


@dataclass(frozen=True)
class Kind:
    """A plot kind: draw(ax, x, y, z, flags) plus what kx.plot checks before drawing."""
    name: str
    draw: Callable[..., Any]
    # kind-specific flags, on top of COMMON_FLAGS, each with what it does
    flags: dict[str, str]
    needs_y: bool
    # check(y, z, flags) raises on bad input
    check: Callable[[Any, Any, set[str]], None] | None
    # draw also gets by= (group labels for x)
    takes_by: bool = False
    # where pct, si and zero apply: "x" for barh
    value_axis: str = "y"
    # x is a whole DataFrame (or 2-D array), with no y or z
    takes_table: bool = False
    # draw splits ax into several axes (util.split) and returns them
    panels: bool = False
    # draw needs this projection ("polar"); kx.plot swaps ax for one
    projection: str | None = None
    # the keywords draw takes by name; any other goes to matplotlib
    keywords: tuple[Keyword, ...] = ()

    @property
    def doc(self) -> str:
        """What the kind draws, the docstring of its draw function."""
        return inspect.getdoc(self.draw) or ""


KINDS: dict[str, Kind] = {}
Draw = TypeVar("Draw", bound=Callable[..., Any])


Texts = Iterable[str] | Mapping[str, str | None]


def _texts(names: Texts, general: dict[str, str], what: str) -> dict[str, str]:
    """Each name with its text: the kind's own, or the general one for a name listed alone or with None."""
    own = names if isinstance(names, Mapping) else dict.fromkeys(names)
    missing = [n for n, text in own.items() if not (text or general.get(n))]
    if missing:
        raise ValueError(f"{what} {missing} have no text; describe them in kx._spec.{what.upper()}")
    return {n: text or general[n] for n, text in own.items()}


def kind(name: str, flags: Texts = (), needs_y: bool = True,
         check: Callable[[Any, Any, set[str]], None] | None = None, takes_by: bool = False,
         value_axis: str = "y", table: bool = False, panels: bool = False,
         projection: str | None = None, keywords: Texts = ()) -> Callable[[Draw], Draw]:
    """Decorator that registers a draw function as kind `name`. table=True: x is the whole DataFrame.
    panels=True: draw returns the axes it split ax into. projection='polar': draw gets polar axes.
    flags and keywords name what the kind takes; a dict gives its own text for those that differ from FLAGS and
    KEYWORDS, None keeps the general one."""
    def register(draw: Draw) -> Draw:
        if name in KINDS or name in COMMON_FLAGS or "-" in name:
            raise ValueError(f"kind name {name!r} is taken or has a '-'")
        params = inspect.signature(draw).parameters
        KINDS[name] = Kind(name, draw, _texts(flags, FLAGS, "flags"), needs_y and not table, check, takes_by,
                           value_axis, table, panels, projection,
                           tuple(Keyword(k, params[k].default, text)
                                 for k, text in _texts(keywords, KEYWORDS, "keywords").items()))
        return draw
    return register


def all_flags() -> set[str]:
    """Common flags and every kind-specific flag."""
    return COMMON_FLAGS.union(*(k.flags for k in KINDS.values()))


class Spec(NamedTuple):
    """A parsed spec. Unpacks as kind, theme, flags; str() gives the canonical slug."""
    kind: str
    theme: str | None
    flags: frozenset[str]

    @property
    def slug(self) -> str:
        """kind, theme, then flags in alphabetical order: the same plot always gets the same string."""
        return "-".join([self.kind, *([self.theme] if self.theme else []), *sorted(self.flags)])

    def __str__(self) -> str:
        return self.slug


class Problem(NamedTuple):
    """One thing wrong with a spec; spec[start:end] is the token it is about."""
    code: Literal["unknown", "empty", "two-kinds", "two-themes", "wrong-kind", "exclusive", "deprecated"]
    token: str
    start: int
    end: int
    message: str
    hints: tuple[str, ...] = ()


class SpecError(ValueError):
    """A spec kx.parse cannot read. `spec` is the string and `problems` lists everything wrong with it, each with
    `code`, `token`, `start` and `end` (offsets into the spec), `message` and `hints` (tokens to use instead)."""

    def __init__(self, spec: str, problems: list[Problem]) -> None:
        unknown = [p for p in problems if p.code in ("unknown", "empty")]
        super().__init__(_unknown([(p.token, p.hints) for p in unknown]) if unknown else problems[0].message)
        self.spec = spec
        self.problems = problems

    def __reduce__(self) -> tuple[type["SpecError"], tuple[str, list[Problem]]]:
        return type(self), (self.spec, self.problems)


def _unknown(bad: list[tuple[str, tuple[str, ...]]]) -> str:
    """The message for tokens that mean nothing, from (token, hints) pairs."""
    hints = [" or ".join(map(repr, sorted(close))) + f" for {t!r}" for t, close in bad if close]
    hint = f" Did you mean {', '.join(hints)}?" if hints else ""
    if any(not t for t, _ in bad):
        hint += " An empty token means a '-' too many."
    return f"unknown tokens: {[t for t, _ in bad]}.{hint} Run kx.grammar() to see valid ones."


def problems(spec: str) -> list[Problem]:
    """Everything wrong with a spec, in the order parse checks: unknown tokens, kinds, themes, flags of another
    kind, flags that do not go together. Last come the renamed tokens ('deprecated'), which parse still reads."""
    toks: list[tuple[str, int, int]] = []
    at = 0
    for t in spec.split("-"):
        toks.append((t, at, at + len(t)))
        at += len(t) + 1
    themes, flags = set(_theme.themes()), all_flags()
    valid = KINDS.keys() | flags | themes
    out: list[Problem] = []
    for tok in toks:
        if tok[0] not in valid and tok[0] not in ALIASES:
            close = tuple(difflib.get_close_matches(tok[0], valid, n=2))
            out.append(Problem("unknown" if tok[0] else "empty", *tok, _unknown([(tok[0], close)]), close))
    kinds = [tok for tok in toks if tok[0] in KINDS]
    picked = [tok for tok in toks if tok[0] in themes]
    if len(kinds) > 1:
        message = f"spec {spec!r} has more than one kind: {[t for t, *_ in kinds]}"
        out += [Problem("two-kinds", *tok, message) for tok in kinds[1:]]
    if len(picked) > 1:
        message = f"spec {spec!r} has more than one theme: {[t for t, *_ in picked]}"
        out += [Problem("two-themes", *tok, message) for tok in picked[1:]]
    if kinds or not any(p.code == "unknown" for p in out):
        names = [t for t, *_ in kinds] or ["line"]
        wrong = flags - COMMON_FLAGS.union(*(KINDS[n].flags for n in names))
        for tok in sorted(tok for tok in toks if _current(tok[0]) in wrong):
            owners = sorted(k.name for k in KINDS.values() if _current(tok[0]) in k.flags)
            out.append(Problem("wrong-kind", *tok, f"flag {tok[0]!r} only works with kind {owners}, not {names[0]!r}"))
    first = {_current(tok[0]): tok for tok in reversed(toks)}
    for group in EXCLUSIVE:
        both = sorted(group & first.keys())
        message = f"flags {both} do not go together; pick one"
        out += [Problem("exclusive", *tok, message) for tok in sorted((first[t] for t in both), key=lambda t: t[1])[1:]]
    for tok in toks:
        if new := ALIASES.get(tok[0]):
            out.append(Problem("deprecated", *tok, f"{tok[0]!r} is now {new!r}; the old name stops working in kx 2.0",
                               (new,)))
    return out


def _current(token: str) -> str:
    """The token, or its new name if it was renamed."""
    return ALIASES.get(token, token)


def _renew(tokens: Iterable[str]) -> set[str]:
    """The tokens under their current names, with a warning for each old one."""
    for t in tokens:
        if t in ALIASES:
            warn(repr(t), repr(ALIASES[t]))
    return {_current(t) for t in tokens}


def parse(spec: str | Spec) -> Spec:
    """Split 'kind-theme-flag-...' into Spec(kind, theme, flags). Strict: no guessing, but hints.

    :param spec: the spec string; a Spec comes back as it is
    :returns: the parsed spec; str() of it is the canonical string
    :raises kx.SpecError: if it cannot be read; its problems say which tokens are wrong
    """
    if isinstance(spec, Spec):
        return spec._replace(flags=frozenset(_renew(spec.flags))) if ALIASES.keys() & spec.flags else spec
    if found := [p for p in problems(spec) if p.code != "deprecated"]:
        raise SpecError(spec, found)
    toks, themes = _renew(spec.split("-")), set(_theme.themes())
    kind = next(iter(toks & KINDS.keys()), "line")
    return Spec(kind, next(iter(toks & themes), None), frozenset(toks & all_flags()))
