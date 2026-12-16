"""Spec grammar (kind-theme-flag-flag-...) and the registry of kinds."""
import difflib
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple

from . import _theme
from ._deprecate import warn

COMMON_FLAGS = {"grid", "leg", "legout", "tight", "rot", "wrap",           # handled by kx.plot for every kind
                "logx", "logy", "logxy", "symlogy", "zero", "eq", "pct", "si", "facet"}
EXCLUSIVE = ({"logy", "logxy", "symlogy"}, {"logx", "logxy"}, {"zero", "logy"}, {"zero", "logxy"},
             {"pct", "si"}, {"sym", "logc"}, {"corr", "logc"},
             {"ci", "stack"}, {"endlab", "leg"}, {"endlab", "legout"})     # pairs that ask for opposite things

ALIASES = {"sd": "std"}


@dataclass(frozen=True)
class Kind:
    """A plot kind: draw(ax, x, y, z, flags) plus what kx.plot checks before drawing."""
    name: str
    draw: Callable[..., None]
    flags: frozenset[str]                       # kind-specific flags, on top of COMMON_FLAGS
    needs_y: bool
    check: Callable[[Any, Any, set[str]], None] | None     # check(y, z, flags) raises on bad input
    takes_by: bool = False                      # draw also gets by= (group labels for x)
    value_axis: str = "y"                       # where pct, si and zero apply: "x" for barh
    takes_table: bool = False                   # x is a whole DataFrame (or 2-D array), with no y or z
    panels: bool = False                        # draw splits ax into several axes (util.split) and returns them
    projection: str | None = None               # draw needs this projection ("polar"); kx.plot swaps ax for one


KINDS: dict[str, Kind] = {}


def kind(name: str, flags: tuple[str, ...] = (), needs_y: bool = True,
         check: Callable[[Any, Any, set[str]], None] | None = None, takes_by: bool = False,
         value_axis: str = "y", table: bool = False, panels: bool = False,
         projection: str | None = None) -> Callable:
    """Decorator that registers a draw function as kind `name`. table=True: x is the whole DataFrame.
    panels=True: draw returns the axes it split ax into. projection='polar': draw gets polar axes."""
    def register(draw: Callable[..., None]) -> Callable[..., None]:
        if name in KINDS or name in COMMON_FLAGS or "-" in name:
            raise ValueError(f"kind name {name!r} is taken or has a '-'")
        KINDS[name] = Kind(name, draw, frozenset(flags), needs_y and not table, check, takes_by, value_axis, table,
                           panels, projection)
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

    def __reduce__(self) -> tuple:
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
    toks, at = [], 0
    for t in spec.split("-"):
        toks.append((t, at, at + len(t)))
        at += len(t) + 1
    themes, flags = set(_theme.themes()), all_flags()
    valid = KINDS.keys() | flags | themes
    out = []
    for tok in toks:
        if tok[0] not in valid and tok[0] not in ALIASES:
            close = tuple(difflib.get_close_matches(tok[0], valid, n=2))
            out.append(Problem("unknown" if tok[0] else "empty", *tok, _unknown([(tok[0], close)]), close))
    kinds = [tok for tok in toks if tok[0] in KINDS]
    picked = [tok for tok in toks if tok[0] in themes]
    for what, found in (("kind", kinds), ("theme", picked)):
        message = f"spec {spec!r} has more than one {what}: {[t for t, *_ in found]}"
        out += [Problem(f"two-{what}s", *tok, message) for tok in found[1:]]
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
    """Split 'kind-theme-flag-...' into Spec(kind, theme, flags). Strict: no guessing, but hints. A spec it cannot
    read raises kx.SpecError, a ValueError that says which tokens are wrong."""
    if isinstance(spec, Spec):
        return spec._replace(flags=frozenset(_renew(spec.flags))) if ALIASES.keys() & spec.flags else spec
    if found := [p for p in problems(spec) if p.code != "deprecated"]:
        raise SpecError(spec, found)
    toks, themes = _renew(spec.split("-")), set(_theme.themes())
    kind = next(iter(toks & KINDS.keys()), "line")
    return Spec(kind, next(iter(toks & themes), None), frozenset(toks & all_flags()))
