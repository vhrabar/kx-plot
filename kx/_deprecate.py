"""Old names that keep working until kx 2.0, with a warning."""
import functools
import os
import sys
import warnings
from collections.abc import Callable
from typing import Any

PACKAGE = os.path.dirname(os.path.abspath(__file__)) + os.sep
_WARNED: set[str] = set()


class KxDeprecationWarning(FutureWarning):
    """A name that was renamed: the old one works until kx 2.0. A FutureWarning, so notebooks show it."""


def warn(old: str, new: str) -> None:
    """Say once per session that old is now new, pointing at the line outside kx that used it."""
    if old in _WARNED:
        return
    level, frame = 2, sys._getframe(1)
    while frame.f_back and frame.f_code.co_filename.startswith((PACKAGE, "<frozen importlib")):
        # warnings skips the import system's own frame
        level += frame.f_code.co_filename.startswith(PACKAGE)
        frame = frame.f_back
    warnings.warn(f"{old} is now {new}; the old name stops working in kx 2.0", KxDeprecationWarning,
                  stacklevel=level)
    _WARNED.add(old)


def renamed(**names: str) -> Callable:
    """Decorator for a function whose keywords were renamed, old='new': the old ones still work, and warn."""
    def decorate(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def call(*args: Any, **kw: Any) -> Any:
            for old, new in names.items():
                if old in kw:
                    if new in kw:
                        raise TypeError(f"{fn.__name__} got both {new}= and its old name {old}=")
                    warn(f"{old}=", f"{new}=")
                    kw[new] = kw.pop(old)
            return fn(*args, **kw)
        return call
    return decorate
