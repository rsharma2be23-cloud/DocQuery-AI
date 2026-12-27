"""One immutable index generation per successful upload. Context-local paths."""

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

_active = ContextVar("generation", default=None)


@contextmanager
def generation(directory):
    token = _active.set(Path(directory))
    try:
        yield
    finally:
        _active.reset(token)


def scoped(path):
    root = _active.get()
    return str(root / Path(path).name) if root else path


def active_generation():
    return _active.get()
