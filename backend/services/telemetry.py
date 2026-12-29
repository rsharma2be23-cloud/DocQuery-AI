"""Low-cardinality optional timing sink. Callers submit counts and durations only."""

from contextvars import ContextVar
from contextlib import contextmanager
from time import perf_counter

sink = ContextVar("docquery_metrics", default=None)


def observe(stage, seconds=0.0, items=0):
    collector = sink.get()
    if collector is not None:
        collector(stage, seconds, items)


@contextmanager
def stage(name):
    if sink.get() is None:
        yield
        return
    start = perf_counter()
    try:
        yield
    finally:
        observe(name, perf_counter() - start)
