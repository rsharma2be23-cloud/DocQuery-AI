"""Cooperative request cancellation at stage boundaries."""

from concurrent.futures import CancelledError
from contextvars import ContextVar

request = ContextVar("docquery_cancel_request", default=None)


def checkpoint():
    signal = request.get()
    if signal is not None and signal.is_set():
        raise CancelledError()
