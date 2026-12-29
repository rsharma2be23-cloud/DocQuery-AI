"""Deadline-aware branch dispatch. Copy scope independently to each worker."""

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor, CancelledError, TimeoutError
from threading import BoundedSemaphore
from contextvars import copy_context
from time import perf_counter
from .resources import WORKERS
from . import telemetry

_pool = ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix="rag")
_capacity = BoundedSemaphore(WORKERS * 2)
_correction_pool = ThreadPoolExecutor(
    max_workers=1, thread_name_prefix="rag-correction"
)
_correction_slot = BoundedSemaphore(1)


def submit_isolated(fn):
    """Run a bounded outer request while its retrieval branches use the main pool."""
    if not _correction_slot.acquire(blocking=False):
        raise RuntimeError("Correction capacity exhausted")
    try:
        future = _correction_pool.submit(copy_context().run, fn)
    except BaseException:
        _correction_slot.release()
        raise
    future.add_done_callback(lambda _: _correction_slot.release())
    return future


def submit(fn):
    if not _capacity.acquire(blocking=False):
        raise RuntimeError("Branch capacity exhausted")
    try:
        f = _pool.submit(copy_context().run, fn)
    except BaseException:
        _capacity.release()
        raise
    f.add_done_callback(lambda _: _capacity.release())
    return f


def dispatch(dense, sparse, mode=None, timeout=None, cancel=None):
    mode = mode or os.getenv("RAG_DISPATCH", "thread")
    if mode not in ("serial", "thread", "async"):
        raise ValueError(mode)
    info = {"mode": mode}
    outputs = [[], []]
    start = perf_counter()

    def guarded(fn):
        if cancel and cancel.is_set():
            raise CancelledError()
        t = perf_counter()
        val = fn()
        return val, (perf_counter() - t) * 1000, perf_counter()

    pending = []
    for i, (name, fn) in enumerate([("dense", dense), ("bm25", sparse)]):
        seconds = (
            timeout
            if timeout is not None
            else float(os.getenv("RAG_" + name.upper() + "_TIMEOUT", "30"))
        )
        deadline = perf_counter() + seconds
        try:
            if mode == "serial" and seconds <= 0:
                outputs[i], info[name + "_ms"], _ = guarded(fn)
                continue
            future = submit(lambda f=fn: guarded(f))

            def finish(f=future, index=i, label=name, limit=deadline):
                try:
                    while True:
                        if cancel and cancel.is_set():
                            raise CancelledError()
                        remaining = limit - perf_counter()
                        try:
                            val, ms, end = f.result(
                                timeout=max(0, min(0.02, remaining))
                                if cancel
                                else max(0, remaining)
                            )
                            break
                        except TimeoutError:
                            if f.done() or perf_counter() >= limit:
                                raise
                    if end > limit:
                        raise TimeoutError()
                    outputs[index] = val
                    info[label + "_ms"] = ms
                    telemetry.observe(label + "_wall", ms / 1000)
                except Exception as exc:
                    f.cancel()
                    info[label + "_error"] = type(exc).__name__

            if mode == "serial":
                finish()
            else:
                pending.append((future, finish))
        except Exception as exc:
            info[name + "_error"] = type(exc).__name__
    if mode == "async" and pending and not cancel:

        async def wait():
            await asyncio.wait(
                [asyncio.wrap_future(f) for f, _ in pending],
                timeout=max(0, deadline - perf_counter()),
            )

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(wait())
    for _, finish in pending:
        finish()
    info["branch_total_ms"] = (perf_counter() - start) * 1000
    return outputs[0], outputs[1], info
