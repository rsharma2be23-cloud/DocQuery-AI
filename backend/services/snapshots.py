"""Writer-preferring leases for private API generations and their native tasks."""

from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from threading import Condition, RLock

active = ContextVar("api_snapshot", default=None)


class Readers:
    def __init__(self):
        self.cv = Condition()
        self.readers = 0
        self.writers = 0

    def retain(self):
        with self.cv:
            self.readers += 1

    def release(self):
        with self.cv:
            self.readers -= 1
            if not self.readers:
                self.cv.notify_all()

    @contextmanager
    def read(self, pool):
        with self.cv:
            self.cv.wait_for(
                lambda: not self.writers and (pool is not None or not self.readers)
            )
            self.retain()
        token = active.set((self, pool))
        try:
            yield
        finally:
            active.reset(token)
            self.release()

    @contextmanager
    def publish(self):
        with self.cv:
            self.writers += 1
            try:
                self.cv.wait_for(lambda: not self.readers)
                yield
            finally:
                self.writers -= 1
                self.cv.notify_all()


def submit(pool, fn):
    """A timed-out Future may still access its generation after the HTTP request."""
    current = active.get()
    if not current:
        return pool.submit(copy_context().run, fn)
    gate, _ = current
    gate.retain()
    try:
        task = pool.submit(copy_context().run, fn)
    except BaseException:
        gate.release()
        raise
    task.add_done_callback(lambda _: gate.release())
    return task


class Clients:
    """Bound idle Chroma resources per owner. Never evict an active user."""

    def __init__(self, limit=4):
        self.lock = RLock()
        self.entries = OrderedDict()
        self.limit = limit

    @contextmanager
    def acquire(self, path):
        from .local_chroma import persistent

        with self.lock:
            if path not in self.entries:
                self.entries[path] = (persistent(path), 0)
            client, n = self.entries[path]
            self.entries[path] = (client, n + 1)
            self.entries.move_to_end(path)
        try:
            yield client
        finally:
            with self.lock:
                self.entries[path] = (client, self.entries[path][1] - 1)
                for key, (_, count) in list(self.entries.items()):
                    if len(self.entries) <= self.limit:
                        break
                    if not count:
                        self.close(key)

    def close(self, path=None):
        with self.lock:
            for key, (client, n) in list(self.entries.items()):
                if path is None or path == key:
                    if n:
                        raise RuntimeError("Generation still in use")
                    client.close()
                    del self.entries[key]
