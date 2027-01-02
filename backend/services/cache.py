"""Thread-safe, bounded process caches for immutable retrieval generations."""

from collections import OrderedDict
from threading import Lock
from time import monotonic
import os


class Cache:
    def __init__(self, capacity, max_bytes, ttl):
        self.capacity = capacity
        self.max_bytes = max_bytes
        self.ttl = ttl
        self.data = OrderedDict()
        self.lock = Lock()
        self.bytes = self.hits = self.misses = 0

    def _remove(self, key):
        _, _, size = self.data.pop(key)
        self.bytes -= size

    def get(self, key):
        with self.lock:
            item = self.data.get(key)
            if item and item[0] > monotonic():
                self.data.move_to_end(key)
                self.hits += 1
                return item[1]
            if item:
                self._remove(key)
            self.misses += 1
            return None

    def put(self, key, value, size):
        if size > self.max_bytes:
            return
        with self.lock:
            if key in self.data:
                self._remove(key)
            self.data[key] = monotonic() + self.ttl, value, size
            self.bytes += size
            while self.bytes > self.max_bytes or len(self.data) > self.capacity:
                self._remove(next(iter(self.data)))

    def stats(self):
        with self.lock:
            return {
                "hits": self.hits,
                "misses": self.misses,
                "entries": len(self.data),
                "estimated_bytes": self.bytes,
            }


replay_cache = Cache(capacity=1, max_bytes=16 * 1024**2, ttl=900)
retrieval_cache = Cache(capacity=128, max_bytes=8 * 1024**2, ttl=900)
pair_cache = Cache(capacity=2048, max_bytes=8 * 1024**2, ttl=900)


def enabled():
    return os.getenv("RAG_CACHE", "on") == "on"


def evict_generation(scope):
    from .semantic_cache import _cache as semantic

    for cache, position in (
        (retrieval_cache, lambda k: k[0][0]),
        (pair_cache, lambda k: k[0]),
        (replay_cache, lambda k: k[0]),
        (semantic, lambda k: k[0][0]),
    ):
        with cache.lock:
            for key in tuple(cache.data):
                if position(key) == scope:
                    cache._remove(key)
