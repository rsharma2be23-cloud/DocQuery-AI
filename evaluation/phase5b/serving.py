"""Four active tenants, a fifth mutation and a separate local decoder competing for CPU."""

from time import perf_counter, sleep
import os, json, sys
from backend.services import bm25
from evaluation.phase5a.load import main
from evaluation.phase4x.generate import server, generate
from evaluation.phase4x import stats
from evaluation.repro import digest
from . import ROOT, REPORT


class Trial:
    def __init__(self, client, profile):
        self.client = client
        self.profile = profile
        self.path = REPORT / f"load-{profile}.json"
        self.expected = {}
        self.results = []

    def verify(self, i, body):
        value = digest(body["passages"])
        assert self.expected.setdefault(i % 16, value) == value

    def decode(self, start):
        for i in range(12):
            sleep(max(0, start + 3 + 5 * i - perf_counter()))
            before = perf_counter()
            try:
                result = generate(
                    self.client,
                    f"Use only evidence E1. Return answer (number only) and sources. E1: Atlas recorded {80 + i} units. How many units did Atlas record?",
                    True,
                )
                raw = json.loads(result["raw"])
                status = (
                    "correct"
                    if raw["answer"] == str(80 + i) and raw["sources"] == ["E1"]
                    else "wrong"
                )
            except Exception as exc:
                status = type(exc).__name__
            self.results.append(
                dict(
                    status=status,
                    ms=1000 * (perf_counter() - before),
                    started_s=before - start,
                )
            )
        self.duration = perf_counter() - start

    def report(self):
        good = [r["ms"] for r in self.results if r["status"] == "correct"]
        return dict(
            profile=self.profile,
            resident=bm25._resident.stats(),
            default_cache=bm25._cached_bm25.cache_info()._asdict(),
            payloads=digest(self.expected),
            generation=dict(
                rows=self.results,
                correct=len(good),
                elapsed_s=self.duration,
                correct_per_second=len(good) / self.duration,
                correct_ms=stats(good) if good else None,
            ),
        )


if __name__ == "__main__":
    profile = sys.argv[1]
    assert profile in ("default", "scoped") and os.environ["RAG_RANKER"] == "L4-cuda"
    os.environ["RAG_LEXICAL_RESIDENCY"] = "multi" if profile == "scoped" else "default"
    with server(
        next((ROOT.parent / "4y/large").glob("*.gguf")), ROOT / "decoder.log"
    ) as (client, _, __):
        main(6, trial=Trial(client, profile))
