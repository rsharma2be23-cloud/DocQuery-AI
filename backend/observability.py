"""Bounded local telemetry. Trace records never include text or data identifiers."""

from bisect import bisect_left
from collections import Counter, deque
from math import isfinite
from threading import Lock
from time import perf_counter

BUCKETS = (
    0.001,
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
    60.0,
    180.0,
)
STAGES = frozenset(
    """
    dense bm25 dense_wall bm25_wall snapshot_wait snapshot_load
    query_embedding vector_lookup fusion rerank rerank_pairs pair_tokenize
    pair_batch pair_compute retrieval_cache_hit retrieval_cache_miss pair_cache_hit
    pair_cache_miss index_build index_queue index_publish index_success index_failed
    index_cancelled pdf_parse pdf_pages pdf_ocr dense_build sparse_build document_embedding
    evidence_selection generation verification correction provider_tokens input_tokens
    output_tokens citation_rejected request_queue request_rejected request_timeout
    request_cancelled stream_complete stream_error stream_cancelled
    answer_answered answer_insufficient answer_degraded directml_fallback
    cuda_fallback
""".split()
)
OPERATIONS = frozenset(
    """
    health ready metrics telemetry upload documents evidence index delete
    job cancel retrieve answer compare summarize extract table answer_stream other
""".split()
)


class Histogram:
    def __init__(self):
        self.counts = [0] * (len(BUCKETS) + 1)
        self.total = 0.0

    def add(self, seconds):
        self.counts[bisect_left(BUCKETS, seconds)] += 1
        self.total += seconds

    def view(self):
        count = sum(self.counts)

        def bound(p):
            running = 0
            for n, high in zip(self.counts, (*BUCKETS, None), strict=True):
                running += n
                if running >= p * count:
                    return high
            return None

        return dict(
            count=count,
            seconds=self.total,
            p50_bound=bound(0.5),
            p95_bound=bound(0.95),
            p99_bound=bound(0.99),
        )

    def prometheus(self, metric, tag):
        running = 0
        for n, high in zip(self.counts, (*BUCKETS, "+Inf"), strict=True):
            running += n
            yield f'{metric}_bucket{{{tag},le="{high}"}} {running}'
        yield f"{metric}_count{{{tag}}} {running}"
        yield f"{metric}_sum{{{tag}}} {self.total}"


class Recorder:
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.started = perf_counter()
        self.lock = Lock()
        self.stages = {}
        self.operations = {}
        self.responses = Counter()
        self.events = Counter()
        self.items = Counter()
        self.trace = deque(maxlen=192)

    def bind(self, request_id):
        started = perf_counter()

        def observe(stage, seconds=0.0, items=0):
            if stage not in STAGES or not isfinite(seconds) or seconds < 0:
                return
            with self.lock:
                self.events[stage] += 1
                self.items[stage] += items
                if seconds:
                    if stage not in self.stages:
                        self.stages[stage] = Histogram()
                    self.stages[stage].add(seconds)
                self.trace.append(
                    dict(
                        request_id=request_id,
                        stage=stage,
                        items=items,
                        ms=round(seconds * 1000, 3),
                        offset_ms=round((perf_counter() - started) * 1000, 3),
                    )
                )

        return observe if self.enabled else None

    def response(self, operation, status, seconds):
        if self.enabled:
            if operation not in OPERATIONS:
                operation = "other"
            with self.lock:
                self.responses[status] += 1
                if operation not in self.operations:
                    self.operations[operation] = Histogram()
                self.operations[operation].add(seconds)

    def snapshot(self):
        with self.lock:
            return dict(
                enabled=self.enabled,
                uptime_seconds=perf_counter() - self.started,
                responses=dict(self.responses),
                events=dict(self.events),
                items=dict(self.items),
                stages={k: v.view() for k, v in self.stages.items()},
                operations={k: v.view() for k, v in self.operations.items()},
                trace=list(self.trace),
            )

    def prometheus(self):
        lines = [
            "# TYPE docquery_requests_total counter",
            "# TYPE docquery_stage_latency_seconds histogram",
            "# TYPE docquery_operation_latency_seconds histogram",
        ]
        with self.lock:
            lines.extend(
                f'docquery_requests_total{{status="{key}"}} {v}'
                for key, v in self.responses.items()
            )
            for stage, n in self.events.items():
                hist = self.stages.get(stage)
                tag = f'stage="{stage}"'
                lines.extend(
                    [
                        f"docquery_stage_total{{{tag}}} {n}",
                        f"docquery_stage_items_total{{{tag}}} {self.items[stage]}",
                        f"docquery_stage_seconds_sum{{{tag}}} {hist.total if hist else 0.0}",
                    ]
                )
                if hist:
                    lines.extend(hist.prometheus("docquery_stage_latency_seconds", tag))
            for operation, hist in self.operations.items():
                tag = f'operation="{operation}"'
                lines.extend(hist.prometheus("docquery_operation_latency_seconds", tag))
                lines.extend(
                    [
                        f"docquery_operation_total{{{tag}}} {sum(hist.counts)}",
                        f"docquery_operation_seconds_sum{{{tag}}} {hist.total}",
                    ]
                )
        return lines


def resources():
    import sys
    import psutil

    process = psutil.Process()
    cpu = process.cpu_times()
    result = dict(
        resident_bytes=process.memory_info().rss, cpu_seconds=cpu.user + cpu.system
    )
    torch = sys.modules.get("torch")
    cuda = getattr(torch, "cuda", None)
    if cuda and cuda.is_initialized():
        result.update(
            cuda_allocated_bytes=cuda.memory_allocated(),
            cuda_reserved_bytes=cuda.memory_reserved(),
        )
    return result
