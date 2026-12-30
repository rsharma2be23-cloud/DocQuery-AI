"""Publish per-query scores and paired comparisons without question text."""

from collections import defaultdict
from statistics import mean
from evaluation.repro import digest, save
from . import ROOT, REPORT, read
from .data import ARCHIVES, load, overlap
from .metrics import coverage, latency, paired, rank_metrics


def average(records):
    return {k: mean(row[k] for row in records) for k in records[0]}


def report():
    domains = {}
    pooled = defaultdict(list)
    for name in ARCHIVES:
        _, queries, prior = load(name, corpus=False)
        flags = overlap(queries, prior)
        domain = domains[name] = {}
        for arm in ("cpu", "cuda", "b1"):
            rows = queries[:16] if arm == "b1" else queries
            records = []
            for q in rows:
                run = read(ROOT / "rank" / arm / name / (digest(q["id"]) + ".json"))
                assert q["id"] == run["id"]
                grades = q["grades"]
                scores = {
                    method: rank_metrics(run[method], grades)
                    for method in ("final", "dense", "lexical", "fused")
                }
                scores["final"]["candidate_recall"] = coverage(
                    run["candidates"], grades
                )
                stages = dict(
                    candidate_miss=not any(set(run["candidates"]) & grades.keys()),
                    rerank_miss=not any(set(run["final"][:5]) & grades.keys()),
                    dense_miss=not any(set(run["dense"]) & grades.keys()),
                    lexical_miss=not any(set(run["lexical"]) & grades.keys()),
                    positive_count=len(grades),
                )
                records.append(
                    dict(
                        id=q["id"],
                        scores=scores,
                        stages=stages,
                        strict=not any(flags[q["id"]].values()),
                        error=run["error"],
                        ms=run["ms"],
                    )
                )
            strict = [r["scores"]["final"] for r in records if r["strict"]]
            domain[arm] = dict(
                n=len(records),
                errors=sum(bool(r["error"]) for r in records),
                metrics={
                    k: average([r["scores"][k] for r in records])
                    for k in records[0]["scores"]
                },
                strict=dict(n=len(strict), metrics=average(strict) if strict else None),
                failure_counts={
                    "no_positive_candidate": sum(
                        r["stages"]["candidate_miss"] for r in records
                    ),
                    "positive_available_but_absent_at_5": sum(
                        not r["stages"]["candidate_miss"] and r["stages"]["rerank_miss"]
                        for r in records
                    ),
                    "dense_empty_lexical_has_positive": sum(
                        r["stages"]["dense_miss"] and not r["stages"]["lexical_miss"]
                        for r in records
                    ),
                    "lexical_empty_dense_has_positive": sum(
                        r["stages"]["lexical_miss"] and not r["stages"]["dense_miss"]
                        for r in records
                    ),
                    "mean_judged_positives": mean(
                        r["stages"]["positive_count"] for r in records
                    ),
                },
                rerank_ablation={
                    metric: paired(
                        [r["scores"]["fused"][metric] for r in records],
                        [r["scores"]["final"][metric] for r in records],
                    )
                    for metric in ("recall@5", "ndcg@10", "ap@20")
                },
                concurrent_collection_latency=latency([r["ms"] for r in records]),
                rows=records,
            )
            pooled[arm] += records
        pairs = {}
        for baseline, alternate, n in (
            ("cpu", "cuda", len(queries)),
            ("b1", "cpu", 16),
            ("b1", "cuda", 16),
        ):
            a, b = (
                [r["scores"]["final"] for r in domain[x]["rows"][:n]]
                for x in (baseline, alternate)
            )
            pairs[f"{baseline}-{alternate}"] = {
                k: paired([r[k] for r in a], [r[k] for r in b]) for k in a[0]
            }
        domain["paired"] = pairs
    aggregate = {}
    for arm, rows in pooled.items():
        aggregate[arm] = dict(
            n=len(rows),
            pooled=average([r["scores"]["final"] for r in rows]),
            macro=average([d[arm]["metrics"]["final"] for d in domains.values()]),
            quality_matched_48=average(
                [
                    r["scores"]["final"]
                    for d in domains.values()
                    for r in d[arm]["rows"][:16]
                ]
            ),
        )
    comparisons = {}
    for before, after, cap in (
        ("cpu", "cuda", None),
        ("b1", "cpu", 16),
        ("b1", "cuda", 16),
    ):
        a, b = (
            [
                r["scores"]["final"]
                for d in domains.values()
                for r in d[arm]["rows"][:cap]
            ]
            for arm in (before, after)
        )
        comparisons[f"{before}-{after}"] = {
            k: paired([r[k] for r in a], [r[k] for r in b]) for k in a[0]
        }
    for domain in domains.values():
        for arm in ("cpu", "cuda", "b1"):
            for row in domain[arm]["rows"]:
                row["scores"] = row["scores"]["final"]
    save(
        REPORT / "retrieval.json",
        dict(domains=domains, aggregate=aggregate, pooled_paired=comparisons),
    )
    for arm, a in aggregate.items():
        print(
            arm,
            a["n"],
            round(a["pooled"]["ndcg@10"], 4),
            round(a["quality_matched_48"]["ndcg@10"], 4),
        )


if __name__ == "__main__":
    report()
