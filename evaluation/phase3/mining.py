"""Conservative weak negatives from saved Phase 3A retrieval, never test labels."""

import re
from collections import Counter
from . import ROOT, REPORT, read, save, digest, norm, workload, np
from .train import examples


def identifiers(s):
    return set(re.findall(r"\b(?:[A-Z]{2,}[\w-]*|[A-Za-z]+\d[\w-]*)\b", s))


def numbers(s):
    return set(re.findall(r"\d+(?:\.\d+)?", s))


def eligible(key):
    # Same hash buckets as splits.groups. No validation/held qrels lookup.
    return int(digest(key)[:8], 16) % 10 < 6


def mine():
    corpus = workload("scifact")[0]
    tokens = {k: set(norm(v).split()) for k, v in corpus.items()}
    pool = [k for k in corpus if eligible(k)]
    rng = np.random.default_rng(43)
    result = {}
    counts = Counter()
    for row, record, d, s, f, _ in examples("fit"):
        q = row["question"]
        gold = set(row["gold"])
        skip = gold | set(record["ids"][:3])
        used = [tokens[k] for k in gold]
        fields = identifiers(q)
        nums = numbers(q)
        query = set(norm(q).split())

        def accept(k):
            if k in skip or not eligible(k):
                return False
            t = tokens[k]
            if len(t & query) >= 0.8 * len(query) or any(
                len(t & u) >= 0.6 * len(t | u) for u in used
            ):
                return False
            used.append(t)
            skip.add(k)
            return True

        branches = {
            name: [m["chunk_id"] for m, _, _ in seq]
            for name, seq in (("dense", d), ("bm25", s), ("hybrid", f))
        }
        ids = branches["hybrid"]
        numeric = [
            k
            for k in ids
            if nums
            and numbers(corpus[k]) - nums
            and not nums <= numbers(corpus[k])
            and len(query & tokens[k]) >= 2
        ]
        technical = [k for k in ids if fields & identifiers(corpus[k])]
        hard = {}
        for kind, seq in [
            ("numeric", numeric),
            ("technical", technical),
            *branches.items(),
        ]:
            for key in seq:
                if accept(key):
                    hard[key] = kind
                    counts[kind] += 1
                    break
        ordinary = []
        skip.update(ids)
        for k in rng.permutation(pool):
            if accept(str(k)):
                ordinary.append(str(k))
            if len(ordinary) == len(hard):
                break
        if hard:
            result[row["id"]] = dict(
                positive=sorted(gold), hard=hard, ordinary=ordinary
            )
    assert (
        digest([r for r, *_ in examples("fit")])
        == read(REPORT / "split.json")["fit"]["signature"]
    )
    meta = dict(
        schema=1,
        source=read(REPORT / "split.json")["sources"]["scifact"],
        fit=read(REPORT / "split.json")["fit"]["signature"],
        seed=43,
        queries=len(result),
        positives=sum(len(v["positive"]) for v in result.values()),
        hard=sum(counts.values()),
        ordinary=sum(len(v["ordinary"]) for v in result.values()),
        by_source=dict(counts),
        fingerprint=digest(result),
        method="One per stratum in priority order: numeric mismatch, shared identifier, dense, BM25, RRF. Exclude gold, CE top three, >=80% query containment, >=60% positive or selected Jaccard. Unjudged weak negatives only. Random controls outside union. Fit hash buckets only.",
    )
    save(ROOT / "triplets.json", result)
    save(REPORT / "mining.json", meta)
    return result


def dataset():
    if not (REPORT / "mining.json").exists():
        return mine()
    meta = read(REPORT / "mining.json")
    rows = read(ROOT / "triplets.json") if (ROOT / "triplets.json").exists() else mine()
    assert (
        digest(rows) == meta["fingerprint"]
        and meta["fit"] == read(REPORT / "split.json")["fit"]["signature"]
    )
    return rows
