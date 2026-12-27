"""Binary relevance. Missing subjective annotations stay absent."""

import re
from collections import Counter
from math import log2
from statistics import mean


def ratio(a, b):
    return a / b if b else 0.0


def retrieval(
    ranked,
    gold,
    *,
    candidates=None,
    before=None,
    exact=None,
    docs=None,
    gold_docs=None,
    evidence=None,
    gold_evidence=None,
    contexts=None,
):
    gold = set(gold)
    if not gold:
        raise ValueError("Use abstention metrics for unanswerable examples")
    if len(set(ranked)) != len(ranked):
        raise ValueError("Duplicate ranked IDs")
    hits = [int(x in gold) for x in ranked]
    out = {}
    for k in (1, 3, 5, 10, 20):
        n = sum(hits[:k])
        out[f"recall@{k}"] = n / len(gold)
        if k in (1, 5, 10):
            out[f"hit@{k}"] = int(n > 0)
        if k in (5, 10):
            out[f"precision@{k}"] = n / k
            dcg = lambda scores: sum(v / log2(i + 2) for i, v in enumerate(scores))
            out[f"ndcg@{k}"] = dcg(hits[:k]) / dcg([1] * min(k, len(gold)))
    ranks = [i for i, h in enumerate(hits[:10], 1) if h]
    out["mrr@10"] = 1 / ranks[0] if ranks else 0
    out["ap@10"] = sum(i / r for i, r in enumerate(ranks, 1)) / len(gold)
    if candidates is not None:
        out["candidate_recall"] = len(gold.intersection(candidates)) / len(gold)
    if before is not None:
        out["uplift_ndcg@5"] = out["ndcg@5"] - retrieval(before, gold)["ndcg@5"]
    for key, pred, ref in [
        ("ann_recall", ranked, exact),
        ("document_coverage", docs, gold_docs),
        ("evidence_coverage", evidence, gold_evidence),
    ]:
        if ref:
            if pred is None:
                raise ValueError(key)
            seq = pred[: len(ref)] if key == "ann_recall" else pred
            out[key] = len(set(ref).intersection(seq)) / len(set(ref))
    if contexts:
        out["context_redundancy"] = 1 - len({norm(t) for t in contexts}) / len(contexts)
    return out


def norm(s):
    return " ".join(re.findall(r"\w+", s.casefold()))


def prf(tp, pred, gold):
    return {
        "precision": ratio(tp, pred),
        "recall": ratio(tp, gold),
        "f1": ratio(2 * tp, pred + gold),
    }


def generation(row):
    pred = row["answer"]
    refs = row["references"]

    def score(ref):
        a, b = Counter(norm(pred).split()), Counter(norm(ref).split())
        return (
            prf(sum((a & b).values()), sum(a.values()), sum(b.values()))["f1"]
            if a or b
            else 1
        )

    out = {
        "exact_match": int(any(norm(pred) == norm(r) for r in refs)),
        "token_f1": max(map(score, refs)),
    }
    if "numbers" in row:
        nums = re.findall(r"[-+]?\d*\.?\d+", pred.replace(",", ""))
        out["numerical_correctness"] = int(
            sorted(map(float, nums)) == sorted(map(float, row["numbers"]))
        )
    if "resolved" in row:
        out["followup_resolution_accuracy"] = int(
            norm(row["resolved"]) == norm(row["gold_resolution"])
        )
    if row.get("required_documents"):
        ref = set(row["required_documents"])
        out["comparison_coverage"] = len(
            ref.intersection(row["covered_documents"])
        ) / len(ref)
    review = row.get("review", {})
    for key, field in [
        ("answer_correctness", "correct"),
        ("faithfulness", "supported_claims"),
        ("citation_precision", "valid_citations"),
        ("citation_completeness", "cited_claims"),
        ("summary_factual_consistency", "supported_summary_claims"),
    ]:
        if review.get(field):
            if any(type(v) != bool for v in review[field]):
                raise ValueError(field)
            out[key] = mean(review[field])
    if "faithfulness" in out:
        out["unsupported_claim_rate"] = 1 - out["faithfulness"]
    return out


def aggregate(rows):
    if not rows:
        raise ValueError("Empty evaluation")
    metrics = [r.copy() for r in rows]
    return {
        ("map@10" if k == "ap@10" else k): mean(m[k] for m in metrics if k in m)
        for k in sorted(set().union(*metrics))
    }


def reliability(rows):
    out = {}
    abst = [r for r in rows if "abstained" in r]
    if abst:
        out["abstention"] = prf(
            sum(r["abstained"] and not r["answerable"] for r in abst),
            sum(r["abstained"] for r in abst),
            sum(not r["answerable"] for r in abst),
        )
    counts = {}
    for i, r in enumerate(rows):
        if "gold_fields" not in r:
            continue
        for field in set(r["fields"]) | set(r["gold_fields"]):
            p, g = counts.setdefault(field, (set(), set()))
            for target, key in [(p, "fields"), (g, "gold_fields")]:
                target.update((i, v.strip().casefold()) for v in r[key].get(field, []))
    if counts:
        triples = [(len(p & g), len(p), len(g)) for p, g in counts.values() if p or g]
        if triples:
            out["extraction_micro_f1"] = prf(*map(sum, zip(*triples)))["f1"]
            out["extraction_macro_f1"] = mean(prf(*t)["f1"] for t in triples)
    return out
