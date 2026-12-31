"""Post-freeze paired diagnostics. Retain the complete primary cohort."""

from . import OUT, read, save
from .data import TEST, dataset
from evaluation.phase4c.metrics import paired
from evaluation.metrics import norm


def run():
    results = {}
    pairs = (("balanced", "hybrid"), ("hybrid", "maximum"), ("balanced", "maximum"))
    all_rows = {k: [] for k in ("fast", "balanced", "hybrid", "maximum")}
    unique = []
    seen = set()
    for domain in TEST:
        _, rows = dataset(domain)
        for i, r in enumerate(rows):
            text = norm(r["question"])
            if text not in seen:
                unique.append(len(all_rows["fast"]) + i)
            seen.add(text)
        runs = {k: read(OUT / f"G-{domain}-{k}.json")["rows"] for k in all_rows}
        for name, records in runs.items():
            assert [r["id"] for r in records] == [r["id"] for r in rows]
            all_rows[name].extend(records)
        results[domain] = contrasts(runs, pairs)
    results["pooled"] = contrasts(all_rows, pairs)
    results["unique_sensitivity"] = contrasts(
        {k: [v[i] for i in unique] for k, v in all_rows.items()}, (("fast", "maximum"),)
    )
    save(OUT / "ablation.json", results)


def contrasts(runs, pairs):
    out = {}
    for a, b in pairs:
        changes = {}
        for metric in ("ndcg@10", "ndcg@1", "recall@10", "candidate_recall", "rr@10"):
            changes[metric] = paired(
                *[[r["scores"][metric] for r in runs[k]] for k in (a, b)]
            )
        out[f"{a}_to_{b}"] = changes
    return out


if __name__ == "__main__":
    run()
