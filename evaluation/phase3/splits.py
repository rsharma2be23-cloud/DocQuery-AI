"""Lock connected positives together before any training or selection."""

from collections import defaultdict
from . import REPORT, DATA, workload, digest, save, norm


def groups(rows):
    parent = {}

    def find(key):
        parent.setdefault(key, key)
        while key != parent[key]:
            key = parent[key]
        return key

    for row in rows:
        root = find(row["gold"][0])
        for key in row["gold"]:
            parent[find(key)] = root
    result = defaultdict(list)
    for row in rows:
        bucket = int(digest(find(row["gold"][0]))[:8], 16) % 10
        result["fit" if bucket < 6 else "validation" if bucket < 8 else "held"].append(
            row
        )
    return result


def partitions():
    science = groups(workload("scifact")[1])
    other = workload("nfcorpus")[1]
    seen = {norm(r["question"]) for rows in science.values() for r in rows}
    science["external"] = [r for r in other if norm(r["question"]) not in seen]
    return science


if __name__ == "__main__":
    from hashlib import sha256
    from pathlib import Path
    from . import read

    report = {}
    for name, rows in partitions().items():
        report[name] = dict(
            queries=len(rows),
            positive_documents=len({d for r in rows for d in r["gold"]}),
            ids=[r["id"] for r in rows],
            signature=digest(rows),
        )
    report["sources"] = {
        name: dict(
            split=split,
            documents=len(workload(name)[0]),
            sha256=sha256(Path(f".phase1/{name}.zip").read_bytes()).hexdigest(),
        )
        for name, split in DATA.items()
    }
    previous = read(REPORT.parent / "phase2" / "confirm-nfcorpus-96ad7b21ebcc.json")
    losses = {}
    for a, b in zip(
        previous["baseline"]["per_query"],
        previous["candidate"]["per_query"],
        strict=True,
    ):
        assert a["id"] == b["id"]
        delta = {
            k: b["metrics"][k] - a["metrics"][k]
            for k in ("recall@5", "ndcg@10", "recall@10", "mrr@10")
        }
        if min(delta.values()) < 0:
            losses[a["id"]] = delta
    report["previous_losses"] = losses
    path = REPORT / "split.json"
    if path.exists():
        assert read(path) == report
    else:
        save(path, report)
    print(
        {k: r["queries"] for k, r in report.items() if "queries" in r},
        report["sources"],
    )
    print(sorted(losses.items(), key=lambda x: x[1]["ndcg@10"])[:3])
