"""Paired coverage and ranking audit. Read only saved development outcomes."""

from collections import Counter
from . import REPORT, ROOT, read, save, summary
from .splits import partitions

KEYS = ("recall@5", "recall@10", "mrr@10", "ndcg@10")


def audit(rows, control):
    early = [i for i, r in rows.items() if not r["pairs"]]
    delta = {
        i: {k: r["scores"][k] - control[i]["scores"][k] for k in KEYS}
        for i, r in rows.items()
    }
    bad = [
        i
        for i in early
        if min(delta[i][k] for k in ("recall@5", "recall@10", "ndcg@10")) < -1e-10
    ]
    return dict(
        exits=len(early),
        incorrect=len(bad),
        bad_ids=bad,
        routes=dict(Counter(r["route"] for r in rows.values())),
        worst=sorted(delta, key=lambda i: delta[i]["ndcg@10"])[:5],
        delta=delta,
    )


def compare():
    parts = partitions()
    report = {}
    for split, name in (("held", "scifact"), ("external", "nfcorpus")):
        gold = {r["id"]: set(r["gold"]) for r in parts[split]}
        output = report[split] = {}
        for mode in (
            "deployed",
            "balanced",
            "dense",
            "sparse",
            "hybrid",
            "rule",
            "learned",
        ):
            historic = mode in ("deployed", "balanced")
            prefix = name if historic else split
            data = read(REPORT / f"{prefix}-{mode}.json")
            rows = {i: data["per_query"][i] for i in gold}
            stats = output[mode] = summary(list(rows.values()))
            if historic:
                stats["peak_bytes"] = data["peak_bytes"]
                stats["failed"] = sum(
                    not read(ROOT / name / mode / (i + ".json"))["ids"] for i in rows
                )
                sample = read(REPORT / f"{split}-{mode}-probe32.json")["overall"]
                stats["cpu_pct"] = sample["cpu_pct"]
            else:
                stats.update(data["overall"])
            if mode == "deployed":
                control = rows
                if split == "held":
                    stats["qps_without_175"] = summary(
                        [v for i, v in rows.items() if i != "175"]
                    )["qps"]
            if mode in ("rule", "learned"):
                stats.update(audit(rows, control))
                for i in stats["worst"]:
                    base = read(ROOT / name / "deployed" / (i + ".json"))
                    positions = [
                        j + 1
                        for j, r in enumerate(base["info"]["rrf_results"])
                        if r["chunk_id"] in gold[i]
                    ]
                    print(
                        split,
                        mode,
                        i,
                        rows[i]["route"],
                        positions,
                        stats["delta"][i]["ndcg@10"],
                    )
            print(
                split,
                mode,
                *[
                    round(stats[k], 4)
                    for k in (*KEYS, "p50", "p95", "qps", "cpu_pct", "pairs")
                ],
                round(stats["peak_bytes"] / 2**20),
                stats["failed"],
                stats.get("exits"),
                stats.get("incorrect"),
                stats.get("qps_without_175"),
            )
    losses = read(REPORT / "split.json")["previous_losses"]
    positions = {}
    for i in losses:
        base = read(ROOT / "nfcorpus" / "deployed" / (i + ".json"))
        positions[i] = [
            j + 1
            for j, r in enumerate(base["info"]["rrf_results"])
            if r["chunk_id"] in gold[i]
        ]
    print(positions)
    report["prior_loss_rrf_gold_positions"] = positions

    def probe(label):
        return read(REPORT / f"external-{label}-probe32.json")["per_query"]

    five, twenty = probe("five"), probe("deployed")
    assert five.keys() == twenty.keys()
    report["five_vs_twenty"] = audit(five, twenty)
    print("five worst", report["five_vs_twenty"]["worst"])
    save(REPORT / "comparison.json", report)


if __name__ == "__main__":
    compare()
