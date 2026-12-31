"""Development ledger. Compare only identical query cohorts, separate shared-pool pilots."""

from . import OUT, read, compact
from .data import DEV
from evaluation.phase4c.metrics import paired, latency
import numpy as np


def main():
    ledger = {}
    for wave in "BCDEF":
        for path in sorted(OUT.glob(f"{wave}-scifact-*.json")):
            if path.stem.endswith("-96"):
                continue
            tag = path.name.split("-scifact-")[1]
            runs = {d: read(OUT / f"{wave}-{d}-{tag}") for d in DEV}
            n = len(runs["scifact"]["rows"])
            assert n <= 64
            samples = []
            before = []
            lat = []
            for d, r in runs.items():
                ctrl = read(OUT / f"B-{d}-granite.json")["rows"][:n]
                assert [q["id"] for q in ctrl] == [q["id"] for q in r["rows"]]
                before.extend(q["scores"]["ndcg@10"] for q in ctrl)
                samples.extend(q["scores"] for q in r["rows"])
                lat.extend(q["ms"] for q in r["rows"])
            pooled = {k: float(np.mean([r[k] for r in samples])) for k in samples[0]}
            ledger[wave + "-" + tag[:-5]] = dict(
                n=2 * n,
                domains={k: v["mean"] for k, v in runs.items()},
                pooled=pooled,
                macro=pooled,
                vs_granite=paired(before, [r["ndcg@10"] for r in samples]),
                latency_ms=latency(lat),
                cost=runs["scifact"]["meta"].get("cost", "see source protocol"),
            )
    compact(OUT / "development.json", ledger)
    print(len(ledger), "matched comparisons")


if __name__ == "__main__":
    main()
