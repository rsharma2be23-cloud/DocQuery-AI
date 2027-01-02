"""Post-freeze semantic overlap audit, without filtering results."""

import numpy as np
from evaluation.metrics import norm
from evaluation.phase7.data import archive, dataset
from evaluation.phase7.dense import Dense
from evaluation.phase4c.data import load
from evaluation.phase4c.qa_data import squad
from .. import OLD, ROOT, OUT, TEST, DEV, read, key, digest, report, checksum, cache
from ..protocol import dev


def run():
    plan = read(OUT / "lock.json")
    prior = []
    for d in DEV:
        prior.extend(r["question"] for r in dev(d)[1])
        prior.extend(r["question"] for r in load(d, corpus=False)[1])
        if d != "fiqa":
            prior.extend(r["question"] for r in dataset(d)[1])
    for d in ("scifact", "fiqa"):
        prior.extend(r["q"] for r in read(ROOT.parent / f"7/mine-{d}.json"))
    fresh = []
    domains = {}
    for d in TEST:
        docs, rows = archive(d, "test")
        lookup = {r["id"]: r["question"] for r in rows}
        prior.extend(lookup[i] for i in read(OLD / f"split-{d}.json")["ids"])
        fresh.extend(lookup[i] for i in plan[d]["ids"])
        domains[d] = dict(
            documents=len(docs),
            self_ids=len(set(plan[d]["ids"]) & docs.keys()),
            previous_document_overlap=read(OLD / "audit.json")[d][
                "historical_document"
            ],
        )
    prior = sorted(set(prior))
    model = Dense("granite")

    def embed(texts):
        out = []
        texts = sorted(texts, key=len)
        for i in range(0, len(texts), 96):
            part = texts[i : i + 96]
            file = ROOT / "audit" / (digest(part) + ".npz")
            if not file.exists():
                cache(
                    file,
                    x=np.vstack(
                        [
                            model.encode(part[j : j + 12], True)
                            for j in range(0, len(part), 12)
                        ]
                    ),
                )
            with np.load(file) as z:
                out.append(z["x"])
        return np.vstack(out)

    x = embed(fresh)
    v = x @ embed(prior).T
    w = x @ x.T
    np.fill_diagonal(w, 0)
    qa_ids = set(plan["qa"]["ids"])
    train = {norm(q["question"]) for _, _, q in squad("squad-train.json")}
    qa = [
        (t, norm(q["question"]))
        for t, c, q in squad("squad-dev.json")
        if q["id"] in qa_ids
    ]
    assert (
        checksum(ROOT.parent / "4c/squad-dev.json")
        == plan["qa"]["sources"]["squad-dev.json"]
    )
    result = dict(
        domains=domains,
        prior=len(prior),
        normalized_overlap=len(set(map(norm, fresh)) & set(map(norm, prior))),
        repeated=len(fresh) - len(set(map(norm, fresh))),
        near_prior=int((v.max(1) >= 0.95).sum()),
        near_within=int((w >= 0.95).sum() // 2),
        max_prior=float(v.max()),
        max_within=float(w.max()),
        qa_train_overlap=sum(q in train for t, q in qa),
        qa_articles=len({t for t, q in qa}),
        qa_unique=len({q for t, q in qa}),
    )
    report("audit", result)
    print(result)


if __name__ == "__main__":
    run()
