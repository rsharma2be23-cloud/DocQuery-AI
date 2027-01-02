"""Paired two-hop evaluation with public HotpotQA distractors."""

import re
import numpy as np
from pyarrow.parquet import read_table
from evaluation.phase4x.branches import lexical
from backend.services.quality_ranking import order, scale
from . import ROOT, OLD, key, read, digest, report, average, cache


def diffuse(seed, edges):
    graph = edges + np.eye(len(seed))
    transition = graph / graph.sum(1, keepdims=True)
    restart = np.exp(4 * scale(seed))
    restart /= restart.sum()
    p = restart
    for _ in range(12):
        p = 0.35 * restart + 0.65 * p @ transition
    return p


def vectors(model, texts):
    import torch
    import torch.nn.functional as F

    with torch.inference_mode():
        inp = model.tok(
            texts, padding=True, truncation=True, max_length=512, return_tensors="pt"
        ).to("cuda")
        h = model.model(**inp).last_hidden_state.float()
        cls = F.normalize(h[:, 0], dim=1)
        pooled = []
        for i, n in enumerate(inp.attention_mask.sum(1).tolist()):
            pooled.append(
                F.normalize(
                    torch.stack([s.mean(0) for s in h[i, 1 : n - 1].split(48)]), dim=1
                )
                .cpu()
                .numpy()
            )
    return cls.cpu().numpy(), pooled


def main():
    from .embeddings import Encoder

    model = Encoder("granite")
    skip = {r["id"] for r in read(OLD.parent / "phase4c/qa-manifest.json")["cases"]}
    skip.update(
        str(x["row"].get("id", x["row"].get("_id")))
        for x in read(ROOT.parent / "phase3/hotpot-dev24.json")["rows"]
    )
    file = ROOT.parent / "4c/hotpot-dev.parquet"
    items = sorted(
        [r for r in read_table(file).to_pylist() if r["id"] not in skip],
        key=lambda r: key("8graph" + r["id"]),
    )[:96]
    runs = []
    for r in items:
        ctx = r["context"]
        titles = ctx["title"]
        bodies = [" ".join(s) for s in ctx["sentences"]]
        texts = [a + " | " + b for a, b in zip(titles, bodies)]
        q = r["question"]
        dest = ROOT / "graph" / (digest([q, texts]) + ".npz")
        if not dest.exists():
            dense, children = vectors(model, [q] + texts)
            parent = dense[1:] @ dense[0]
            child = np.array([(x @ children[0].mean(0)).max() for x in children[1:]])
            cos = dense[1:] @ dense[1:].T
            lex = lexical(texts, "tuned")(q)
            edges = np.array(
                [
                    [
                        float(
                            i != j
                            and re.search(
                                r"\b" + re.escape(t.split(" (")[0]) + r"\b", body, re.I
                            )
                            is not None
                        )
                        for j, t in enumerate(titles)
                    ]
                    for i, body in enumerate(bodies)
                ]
            )
            cache(dest, parent=parent, child=child, cos=cos, lex=lex, edges=edges)
        z = dict(np.load(dest))
        base = 0.7 * scale(z["parent"]) + 0.3 * scale(z["lex"])
        graph = np.maximum(z["cos"] - 0.45, 0)
        scores = dict(
            parent=z["parent"],
            hybrid=base,
            late=0.8 * base + 0.2 * scale(z["child"]),
            semantic=diffuse(base, graph),
            links=diffuse(base, z["edges"]),
            mixed=diffuse(base, z["edges"] + graph),
        )
        gold = set(r["supporting_facts"]["title"])
        m = {}
        for label, s in scores.items():
            got = set(np.array(titles)[order(s, 2)])
            m[label] = dict(recall2=len(gold & got) / len(gold), both=int(gold <= got))
        runs.append(dict(id=r["id"], kind=r["type"], metrics=m))
    summary = {
        group: {
            k: average(
                [x["metrics"][k] for x in runs if group == "all" or x["kind"] == group]
            )
            for k in scores
        }
        for group in ["all", "bridge", "comparison"]
    }
    report("F", dict(runs=runs, summary=summary))
    print(summary["all"])


if __name__ == "__main__":
    main()
