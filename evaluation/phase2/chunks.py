"""Screen chunk boundaries using production BM25 and development-only labels."""

from backend.services.windows import count, segments, tokenizer
from backend.services import bm25
from backend.services.scope import generation
from . import sample, timed, ROOT
from evaluation.metrics import aggregate, retrieval
from evaluation.repro import save
import numpy as np
import tempfile, json


def test(kind, size, ratio):
    ids, texts, rows = sample()

    def split():
        return [
            (i, t)
            for i, text in zip(ids, texts)
            for t, _, _, _ in segments(text, kind, size, ratio)
        ]

    chunks, ms = timed(split)
    lengths = np.array([count(t) for _, t in chunks])
    limit = tokenizer()[1]
    lost = np.maximum(0, lengths - limit)
    with generation(tempfile.mkdtemp(dir=ROOT)):
        _, build = timed(
            lambda: bm25.build_bm25_index(
                [t for _, t in chunks], [dict(document_id=i) for i, _ in chunks]
            )
        )
        scores = []
        for row in rows:
            hits = bm25.search_bm25(row["question"], 20)
            if bm25.failure.get():
                raise ValueError(bm25.failure.get())
            order = list(dict.fromkeys(m["document_id"] for m, _, _ in hits))
            scores.append(retrieval(order, row["gold"]))
    metrics = aggregate(scores)
    return dict(
        kind=kind,
        requested=size,
        effective=min(size, limit) if kind != "recursive" else None,
        overlap=ratio,
        chunks=len(chunks),
        p50=float(np.median(lengths)),
        max=int(lengths.max()),
        truncated=int(sum(lost > 0)),
        lost=int(lost.sum()),
        split_ms=ms,
        index_ms=build,
        recall5=metrics["recall@5"],
        ndcg10=metrics["ndcg@10"],
    )


def main():
    tok, limit = tokenizer()
    path = ROOT / "chunks.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    for kind in ["recursive", "token", "sentence", "section", "hierarchical"]:
        for size in [400] if kind == "recursive" else [128, 192, 224, 256, 384, 512]:
            for ratio in [0.125] if kind == "recursive" else [0, 0.05, 0.1, 0.15, 0.2]:
                key = f"{kind}-{min(size, limit)}-{ratio}"
                if key not in out:
                    out[key] = test(kind, size, ratio)
                    save(path, out)
    # A synthetic tail fact measures visibility, never used for relevance.
    text = "water " * 310 + "Silverfish."
    tail = {}
    for k in ("recursive", "sentence", "token", "section", "hierarchical"):
        tail[k] = any(
            "silverfish"
            in tok.decode(tok.encode(t, add_special_tokens=False).ids[:limit]).lower()
            for t, *_ in segments(text, k)
        )
    save(
        "evaluation/reports/phase2/chunks.json",
        dict(
            content_limit=limit, synthetic_tail_visible=tail, results=list(out.values())
        ),
    )
    print(limit, tail, len(out))


if __name__ == "__main__":
    main()
