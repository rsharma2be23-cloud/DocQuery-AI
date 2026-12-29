"""Offline development experiments. Private checkpoints stay under .phase1."""

import json, os
from pathlib import Path
from uuid import uuid4
import numpy as np
from evaluation.datasets import beir
from evaluation.repro import save, digest
from evaluation.metrics import norm, retrieval
from backend.services import bm25, dense_build, vector_store
from backend.services.scope import generation

ROOT = Path(".phase1/phase3")
REPORT = Path("evaluation/reports/phase3")
ROOT.mkdir(exist_ok=True, parents=True)
DATA = {"scifact": "train", "nfcorpus": "dev"}


def workload(name):
    corpus, rows = beir(f".phase1/{name}.zip", name, DATA[name])
    seen = set()
    unique = []
    for row in rows:
        key = norm(row["question"])
        if key not in seen:
            unique.append(row)
            seen.add(key)
    return corpus, unique


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def index(name, corpus):
    model = vector_store.get_embedding_model()
    assert model.key == "mini"
    root = ROOT / name
    root.mkdir(exist_ok=True)
    signature = digest(
        [list(corpus.items()), model.revision, model.batch, model.threads]
    )
    manifest = root / "ready.json"
    if manifest.exists():
        state = read(manifest)
        assert state["signature"] == signature
        return Path(state["directory"])
    blocks = []
    texts = list(corpus.values())
    for i in range(0, len(texts), 128):
        path = root / f"{signature[:12]}-{i}.npy"
        if not path.exists():
            tmp = path.with_suffix(".tmp.npy")
            np.save(
                tmp,
                np.asarray(model.embed_documents(texts[i : i + 128]), dtype="float32"),
            )
            tmp.replace(path)
            print(name, i, flush=True)
        blocks.append(np.load(path, allow_pickle=False))
    path = root / uuid4().hex
    with generation(path):
        meta = [dict(chunk_id=k, document_id=k) for k in corpus]
        dense_build.build(texts, meta, texts, precomputed=np.vstack(blocks))
        bm25.build_bm25_index(texts, meta)
    save(manifest, dict(signature=signature, directory=str(path)))
    return path


def metrics(ids, row):
    scores = retrieval(ids, row["gold"])
    return {
        k: scores[k]
        for k in ("recall@5", "recall@10", "ndcg@5", "ndcg@10", "mrr@10", "hit@5")
    }


def summary(records):
    result = {
        key: float(np.mean([r["scores"][key] for r in records]))
        for key in records[0]["scores"]
    }
    ms = [r["ms"] for r in records]
    return dict(
        result,
        n=len(ms),
        p50=float(np.median(ms)),
        p95=float(np.percentile(ms, 95)),
        qps=1000 / float(np.mean(ms)),
        pairs=float(np.mean([r["pairs"] for r in records])),
    )
