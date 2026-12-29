"""Contrastive Sentence Transformers projection on frozen Phase 2 MiniLM."""

import argparse, time
from hashlib import sha256
import numpy as np
import torch
from torch.nn import functional as F
from sentence_transformers.base.modules.dense import Dense
from backend.services import vector_store
from evaluation.phase2 import peak, timed
from evaluation.metrics import retrieval
from . import ROOT, REPORT, read, save, workload, index, digest
from .splits import partitions
from .mining import dataset


def vectors(name):
    corpus = workload(name)[0]
    index(name, corpus)
    signature = read(ROOT / name / "ready.json")["signature"]
    docs = np.vstack(
        [
            np.load(ROOT / name / f"{signature[:12]}-{i}.npy", allow_pickle=False)
            for i in range(0, len(corpus), 128)
        ]
    )
    return corpus, docs, signature


def queries(split, rows, signature):
    assert digest(rows) == read(REPORT / "split.json")[split]["signature"]
    path = ROOT / f"queries-{split}-{digest([signature, rows])[:16]}.npy"
    if not path.exists():
        encoder = vector_store.get_embedding_model()
        matrix = np.asarray(
            [encoder.embed_query(r["question"]) for r in rows], dtype=np.float32
        )
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, matrix)
        tmp.replace(path)
    return np.load(path, allow_pickle=False)


def project(matrix, w):
    if w is None:
        return matrix
    return F.normalize(torch.from_numpy(matrix) @ w.T).numpy()


def score(q, docs, rows, corpus):
    keys = list(corpus)
    scores = []
    for v, row in zip(q, rows, strict=True):
        ids = [keys[j] for j in np.argsort(-(docs @ v), kind="stable")[:10]]
        r = retrieval(ids, row["gold"])
        scores.append(
            {
                k: r[k]
                for k in ("recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10")
            }
        )
    return scores


def mean(scores):
    return {k: float(np.mean([s[k] for s in scores])) for k in scores[0]}


def batches(data, rows, keys, kind):
    lookup = {k: i for i, k in enumerate(keys)}
    for i, row in enumerate(rows):
        if row["id"] not in data:
            continue
        v = data[row["id"]]
        for k in v["positive"]:
            yield i, [lookup[k]] + [lookup[z] for z in sorted(v[kind])]


def train(kind, data, parts, corpus, docs, sig, args):
    cfg = dict(
        schema=2,
        kind=kind,
        seed=43,
        batch=args.batch,
        lr=args.lr,
        fit=digest(data),
        index=sig,
        validation=digest(parts["validation"]),
        temperature=0.05,
    )
    run = digest(cfg)
    checkpoint = ROOT / f"projection-{run}.pt"
    q = queries("fit", parts["fit"], sig)
    val = queries("validation", parts["validation"], sig)
    pairs = list(batches(data, parts["fit"], corpus, kind))
    head = Dense(
        384, 384, bias=False, activation_function=None, init_weight=torch.eye(384)
    )
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr)

    def transform(x):
        return F.normalize(
            head({"sentence_embedding": torch.from_numpy(x)})["sentence_embedding"],
            dim=-1,
        )

    history = []
    best = None
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert state["signature"] == run
        history, best = state["history"], state["best"]
        head.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
    for epoch in range(len(history), args.epochs):
        if best and len(history) - best["epoch"] >= 2:
            break
        start = time.perf_counter()
        cpu = time.process_time()
        losses = []
        order = np.random.default_rng(43 + epoch).permutation(len(pairs))
        for offset in range(0, len(order), args.batch):
            indices, candidates = zip(
                *(pairs[j] for j in order[offset : offset + args.batch])
            )
            width = max(map(len, candidates))
            ids = np.array([row + [-1] * (width - len(row)) for row in candidates])
            logits = (
                transform(q[list(indices)])[:, None, :] * transform(docs[ids])
            ).sum(-1) / cfg["temperature"]
            logits = logits.masked_fill(torch.from_numpy(ids < 0), -torch.inf)
            loss = F.cross_entropy(logits, torch.zeros(len(indices), dtype=torch.long))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.extend([loss.item()] * len(indices))
        weight = head.linear.weight.detach().clone()
        metrics = mean(
            score(
                project(val, weight), project(docs, weight), parts["validation"], corpus
            )
        )
        history.append(
            dict(
                epoch=epoch + 1,
                loss=float(np.mean(losses)),
                validation=metrics,
                seconds=time.perf_counter() - start,
                cpu_seconds=time.process_time() - cpu,
                peak_bytes=peak(),
            )
        )
        if best is None or metrics["ndcg@10"] > best["quality"]:
            best = dict(epoch=epoch + 1, quality=metrics["ndcg@10"], weight=weight)
        tmp = checkpoint.with_suffix(".tmp")
        torch.save(
            dict(
                signature=run,
                history=history,
                best=best,
                model=head.state_dict(),
                optimizer=optimizer.state_dict(),
            ),
            tmp,
        )
        tmp.replace(checkpoint)
        print(kind, epoch + 1, history[-1]["loss"], best["quality"], flush=True)
    w = best["weight"]
    version = sha256(w.numpy().tobytes()).hexdigest()
    np.save(ROOT / f"projection-{version}.npy", w.numpy())
    return w, dict(
        config=cfg,
        version=version,
        examples=len(pairs),
        history=history,
        best_epoch=best["epoch"],
    )


def errors(rows, corpus, docs, q, name):
    # Fixed hardest non-gold from deployed CE top ten, identical across arms.
    lookup = {k: i for i, k in enumerate(corpus)}
    lost = []
    for row, v in zip(rows, q):
        ids = read(ROOT / name / "deployed" / (row["id"] + ".json"))["ids"]
        negative = next((k for k in ids if k not in row["gold"]), None)
        if negative:
            lost.append(
                float(
                    docs[lookup[negative]] @ v
                    >= max(docs[lookup[k]] @ v for k in row["gold"])
                )
            )
    return dict(comparable=len(lost), unjudged_above_best_rate=float(np.mean(lost)))


def probe(rows, corpus, matrix, w):
    encoder = vector_store.get_embedding_model()
    texts = list(corpus.values())[:32]

    def build():
        return project(np.asarray(encoder.embed_documents(texts), dtype=np.float32), w)

    _, ms = timed(build)
    emb = []
    full = []
    for row in sorted(rows, key=lambda r: digest(r["id"]))[:32]:
        v, elapsed = timed(
            lambda: project(
                np.asarray([encoder.embed_query(row["question"])], dtype=np.float32), w
            )[0]
        )
        _, search = timed(lambda: np.argsort(-(matrix @ v), kind="stable")[:10])
        emb.append(elapsed)
        full.append(elapsed + search)
    return dict(
        n=32,
        documents_per_second=32000 / ms,
        embedding_p95_ms=float(np.percentile(emb, 95)),
        retrieval_p95_ms=float(np.percentile(full, 95)),
        qps=1000 / float(np.mean(full)),
        peak_bytes=peak(),
    )


def main(args):
    torch.manual_seed(43)
    torch.set_num_threads(2)
    parts = partitions()
    data = dataset()
    corpus, docs, sig = vectors("scifact")
    encoder = vector_store.get_embedding_model()
    result = dict(
        base=encoder.name,
        revision=encoder.revision,
        models={"original": {"version": "original"}},
    )
    heads = {"original": None}
    for kind in ("ordinary", "hard"):
        heads[kind], result["models"][kind] = train(
            kind, data, parts, corpus, docs, sig, args
        )
    used = {k for v in data.values() for branch in v.values() for k in branch}
    for split, name in [("held", "scifact"), ("external", "nfcorpus")]:
        if split == "external":
            corpus, docs, sig = vectors(name)
        rows = parts[split]
        q = queries(split, rows, sig)
        result[split] = {}
        for kind, w in heads.items():
            version = digest([sig, result["models"][kind]["version"]])
            path = ROOT / name / f"flat-{version}.npy"
            if not path.exists():
                tmp = path.with_suffix(".tmp.npy")
                np.save(tmp, project(docs, w))
                tmp.replace(path)
            matrix = np.load(path, allow_pickle=False)
            projected = project(q, w)
            scores = score(projected, matrix, rows, corpus)
            unseen = [
                s
                for s, r in zip(scores, rows)
                if split == "external" or used.isdisjoint(r["gold"])
            ]
            stats = dict(
                mean(scores),
                index=version,
                n=len(rows),
                unseen=dict(mean(unseen), n=len(unseen)),
                hard_errors=errors(rows, corpus, matrix, projected, name),
                live=probe(rows, corpus, matrix, w),
            )
            result[split][kind] = stats
            print(split, kind, stats["ndcg@10"], flush=True)
    path = REPORT / "embeddings.json"
    if path.exists():
        path = ROOT / f"embeddings-{digest(vars(args))}.json"
    save(path, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", "--accumulate", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.00025)
    args = parser.parse_args()
    if min(args.epochs, args.batch) < 1 or not 0 < args.lr < 1:
        parser.error("Invalid training settings")
    main(args)
