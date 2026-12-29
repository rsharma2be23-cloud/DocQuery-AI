"""Development-only LambdaMART. No promotion without independent gains."""

import os, time
import lightgbm as lgb
from evaluation.phase2 import peak, timed
from backend.services import adaptive as a, rrf
from backend.services.reranker import rerank_candidates
from backend.services.retrieval import hybrid_search_with_diagnostics, retrieval_warning
from backend.services.search_options import SearchOptions
from . import (
    ROOT,
    REPORT,
    read,
    save,
    digest,
    np,
    summary,
    metrics,
    generation,
    workload,
)
from .mining import dataset, identifiers, numbers
from .train import examples, branches
from .splits import partitions

SCHEMA = 1
FIELDS = (
    a.RANK_FIELDS
    + "identifiers numeric_consistency dense_gap sparse_gap fusion_gap".split()
)
MODEL = ROOT / "lambda.txt"


def features(q, d, s, f):
    rows = a.ranking_features(q, d, s, f)
    top = np.max(np.asarray(rows)[:, [0, 1, 4]], axis=0)
    ids = identifiers(q)
    nums = numbers(q)
    for row, (m, _, text) in zip(rows, f):
        if not m.get("heading"):
            row[7] = row[11]
        row.extend(
            [
                len(ids & identifiers(text)),
                int(bool(nums) and nums <= numbers(text)),
                *(top - np.asarray(row)[[0, 1, 4]]),
            ]
        )
    return rows


def train():
    data = dataset()
    x, y, groups = [], [], []
    for row, _, d, s, f, _ in examples("fit"):
        mined = data.get(row["id"])
        if not mined:
            continue
        allowed = set(mined["positive"]) | set(mined["hard"])
        batch = [
            (v, int(m["chunk_id"] in mined["positive"]))
            for (m, _, _), v in zip(f, features(row["question"], d, s, f))
            if m["chunk_id"] in allowed
        ]
        if len({label for _, label in batch}) != 2:
            continue
        groups.append(len(batch))
        for v, label in batch:
            x.append(v)
            y.append(label)
    params = dict(
        objective="lambdarank",
        metric="ndcg",
        learning_rate=0.05,
        num_leaves=7,
        min_data_in_leaf=25,
        num_threads=2,
        seed=43,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )
    start = time.perf_counter()
    model = lgb.train(
        params,
        lgb.Dataset(np.asarray(x), label=y, group=groups, feature_name=FIELDS),
        num_boost_round=48,
    )
    model.save_model(str(MODEL))
    meta = dict(
        params=params,
        schema=SCHEMA,
        fields=FIELDS,
        version=lgb.__version__,
        trees=model.num_trees(),
        seconds=time.perf_counter() - start,
        groups=len(groups),
        positive=sum(y),
        negative=len(y) - sum(y),
        mining=digest(data),
        training=digest([x, y, groups]),
        model=digest(MODEL.read_text()),
        gain=dict(zip(FIELDS, model.feature_importance("gain").tolist())),
    )
    save(REPORT / "lambda.json", meta)
    print(len(groups), len(y), flush=True)


def load():
    meta = read(REPORT / "lambda.json")
    if (
        meta["schema"] != SCHEMA
        or meta["fields"] != FIELDS
        or meta["model"] != digest(MODEL.read_text())
    ):
        raise ValueError("Incompatible LambdaMART")
    return lgb.Booster(model_file=str(MODEL))


def order(model, q, d, s, f, selective):
    if model is None or not f:
        return f, 20
    pred = model.predict(np.asarray(features(q, d, s, f)), num_threads=1)
    if not np.isfinite(pred).all():
        raise ValueError("Invalid scores")
    idx = np.argsort(-pred, kind="stable")
    pairs = (
        6 if selective and len(idx) > 1 and pred[idx[0]] - pred[idx[1]] < 0.65 else 0
    )
    return [f[i] for i in idx], pairs


def request(q, corpus, model, mode):
    options = SearchOptions(
        candidates=0, fusion="weighted" if mode == "weighted" else "rrf", weight=0.65
    )
    docs, info = hybrid_search_with_diagnostics(q, k=40, options=options)
    if retrieval_warning(info):
        raise RuntimeError(info)
    if mode == "weighted":
        return [doc.metadata["chunk_id"] for doc in docs[:10]], 0, False
    d, s, f = branches(dict(info=info), corpus)
    try:
        ranked, n = order(model, q, d, s, f, mode == "selective")
    except (ValueError, lgb.basic.LightGBMError):
        ranked, n = f, 20
    n = min(len(ranked), n)
    if n:
        ranked = rerank_candidates(q, ranked[:n], n) + ranked[n:]
    return [m["chunk_id"] for m, _, _ in ranked[:10]], n, model is None or n == 20


def benchmark():
    assert os.getenv("RAG_CACHE") == "off" and os.getenv("RAG_RANKER") == "L2-int8"
    try:
        model = load()
    except (OSError, ValueError, KeyError, lgb.basic.LightGBMError):
        model = None
    parts = partitions()
    result = {}
    for split, name in [("held", "scifact"), ("external", "nfcorpus")]:
        rows = parts[split]
        assert digest(rows) == read(REPORT / "split.json")[split]["signature"]
        corpus = workload(name)[0]
        base = read(REPORT / f"{name}-deployed.json")["per_query"]
        result[split] = {}
        ready = read(ROOT / name / "ready.json")
        with generation(ready["directory"]):
            for mode in ("weighted", "lambda", "selective"):
                sig = digest(
                    [
                        ready,
                        mode,
                        digest(rows),
                        read(REPORT / "lambda.json")["model"] if model else None,
                        SCHEMA,
                    ]
                )
                folder = ROOT / name / sig
                results = []
                warm = False
                for row in rows:
                    path = folder / (row["id"] + ".json")
                    if not path.exists():

                        def run():
                            return request(row["question"], corpus, model, mode)

                        if not warm:
                            run()
                            warm = True
                        (ids, n, fallback), ms = timed(run)
                        record = dict(
                            scores=metrics(ids, row),
                            ms=ms,
                            pairs=n,
                            peak=peak(),
                            failed=not ids or fallback,
                            ids=ids,
                        )
                        if not fallback:
                            save(path, record)
                    else:
                        record = read(path)
                    results.append(record)
                stats = summary(results)
                delta = np.array(
                    [
                        r["scores"]["ndcg@10"] - base[row["id"]]["scores"]["ndcg@10"]
                        for r, row in zip(results, rows)
                    ]
                )
                stats.update(
                    signature=sig,
                    peak_bytes=max(r["peak"] for r in results),
                    failed=sum(r["failed"] for r in results),
                    delta_ndcg_ci95=np.percentile(
                        np.random.default_rng(43)
                        .choice(delta, (2000, len(delta)))
                        .mean(1),
                        [2.5, 97.5],
                    ).tolist(),
                )
                result[split][mode] = stats
                print(split, mode, stats, flush=True)
                save(ROOT / "ranking-progress.json", result)
    save(REPORT / "ranking.json", result)


if __name__ == "__main__":
    if not MODEL.exists() or not (REPORT / "lambda.json").exists():
        train()
    benchmark()
