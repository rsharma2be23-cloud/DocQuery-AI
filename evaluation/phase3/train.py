"""Grouped supervision using SciFact fit rows only."""

from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from backend.services import adaptive as a, learned
from backend.services.rrf import rrf_merge
from . import ROOT, REPORT, read, save, metrics, workload, np, digest
from .splits import partitions


def branches(record, corpus):
    info = record["info"]

    def branch(name, score):
        return [
            (
                dict(chunk_id=r["chunk_id"], document_id=r["chunk_id"]),
                r[score],
                corpus[r["chunk_id"]],
            )
            for r in info[name]
        ]

    dense = branch("dense_results", "distance")
    sparse = branch("bm25_results", "score")
    return dense, sparse, rrf_merge(dense, sparse)


def examples(split):
    name = "nfcorpus" if split == "external" else "scifact"
    corpus = workload(name)[0]
    for row in partitions()[split]:
        record = read(ROOT / name / "deployed" / (row["id"] + ".json"))
        dense, sparse, fused = branches(record, corpus)
        yield (
            row,
            record,
            dense,
            sparse,
            fused,
            a.features(row["question"], dense, sparse),
        )


def linear(x, y, **kwargs):
    scaler = StandardScaler().fit(x)
    clf = LogisticRegression(max_iter=500, C=0.2, random_state=42, **kwargs).fit(
        scaler.transform(x), y
    )
    return dict(
        schema=learned.SCHEMA,
        mean=scaler.mean_.tolist(),
        scale=scaler.scale_.tolist(),
        weights=clf.coef_.tolist(),
        bias=clf.intercept_.tolist(),
        classes=clf.classes_.tolist(),
    )


def targets(row, record, dense, sparse, fused):
    # Only use observed rankings. Ten-candidate uncertainty handling is
    # chosen on validation and is not imputed from truncated top tens.
    utility = {}
    for route in ("hybrid", "dense", "sparse", "full"):
        seq = [m["chunk_id"] for m, _, _ in a.branch_order(route, dense, sparse, fused)]
        scores = record["scores"] if route == "full" else metrics(seq[:10], row)
        utility[route] = (
            scores["ndcg@10"]
            + 0.5 * scores["recall@5"]
            + 0.25 * scores["recall@10"]
            - 0.001 * a.depth(route)
        )
    return max(utility, key=utility.get) if max(utility.values()) > 0 else "correct"


def train():
    query_features = []
    labels = []
    diffs = []
    ids = []
    for row, record, dense, sparse, fused, x in examples("fit"):
        ids.append(row["id"])
        query_features.append(x)
        labels.append(targets(row, record, dense, sparse, fused))
        vectors = np.asarray(a.ranking_features(row["question"], dense, sparse, fused))
        good = np.array([m["chunk_id"] in row["gold"] for m, _, _ in fused])
        for positive in vectors[good]:
            diffs.extend(positive - vectors[~good][:8])
    signature = digest(ids)
    policy = linear(query_features, labels, class_weight="balanced")
    rank = linear(
        np.vstack([diffs, -np.asarray(diffs)]),
        [1] * len(diffs) + [0] * len(diffs),
        fit_intercept=False,
    )
    rank["fields"] = a.RANK_FIELDS
    for name, m in [("policy", policy), ("rank", rank)]:
        save(ROOT / (name + ".json"), m | dict(fit=signature))
    save(
        REPORT / "training.json",
        dict(
            schema=learned.SCHEMA,
            fit=signature,
            queries=len(ids),
            pairs=len(diffs),
            route_counts=dict(Counter(labels)),
            importance=dict(zip(a.RANK_FIELDS, np.abs(rank["weights"][0]).tolist())),
        ),
    )


if __name__ == "__main__":
    train()
