"""Development only. Rewrites never become evidence or training labels."""

from time import perf_counter
import numpy as np
import re, sys
from . import OUT, ROOT, save, read, digest
from .data import DEV, dataset
from .dense import Dense, index
from .candidates import features, report, ranks, blend, resources


def rewrites():
    from evaluation.phase4x.generate import server, ROOT as X

    model = next((X / "qwen").glob("*.gguf"))
    with server(model, ROOT / "rewrite.log") as (client, process, cold):
        for d in DEV:
            _, rows = dataset(d)
            for row in rows[:64]:
                q = row["question"]
                path = ROOT / "rewrites" / (digest(q) + ".json")
                if path.exists():
                    continue
                prompt = (
                    "Write a short hypothetical research abstract relevant to the following search. Include related search terms. Use one sentence. Search: "
                    + q
                )
                start = perf_counter()
                r = client.post(
                    "/v1/chat/completions",
                    json=dict(
                        messages=[dict(role="user", content=prompt)],
                        max_tokens=42,
                        temperature=0,
                        seed=43,
                    ),
                )
                r.raise_for_status()
                text = r.json()["choices"][0]["message"]["content"]
                assert text.strip()
                save(
                    path,
                    dict(
                        text=text,
                        ms=(perf_counter() - start) * 1000,
                        cold=cold,
                        rss=process.memory_info().rss,
                    ),
                )
            print(d, flush=True)


def windows(t, kind):
    title, _, body = t.partition("\n")
    if not body:
        title, body = "", t
    words = body.split()
    if kind == "fixed":
        return [" ".join(words[i : i + 90]) for i in range(0, len(words), 70)] or [t]
    if kind == "heading":
        return [(title + " " + title + " " + body).strip()]
    if kind == "sentence":
        sentences = re.split(r"(?<=[.!?])\s+", body)
        chunks = []
        current = []
        for s in sentences:
            if current and len((" ".join(current) + " " + s).split()) > 100:
                chunks.append(" ".join(current))
                current = current[-1:] if len(current) > 1 else []
            current.append(s)
        return [(title + " " + c).strip() for c in chunks + [" ".join(current)]]
    raise ValueError(kind)


def run(domain, kind):
    full = kind.endswith("-full")
    kind = kind.removesuffix("-full")
    docs, rows = dataset(domain)
    keys = np.asarray(list(docs))
    # E5-small is the inexpensive representation control for extra document passes.
    chunk = kind in ("heading", "fixed", "sentence")
    name = "small" if chunk else "granite"
    model = Dense(name)
    x, ms = features(domain, name)
    baseline, _ = features(domain, "original")
    meta = {}
    if chunk:
        pairs = [(i, u) for i, t in enumerate(docs.values()) for u in windows(t, kind)]
        parents, texts = zip(*pairs)
        parents = np.asarray(parents)
    else:
        texts = list(docs.values())
    matrix, s = index(model, texts)
    meta.update(vectors=len(texts), bytes=matrix.nbytes, seconds=s)
    gen = kind in ("hyde", "query2doc", "combine")
    rows = rows[: 24 if gen and not full else 64]
    orders, times = [], []
    for i, r in enumerate(rows):
        q = r["question"]
        t = perf_counter()
        extra = 0
        if chunk:
            scores = np.full(len(keys), -np.inf)
            np.maximum.at(scores, parents, matrix @ model.query(q))
            merged = blend([x[i], scores], [1, 0.7])
        else:
            original = model.query(q)
            center = matrix[ranks(x[i], 3)].mean(0)
            feedback = matrix @ (0.8 * original + 0.2 * center)
            if gen:
                record = read(ROOT / "rewrites" / (digest(q) + ".json"))
                extra = record["ms"]
                meta["peak_decoder_rss"] = max(
                    record["rss"], meta.get("peak_decoder_rss", 0)
                )
                text = record["text"]
                vector = (
                    model.query(q + " " + text)
                    if kind == "query2doc"
                    else model.encode([text])[0]
                )
                scores = matrix @ vector
                merged = (
                    blend([x[i], scores, feedback], [1, 0.5, 0.5])
                    if kind == "combine"
                    else blend([x[i], scores], [1, 0.5])
                )
            elif kind == "feedback":
                merged = blend([x[i], feedback], [1, 1])
            elif kind == "multi":
                parts = re.split(r"[,;:]|\band\b|\bversus\b", q, flags=re.I)
                groups = (
                    [u for u in parts if len(u.split()) > 2][:2]
                    if len(parts) > 1
                    else []
                )
                merged = blend(
                    [x[i]] + [matrix @ model.query(u) for u in groups],
                    [1] + [0.3] * len(groups),
                )
            else:
                raise ValueError(kind)
        orders.append(keys[ranks(merged, 200)])
        times.append(ms[i] + extra + (perf_counter() - t) * 1000)

    def hits(i, o):
        return bool(set(o[:20]) & rows[i]["grades"].keys())

    hard = [
        i
        for i in range(len(rows))
        if not hits(
            i, keys[ranks(baseline[i], 20)[baseline[i][ranks(baseline[i], 20)] > 0]]
        )
    ]
    meta.update(
        hard=len(hard),
        hard_hits=sum(hits(i, orders[i]) for i in hard),
        control_hits=sum(hits(i, keys[ranks(x[i], 20)]) for i in hard),
    )
    report(
        OUT / f"F-{domain}-{kind}.json" if full else OUT / f"D-{domain}-{kind}.json",
        rows,
        orders,
        times,
        control=name,
        **resources(),
        **meta,
    )


if __name__ == "__main__":
    for kind in sys.argv[1:]:
        if kind == "generate":
            rewrites()
        else:
            for d in DEV:
                run(d, kind)
