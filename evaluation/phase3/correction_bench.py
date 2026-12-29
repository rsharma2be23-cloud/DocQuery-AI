"""HotpotQA validation and a controlled recovery fixture."""

from time import perf_counter
from uuid import uuid4
import numpy as np
from langchain_core.documents import Document
from backend.services import bm25, corrective, dense_build, evidence, retrieval
from backend.services.search_options import SearchOptions
from backend.services.windows import count
from evaluation.metrics import retrieval as ranking
from evaluation.phase2 import peak, timed
from . import ROOT, REPORT, digest, generation, read, save


def doc(key, title, text):
    return Document(
        page_content=text,
        metadata=dict(
            chunk_id=key,
            evidence_id=key,
            document_id=key,
            document_name=title,
            page_number=1,
        ),
    )


def evaluate(corpus, queries, tag):
    texts = [d.page_content for d in corpus]
    metas = [d.metadata for d in corpus]
    allowed = {m["document_id"]: m["document_name"] for m in metas}
    results = []
    with generation(ROOT / ("corrective-" + tag + "-" + uuid4().hex)):
        dense_build.build(texts, metas, texts)
        bm25.build_bm25_index(texts, metas)

        def baseline(q):
            return retrieval.hybrid_search_with_diagnostics(
                q, k=5, options=SearchOptions.from_env()
            )[0]

        baseline(queries[0][0])
        for q, gold, answer in queries:
            start = perf_counter()
            base = baseline(q)
            base_ms = (perf_counter() - start) * 1000
            original = evidence.relevant_claims(q, base, limit=3)
            start = perf_counter()
            fixed, trace = corrective.correct(q, base, allowed)
            correction_ms = (perf_counter() - start) * 1000
            if tag == "fixture":
                generation_result = generation_probe(base, fixed)
            for mode, claims, ms in [
                ("baseline", original, base_ms),
                ("corrective", fixed, base_ms + correction_ms),
            ]:
                ids = list(dict.fromkeys(c.evidence_id for c in claims))
                body = " ".join(c.text for c in claims).casefold()
                metrics = ranking(ids, gold)
                results.append(
                    dict(
                        mode=mode,
                        query=q,
                        coverage=len(set(ids) & set(gold)) / len(gold),
                        complete=set(gold) <= set(ids),
                        correct=bool(
                            answer
                            and answer.casefold() in body
                            and set(gold) <= set(ids)
                        ),
                        abstained=not ids,
                        tokens=count(evidence.render(claims)) if claims else 0,
                        raw_tokens=sum(count(d.page_content) for d in base),
                        ms=ms,
                        searches=len(trace["searches"]) if mode == "corrective" else 0,
                        ranking={
                            k: metrics[k]
                            for k in ("recall@5", "recall@10", "mrr@10", "ndcg@10")
                        },
                    )
                )
    summary = {}
    for mode in ("baseline", "corrective"):
        group = [row for row in results if row["mode"] == mode]
        summary[mode] = {
            k: float(np.mean([r[k] for r in group]))
            for k in (
                "coverage",
                "complete",
                "correct",
                "abstained",
                "tokens",
                "raw_tokens",
                "searches",
            )
        }
        summary[mode].update(
            n=len(group),
            p95_ms=float(np.percentile([r["ms"] for r in group], 95)),
            ranking={
                k: float(np.mean([r["ranking"][k] for r in group]))
                for k in group[0]["ranking"]
            },
        )
    report = dict(summary=summary, rows=results, peak_bytes=peak())
    if tag == "fixture":
        report["generation"] = generation_result
    return report


def generation_probe(base, fixed):
    """Real decoding on single-query versus corrected contexts for the bridge fixture."""
    from .local_models import Generator, REVISIONS, assets
    from .grounded_bench import format_prompt
    from .reliability import fixture
    from backend.services.verification import check, parse

    assets()
    model = Generator()
    query = "What is the Atlas satellite named, and where was it launched from?"
    result = {}
    for mode, texts in (
        ("single_query", [d.page_content for d in base]),
        ("corrected", [c.text for c in fixed]),
    ):
        _, refs, allowed = fixture(0, texts)
        prompt = format_prompt(query, {k: c.text for k, c in refs.items()})
        path = ROOT / "grounded" / (digest([prompt, REVISIONS, 64]) + ".json")
        if not path.exists():
            raw, ms = timed(lambda: model(prompt))
            save(path, dict(output=raw, ms=ms))
        run = read(path)
        statuses = [check(c, allowed) for c in parse(run["output"], refs)]
        result[mode] = dict(
            raw=run["output"],
            ms=run["ms"],
            checks=statuses,
            accepted=bool(statuses) and all(v == "verbatim" for v in statuses),
            tokens=len(model.tokenizer.encode(prompt).ids),
        )
    return result


def main():
    raw = read(ROOT / "hotpot-dev24.json")
    articles = {}
    queries = []
    for item in raw["rows"]:
        row = item["row"]
        for title, sentences in zip(
            row["context"]["title"], row["context"]["sentences"]
        ):
            articles.setdefault(title, " ".join(s.strip() for s in sentences))
        queries.append(
            (
                row["question"],
                list({digest(t)[:20] for t in row["supporting_facts"]["title"]}),
                row["answer"],
            )
        )
    corpus = [
        doc(digest(title)[:20], title, title + ". " + text)
        for title, text in articles.items()
    ]
    result = evaluate(corpus, queries, "hotpot-dev24")
    result["source"] = {
        "dataset": "hotpotqa/hotpot_qa",
        "config": "distractor",
        "split": "validation",
        "offset": 0,
        "length": 24,
        "fingerprint": digest(raw["rows"]),
        "articles": len(corpus),
    }
    # Duplicate distractors intentionally outrank the second fact on the broad query.
    corpus = [
        doc(
            "first",
            "First",
            "Atlas satellite is named Vega. "
            + ("Related telescope maintenance details. " * 18),
        ),
        doc(
            "second",
            "Second",
            "Vega was launched from Chile. "
            + ("Related telescope maintenance details. " * 18),
        ),
    ]
    corpus.extend(
        doc(
            f"noise{i}",
            f"Noise {i}",
            f"Atlas satellite program report number {i}. The launch team studied hardware.",
        )
        for i in range(12)
    )
    fixture = evaluate(
        corpus,
        [
            (
                "What is the Atlas satellite named?; Where was {previous} launched from?",
                ["first", "second"],
                "Chile",
            )
        ],
        "fixture",
    )
    save(REPORT / "corrective.json", dict(hotpot=result, fixture=fixture))
    print(result["summary"], fixture["summary"], flush=True)


if __name__ == "__main__":
    main()
