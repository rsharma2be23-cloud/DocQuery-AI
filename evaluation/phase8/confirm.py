"""No test qrels or QA outcomes until committed freeze. Checkpoint every query."""

import sys
from pathlib import Path
from time import perf_counter
import numpy as np
from evaluation.phase4c.data import load
from evaluation.phase7.data import archive
from evaluation.phase7.dense import Dense, index
from evaluation.phase7.rankers import ranker
from evaluation.phase7.candidates import resources
from evaluation.phase4x.branches import lexical
from . import (
    ROOT,
    OLD,
    OUT,
    TEST,
    DEV,
    read,
    report,
    checksum,
    key,
    compact,
    digest,
    rank_metrics,
    coverage,
    average,
    latency,
)
from .finalists import configs, build


def freeze():
    old = read(OLD / "freeze.json")
    paths = [Path(p) for p in old["code"]] + list(
        Path("evaluation/phase8").glob("*.py")
    )
    paths += [Path("backend/services") / p for p in ("evidence.py", "verification.py")]
    paths += [
        Path(p)
        for p in (
            "evaluation/phase4c/metrics.py",
            "evaluation/phase5b/answerability.py",
            "evaluation/phase4x/generate.py",
        )
    ]
    paths += [OUT / f"{s}.json" for s in ("lock", "selection", "H", "reader-assets")]
    assert all(
        key(Path(p).read_text(encoding="utf8")) == h for p, h in old["code"].items()
    )
    plan = dict(
        code={p.as_posix(): key(p.read_text(encoding="utf8")) for p in paths},
        profiles=configs(),
        granite=read(OLD / "granite-assets.json"),
        qa=read(OUT / "H.json")["cfg"],
        qwen=read(Path("evaluation/phase4x/artifacts.json"))["qwen"],
        tests=["challenger - maximum nDCG@10", "reader - guard false acceptance"],
        efficiency="replay - balanced nDCG@10 noninferiority and warm p95 ratio",
        diagnostic="raw generation on first 64 reserved QA IDs, no fallback",
    )
    if (OUT / "freeze.json").exists():
        assert read(OUT / "freeze.json") == plan
    else:
        report("freeze", plan)


def check():
    plan = read(OUT / "freeze.json")
    for p, h in plan["code"].items():
        if key(Path(p).read_text(encoding="utf8")) != h:
            raise ValueError(p)
    return plan


def evaluate(d, profiles):
    plan = check()
    for folder, receipt in [
        (ROOT.parent / "7/granite", plan["granite"]),
        (ROOT / "reader", read(OUT / "reader-assets.json")),
    ]:
        for f, h in receipt["files"].items():
            if len(h) == 64:
                assert checksum(folder / f) == h
    if d in TEST:
        docs, rows = archive(d, "test")
        byid = {r["id"]: r for r in rows}
        rows = [byid[i] for i in read(OUT / "lock.json")[d]["ids"]]
    else:
        assert d in DEV and profiles == ["challenger"]
        docs, rows, _ = load(d)
    keys = list(docs)
    texts = list(docs.values())
    model = Dense("granite")
    x, seconds = index(model, texts)
    lex = lexical(texts, "tuned")
    rank = ranker("L4-cuda")
    stamp = digest([plan, d, list(docs.items()), rows])
    for label in profiles:
        dest = OUT / f"I-{d}-{label}.json"
        if dest.exists():
            assert read(dest)["stamp"] == stamp
            continue
        import torch

        torch.cuda.reset_peak_memory_stats()
        t = perf_counter()
        cfg = plan["profiles"][label]
        engine = build(model, x, texts, label, cfg, lex, rank)
        setup = perf_counter() - t
        result = []
        for row in rows:
            qid = row["id"]
            path = ROOT / "runs" / stamp / label / (key(qid) + ".json")
            if not path.exists():
                t = perf_counter()
                error = None
                try:
                    c, o = engine.search(row["question"])
                except (RuntimeError, ValueError, TimeoutError) as exc:
                    c, o = [], []
                    error = type(exc).__name__
                ms = 1000 * (perf_counter() - t)

                def ids(values):
                    return [
                        keys[i] for i in values[:20] if d not in TEST or keys[i] != qid
                    ]

                compact(
                    path,
                    dict(id=qid, order=ids(o), candidates=ids(c), ms=ms, error=error),
                )
            r = read(path)
            assert qid == r["id"] and len(set(r["order"])) == len(r["order"])
            scores = rank_metrics(r["order"], row["grades"])
            scores["candidate_recall"] = coverage(r["candidates"], row["grades"])
            result.append(dict(**r, scores=scores))
        ms = [r["ms"] for r in result if not r["error"]]
        mean = average([r["scores"] for r in result])
        compact(
            dest,
            dict(
                stamp=stamp,
                docs=len(x),
                profile=label,
                rows=result,
                mean=mean,
                failures=len(rows) - len(ms),
                warm_ms=latency(ms),
                setup_after_load_s=setup,
                matrix_bytes=x.nbytes,
                build_s=seconds,
                resources=resources(),
                qps=1000 * len(ms) / sum(r["ms"] for r in result),
            ),
        )
        print(d, label, mean["ndcg@10"], latency(ms)["p95"], flush=True)
        del engine


def qa(generate=False):
    plan = check()
    from evaluation.phase4c.qa_data import squad, HASHES

    assert checksum(ROOT.parent / "4c/squad-dev.json") == HASHES["squad-dev.json"]
    lookup = {qa["id"]: (qa, ctx, title) for title, ctx, qa in squad("squad-dev.json")}
    items = [lookup[i] for i in read(OUT / "lock.json")["qa"]["ids"]]
    if generate:
        from .generated import run

        for f, h in plan["qwen"]["files"].items():
            assert checksum(ROOT.parent / "4x/qwen" / f) == h
        run(items[:64], "I-generated")
        return
    from .verify import rows, score

    data = rows(items, "confirm-qa")
    result, y, g, ok, p = score(data, plan["qa"])
    result["rows"] = [
        dict(
            id=r["id"],
            article=r["article"],
            negative=r["null"],
            guard=bool(a),
            reader=bool(b),
            p_null=float(prob),
            reader_correct=bool(b and r["reader_hit"]),
            guard_correct=bool(a and r["guard_hit"]),
        )
        for r, a, b, prob in zip(data, g, ok, p)
    ]
    report("I-qa", result)
    print(result["guard"]["far"], result["reader"]["far"], result["reader"]["coverage"])


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        if arg == "freeze":
            freeze()
        elif arg in ("qa", "generate"):
            qa(arg == "generate")
        elif arg == "history":
            for d in DEV:
                evaluate(d, ["challenger"])
        elif arg in TEST:
            evaluate(
                arg,
                ["balanced", "replay", "maximum", "challenger", "hybrid"]
                if arg == TEST[0]
                else ["hybrid", "challenger", "maximum", "replay", "balanced"],
            )
        else:
            raise ValueError(arg)
