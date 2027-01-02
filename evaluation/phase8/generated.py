"""Diagnostic generation on raw questions. Keep generated text private."""

import json
from evaluation.phase4x.generate import server, generate
from evaluation.metrics import norm
from . import ROOT, read, report, compact, latency, key


def run(items, name):
    path = next((ROOT.parent / "4x/qwen").glob("*.gguf"))
    with server(path, ROOT / "llama.log") as (client, _, _):
        results = []
        for qa, ctx, _ in items:
            dest = ROOT / name / (key(qa["id"]) + ".json")
            if not dest.exists():
                prompt = (
                    "Answer the question with a single short verbatim span of E1. If E1 does not answer it, return an empty answer and no sources. Return JSON with answer and sources.\nE1: "
                    + ctx[:1600]
                    + "\nQuestion: "
                    + qa["question"]
                )
                raw = generate(client, prompt, True)
                compact(dest, raw)
            raw = read(dest)
            try:
                parsed = json.loads(raw["raw"])
                a = parsed["answer"].strip()
                citation = parsed["sources"] == ["E1"]
                failed = False
            except (ValueError, KeyError, TypeError, AttributeError):
                a, citation, failed = "", False, True
            refs = {norm(v["text"]) for v in qa["answers"]}
            results.append(
                dict(
                    id=qa["id"],
                    error=failed,
                    ms=raw["ms"],
                    negative=qa["is_impossible"],
                    answered=bool(a),
                    cited=bool(a and citation),
                    copied=bool(a and a in ctx[:1600]),
                    exact=bool(norm(a) and norm(a) in refs),
                )
            )
    report(
        name,
        dict(
            rows=results,
            ms=latency([r["ms"] for r in results]),
            counts={
                k: sum(r[k] for r in results)
                for k in ("error", "answered", "negative", "copied", "exact", "cited")
            },
            false_accept=sum(r["negative"] and r["answered"] for r in results),
        ),
    )


if __name__ == "__main__":
    from evaluation.phase5b.span import splits

    run(splits()["calibration"][:32], "H-generated")
