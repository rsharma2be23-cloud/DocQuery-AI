"""Private ranking and decoding. Label fields never enter non-oracle prompts."""

import sys
from time import perf_counter
from uuid import uuid4
from backend.services import bm25, dense_build, evidence, retrieval
from backend.services.scope import generation
from evaluation.phase4x.generate import generate, server
from evaluation.phase4y.judge import parse, normalize
from evaluation.phase4y.qa import prompt
from evaluation.repro import digest, save
from . import ROOT, checksum, read

MODEL = ROOT.parent / "4y/large/qwen2.5-1.5b-instruct-q4_k_m.gguf"
MODEL_SHA = "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"


def file(family, row):
    return ROOT / family / (digest([row["domain"], row["id"]]) + ".json")


def extract(question, docs):
    claims = evidence.relevant_claims(question, docs, limit=1)
    return [claims[0].text, [claims[0].evidence_id]] if claims else ["", []]


def prepare():
    rows = read(ROOT / "qa-inputs.json")
    for i, row in enumerate(rows):
        path = file("qa-contexts", row)
        if path.exists():
            continue
        docs = row["docs"]
        meta = [
            dict(
                chunk_id=k, document_id=k, document_name=k, page_number=1, evidence_id=k
            )
            for k in docs
        ]
        index = ROOT / "qa-index" / uuid4().hex
        texts = list(docs.values())
        start = perf_counter()
        with generation(index):
            dense_build.build(texts, meta, texts)
            bm25.build_bm25_index(texts, meta)
            build = (perf_counter() - start) * 1000
            start = perf_counter()
            ranked, info = retrieval.hybrid_search_with_diagnostics(
                row["question"], k=5
            )
            if not info["reranker_used"] or retrieval.retrieval_warning(info):
                raise RuntimeError("QA retrieval degraded")
            ids = [doc.metadata["evidence_id"] for doc in ranked]
            retrieve = (perf_counter() - start) * 1000
            start = perf_counter()
            extraction = extract(row["question"], ranked)
            extract_ms = (perf_counter() - start) * 1000
        save(
            path,
            dict(
                ranked=ids,
                build_ms=build,
                retrieval_ms=retrieve,
                extract_ms=extract_ms,
                extraction=extraction,
            ),
        )
        if (i + 1) % 16 == 0:
            print("QA contexts", i + 1, flush=True)


def context(row, result, mode):
    ids = result["ranked"][:2]
    if mode == "oracle":
        support = [
            next((k for k in group if k in row["docs"]), None)
            for group in row["support"]
        ]
        ids = list(dict.fromkeys(k for k in support if k is not None))[:2] or ids
    labels = {f"E{i + 1}": k for i, k in enumerate(ids)}
    text = {label: row["docs"][k][:720] for label, k in labels.items()}
    return labels, text


def verified(answer, sources, text):
    if not answer or not sources or not set(sources) <= text.keys():
        return False
    answer = normalize(answer)
    joined = " ".join(text[k] for k in sources)
    return bool(answer and f" {answer} " in f" {normalize(joined)} ")


def decode():
    assert checksum(MODEL) == MODEL_SHA
    rows = read(ROOT / "qa-inputs.json")
    with server(MODEL, ROOT / "qa-llama.log") as (client, process, startup):
        if not (ROOT / "qa-decoder.json").exists():
            save(
                ROOT / "qa-decoder.json",
                dict(startup_ms=startup, model_sha256=MODEL_SHA),
            )
        for i, row in enumerate(rows):
            result = read(file("qa-contexts", row))
            for mode in ("retrieved", "oracle"):
                path = file(f"qa-{mode}", row)
                if path.exists():
                    continue
                labels, text = context(row, result, mode)
                output = generate(client, prompt(row["question"], text), True)
                answer, cites = parse(output["raw"])
                output.update(
                    answer=answer,
                    cites=[labels.get(k, "invalid:" + k) for k in cites],
                    verified=verified(answer, cites, text),
                    shown=list(labels.values()),
                    peak_bytes=getattr(
                        process.memory_info(), "peak_wset", process.memory_info().rss
                    ),
                )
                save(path, output)
            if (i + 1) % 8 == 0:
                print("QA decoded", i + 1, flush=True)


if __name__ == "__main__":
    {"prepare": prepare, "decode": decode}[sys.argv[1]]()
