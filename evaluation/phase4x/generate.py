"""Local synthetic generation only. No user PDFs or remote inference."""

from contextlib import contextmanager
import hashlib
import json
import os
import secrets
import socket
import subprocess
from time import perf_counter, sleep
import re

import httpx
import psutil
from evaluation.phase2 import timed
from evaluation.phase3 import read, save, digest
from evaluation.phase3.workloads import CASES
from evaluation.phase3.grounded_bench import score, FILLER, format_prompt
from evaluation.phase3.reliability import fixture
from . import ROOT, stats, publish


@contextmanager
def server(model, log_path=None):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = str(s.getsockname()[1])
    secret = secrets.token_hex(32)
    args = [
        str(ROOT / "llama" / "llama-server.exe"),
        "-m",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        port,
        "-ngl",
        "0",
        "-np",
        "1",
        "-c",
        "1024",
        "-t",
        "4",
        "--offline",
        "--no-webui",
    ]
    start = perf_counter()
    with (
        (log_path or ROOT / "llama.log").open("w") as log,
        httpx.Client(
            base_url="http://127.0.0.1:" + port,
            headers={"Authorization": "Bearer " + secret},
            trust_env=False,
            timeout=60,
        ) as client,
    ):
        proc = subprocess.Popen(
            args,
            stdout=log,
            stderr=log,
            env={**os.environ, "LLAMA_ARG_API_KEY": secret},
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            while proc.poll() is None and perf_counter() - start < 60:
                try:
                    if client.get("/health").is_success:
                        yield (
                            client,
                            psutil.Process(proc.pid),
                            1000 * (perf_counter() - start),
                        )
                        return
                except httpx.ConnectError:
                    pass
                sleep(0.1)
            raise RuntimeError("Local model startup failed")
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=10)


def generate(c, prompt, constrained):
    payload = dict(
        messages=[dict(role="user", content=prompt)],
        temperature=0,
        max_tokens=64,
        stream=True,
        stream_options=dict(include_usage=True),
        cache_prompt=False,
        seed=43,
    )
    if constrained:
        payload["response_format"] = dict(
            type="json_object",
            schema={
                "type": "object",
                "properties": {
                    "answer": {"type": "string"},
                    "sources": {
                        "type": "array",
                        "items": {"type": "string", "enum": ["E1", "E2"]},
                        "maxItems": 2,
                    },
                },
                "required": ["answer", "sources"],
                "additionalProperties": False,
            },
        )
    start = perf_counter()
    first = None
    text = ""
    usage = {}
    timings = {}
    with c.stream("POST", "/v1/chat/completions", json=payload) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith("data: ") or line.endswith("[DONE]"):
                continue
            part = json.loads(line[6:])
            timings = part.get("timings") or timings
            usage = part.get("usage") or usage
            for x in part["choices"]:
                word = x["delta"].get("content") or ""
                if word and first is None:
                    first = perf_counter()
                text += word
    end = perf_counter()
    return dict(
        raw=text,
        ms=(end - start) * 1000,
        ttft_ms=(first - start) * 1000 if first else None,
        input_tokens=usage["prompt_tokens"],
        output_tokens=usage["completion_tokens"],
        tps=timings.get("predicted_per_second"),
    )


def compress(lines):
    # Deduplicate a repeated background sentence. Retain one copy and source labels.
    seen = set()
    result = {}
    for key, line in lines.items():
        kept = []
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            if sentence not in seen or re.search(
                r"\d|\b(no|not|never)\b", sentence, re.I
            ):
                kept.append(sentence)
            seen.add(sentence)
        result[key] = " ".join(kept)
    return result


def summary(rows):
    total = lambda field: sum(x[field] for x in rows)
    tp = sum(not r["gold"] and not r["answered"] for r in rows)
    return dict(
        n=len(rows),
        correct=total("correct"),
        answered=total("answered"),
        unsupported=total("unsupported"),
        valid=total("valid_citations"),
        emitted=total("cited"),
        complete=total("complete_citations"),
        abstention_f1=2
        * tp
        / (len(rows) - total("answered") + sum(not r["gold"] for r in rows)),
        input_tokens=total("input_tokens"),
        output_tokens=total("output_tokens"),
        **{
            k: stats([r[k] for r in rows if r[k] != None])
            for k in ("ms", "ttft_ms", "tps", "compress_ms")
            if any(r[k] != None for r in rows)
        },
    )


def main():
    model = next((ROOT / "qwen").glob("*.gguf"))
    with model.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    records = []
    with server(model) as (client, proc, init):
        for i, (_, q, lines, gold) in enumerate(CASES, 1):
            _, refs, _ = fixture(i, lines)
            full = {f"E{j}": line + " " + FILLER for j, line in enumerate(lines, 1)}
            compact, ms = timed(lambda: compress(full))
            assert all(line in compact[f"E{j}"] for j, line in enumerate(lines, 1))
            for mode, context in [
                ("full", full),
                ("dedup", compact),
                ("json", compact),
            ]:
                prompt = format_prompt(q, context)
                if mode == "json":
                    prompt += "\nReturn JSON with answer (exact text or UNKNOWN) and sources (array of E numbers, empty for UNKNOWN)."
                path = (
                    ROOT
                    / "generations"
                    / (digest([sha, prompt, mode, "b13805", 43]) + ".json")
                )
                if not path.exists():
                    save(path, generate(client, prompt, mode == "json"))
                r = read(path)
                output = r["raw"]
                malformed = False
                if mode == "json":
                    try:
                        obj = json.loads(output)
                        output = obj["answer"] + "".join(
                            " [" + k + "]" for k in obj["sources"]
                        )
                    except (ValueError, TypeError, KeyError):
                        malformed = True
                result = score(output, refs, gold, i)
                if malformed:
                    result["correct"] = False
                records.append(
                    dict(
                        id=i,
                        mode=mode,
                        gold=gold,
                        malformed=malformed,
                        compress_ms=0 if mode == "full" else ms,
                        **r,
                        **result,
                    )
                )
            print(i, flush=True)
        peak = getattr(proc.memory_info(), "peak_wset", proc.memory_info().rss)
    overall = {
        mode: summary([r for r in records if r["mode"] == mode])
        for mode in ("full", "dedup", "json")
    }
    publish(
        "qwen",
        dict(
            sha256=sha,
            init_ms=init,
            server_peak_bytes=peak,
            overall=overall,
            records=records,
        ),
    )
    print(overall)


if __name__ == "__main__":
    main()
