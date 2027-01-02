"""Full collection exact search and bounded decoder screening."""

import sys
from time import perf_counter
from unittest.mock import patch
import numpy as np
import torch
from evaluation.phase7 import dense
from evaluation.phase7.combine import project
from evaluation.phase4x.branches import lexical
from backend.services.quality_ranking import first_stage, order, scale
from . import ROOT, OUT, DEV, cache, summary, report, latency, read
from .assets import MODELS
from .protocol import dev


class Encoder(dense.Dense):
    def __init__(self, name):
        if name == "granite":
            super().__init__(name)
            return
        from transformers import AutoModel, AutoTokenizer

        self.name = name
        self.revision = MODELS[name][1]
        self.batch = 6 if name == "decoder" else 16
        self.prefix = ("", "")
        path = ROOT / name
        self.tok = AutoTokenizer.from_pretrained(
            path,
            local_files_only=True,
            padding_side="left" if name == "decoder" else "right",
        )
        self.model = (
            AutoModel.from_pretrained(
                path, local_files_only=True, use_safetensors=True, dtype=torch.float16
            )
            .eval()
            .cuda()
        )
        torch.cuda.reset_peak_memory_stats()

    def encode(self, texts, query=False):
        if self.name != "decoder":
            return super().encode(texts, query)
        if query:
            texts = [
                "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
                + t
                for t in texts
            ]
        inputs = self.tok(
            texts, padding=True, max_length=512, truncation=True, return_tensors="pt"
        ).to("cuda")
        with torch.inference_mode():
            h = self.model(**inputs, use_cache=False).last_hidden_state[:, -1].float()
            return torch.nn.functional.normalize(h, dim=-1).cpu().numpy()


def index(model, texts):
    if model.name == "granite":
        return dense.index(model, texts)
    with patch.object(dense, "ROOT", ROOT):
        return dense.index(model, texts)


def measure(d, name):
    path = ROOT / f"{d}-{name}.npz"
    if path.exists() and (OUT / f"A-{d}-{name}.json").exists():
        return
    docs, rows = dev(d)
    texts = list(docs.values())
    model = Encoder(name)
    model.query("warmup")
    qs = []
    times = []
    for r in rows:
        t = perf_counter()
        qs.append(model.query(r["question"]))
        times.append(1000 * (perf_counter() - t))
    q = np.stack(qs)
    arms = {}
    if name == "decoder":
        with np.load(ROOT / f"{d}-granite.npz") as z:
            base = z["hybrid"]
        pools = np.array([order(x, 24) for x in base])
        ids = np.unique(pools)
        x, s = index(model, [texts[i] for i in ids])
        for width in [1024, 256]:
            a = x[:, :width]
            scores = q[:, :width] @ (a / np.linalg.norm(a, axis=1, keepdims=True)).T
            rerank = np.full_like(base, -1e5)
            mix = rerank.copy()
            for i, p in enumerate(pools):
                v = scores[i, np.searchsorted(ids, p)]
                rerank[i, p] = v
                mix[i, p] = 0.65 * scale(base[i, p]) + 0.35 * scale(v)
            for k, v in [("replace", rerank), ("residual", mix)]:
                arms[k + str(width)] = summary(v, docs, rows, base)
        cache(path, q=q, ids=ids, pools=pools, x=x)
    else:
        x, s = index(model, texts)
        raw = q @ x.T
        arms["raw"] = summary(raw, docs, rows)
        payload = dict(q=q, raw=raw)
        if name == "granite":
            lex = lexical(texts, "tuned")
            l = np.stack([lex(r["question"]) for r in rows])
            hybrid = np.stack([first_stage(x, v, y, 0.35, True) for v, y in zip(q, l)])
            fb = np.stack([first_stage(x, v, None, 0, True) for v in q])
            proj = project("mixed")
            arms["feedback"] = summary(fb, docs, rows)
            arms["hybrid"] = summary(hybrid, docs, rows)
            arms["old_adapter"] = summary(proj(q) @ proj(x).T, docs, rows)
            payload.update(lex=l, hybrid=hybrid, fb=fb)
        elif d != "fiqa":
            titles = [t.partition("\n")[0] for t in texts]
            title, ts = index(model, titles)
            arms["title25"] = summary(0.75 * raw + 0.25 * (q @ title.T), docs, rows)
            payload.update(title=q @ title.T)
        cache(path, **payload)
    report(
        f"A-{d}-{name}",
        dict(
            arms=arms,
            queries=len(rows),
            documents=len(x),
            revision=model.revision,
            query_ms=latency(times),
            sequential_qps=1000 / np.mean(times),
            index_s=s,
            bytes=x.nbytes,
            peak_cuda=torch.cuda.max_memory_allocated(),
        ),
    )
    print(d, name, {k: round(v["ndcg@10"], 4) for k, v in arms.items()}, flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        for d in DEV if name != "compact" else DEV[:2]:
            measure(d, name)
