"""Offline local pointwise rankers with bounded pair tokens."""

import numpy as np
from . import ROOT


class Cross:
    def __init__(self, name, limit=512):
        from transformers import (
            AutoModel,
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )
        from safetensors.torch import load_file

        self.ettin = name == "ettin"
        self.limit = limit
        path = ROOT / name
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        cls = AutoModel if self.ettin else AutoModelForSequenceClassification
        self.model = (
            cls.from_pretrained(path, local_files_only=True, use_safetensors=True)
            .eval()
            .half()
            .cuda()
        )
        if self.ettin:
            self.hidden, self.norm, self.out = [
                load_file(path / k / "model.safetensors", device="cuda:0")
                for k in ("2_Dense", "3_LayerNorm", "4_Dense")
            ]

    def predict(self, pairs):
        import torch
        import torch.nn.functional as F

        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][1]))
        values = np.empty(len(order))
        with torch.inference_mode():
            for start in range(0, len(order), 10):
                idx = order[start : start + 10]
                q, d = zip(*(pairs[i] for i in idx))
                inputs = self.tok(
                    list(q),
                    list(d),
                    padding=True,
                    truncation=True,
                    max_length=self.limit,
                    return_tensors="pt",
                ).to("cuda")
                x = self.model(**inputs)
                if self.ettin:
                    h = F.gelu(
                        F.linear(
                            x.last_hidden_state[:, 0].float(),
                            self.hidden["linear.weight"],
                        )
                    )
                    z = F.layer_norm(
                        h,
                        (h.size(1),),
                        self.norm["norm.weight"],
                        self.norm["norm.bias"],
                    )
                    y = F.linear(z, self.out["linear.weight"], self.out["linear.bias"])
                else:
                    y = x.logits
                values[idx] = y.flatten().float().cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite logits")
        return values


def ranker(name):
    if name in ("teacher", "ettin"):
        return Cross(name)
    from evaluation.phase4x.models import ranker as old

    return old(name)


def late(docs, pools, rows):
    import string
    from evaluation.phase4x.models import Tokens
    from evaluation.phase4y.late import pack, maxsim
    from evaluation.phase2 import timed
    from . import digest

    model = Tokens("col", 127, 4)
    model.skip = {model.tok.token_to_id(t) for t in string.punctuation}
    keys = sorted(set(k for pool in pools for k in pool))
    index = {}
    ms = 0
    for i in range(0, len(keys), 32):
        ids = keys[i : i + 32]
        texts = [docs[k] for k in ids]
        path = ROOT / ("maxsim-" + digest(texts) + ".npz")
        if not path.exists():
            block, t = timed(lambda: [pack(x) for x in model.encode(texts, marker=2)])
            tmp = path.with_suffix(".tmp.npz")
            np.savez(
                tmp, x=np.vstack(block), ptr=np.cumsum([len(a) for a in block]), ms=t
            )
            tmp.replace(path)
        with np.load(path) as z:
            index.update(zip(ids, np.split(z["x"], z["ptr"][:-1]), strict=True))
            ms += float(z["ms"])

    def score(q, pool):
        query = model.encode([q], marker=1)[0]
        return maxsim(query, [index[k] for k in pool]) / len(query)

    return score, dict(
        documents=len(keys),
        bytes=sum(a.nbytes for a in index.values()),
        build_s=ms / 1000,
        docs_s=len(keys) * 1000 / ms,
    )
