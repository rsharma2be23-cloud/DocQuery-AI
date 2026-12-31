"""Length-bucketed embedding generation with restartable blocks."""

import numpy as np
from pathlib import Path
from time import perf_counter
from evaluation.phase2 import peak
from . import ROOT, digest
from .assets import MODELS

E5 = {
    "small": "ffb93f3bd4047442299a41ebb6fa998a38507c52",
    "base": "f52bf8ec8c7124536f0efb74aca902b2995e5bcd",
}


class Dense:
    def __init__(self, name):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.name = name
        self.prefix = ("query: ", "passage: ") if name in E5 else ("", "")
        if name in E5:
            path = (
                Path(f".phase1/hf/hub/models--intfloat--e5-{name}-v2/snapshots")
                / E5[name]
            )
        elif name == "granite":
            path = ROOT / name
        else:
            raise ValueError(name)
        self.revision = path.name if name in E5 else MODELS[name][1]
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = (
            AutoModel.from_pretrained(path, local_files_only=True, use_safetensors=True)
            .eval()
            .half()
            .cuda()
        )
        self.batch = 12
        torch.cuda.reset_peak_memory_stats()

    def encode(self, texts, query=False):
        import torch

        inputs = self.tok(
            [self.prefix[0 if query else 1] + t for t in texts],
            max_length=512,
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to("cuda")
        with torch.inference_mode():
            x = self.model(**inputs).last_hidden_state.float()
            m = inputs.attention_mask.unsqueeze(-1)
            v = (x * m).sum(1) / m.sum(1) if self.name in E5 else x[:, 0]
            return torch.nn.functional.normalize(v, dim=1).cpu().numpy()

    def query(self, q):
        return self.encode([q], True)[0]


def index(model, texts):
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    blocks = []
    seconds = 0
    for start in range(0, len(texts), 192):
        batch = [texts[i] for i in order[start : start + 192]]
        path = (
            ROOT
            / model.name
            / (digest([model.revision, model.batch, 512, batch]) + ".npz")
        )
        path.parent.mkdir(exist_ok=True, parents=True)
        if not path.exists():
            t = perf_counter()
            x = np.vstack(
                [
                    model.encode(batch[i : i + model.batch])
                    for i in range(0, len(batch), model.batch)
                ]
            )
            assert np.isfinite(x).all() and np.allclose(
                np.linalg.norm(x, axis=1), 1, atol=1e-4
            )
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, x=x, s=perf_counter() - t)
            tmp.replace(path)
        with np.load(path) as z:
            blocks.append(z["x"])
            seconds += float(z["s"])
    return np.vstack(blocks)[np.argsort(order)], seconds


if __name__ == "__main__":
    import sys, torch
    from .data import DEV, dataset

    for name in sys.argv[1:]:
        model = Dense(name)
        for domain in DEV:
            docs, rows = dataset(domain)
            x, s = index(model, list(docs.values()))
            print(
                domain,
                name,
                x.shape,
                s,
                peak(),
                torch.cuda.max_memory_allocated(),
                flush=True,
            )
        del model
        torch.cuda.empty_cache()
