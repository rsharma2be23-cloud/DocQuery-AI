"""Small local ONNX adapters. Token outputs need model-specific scoring heads."""

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from . import ROOT


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


class Tokens:
    def __init__(self, name, limit=256, threads=2):
        self.path = ROOT / name
        self.name = name
        self.tok = Tokenizer.from_file(str(self.path / "tokenizer.json"))
        self.tok.no_padding()
        self.tok.enable_truncation(max_length=limit)
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = threads
        opt.inter_op_num_threads = 1
        opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            str(next(self.path.rglob("*.onnx"))),
            opt,
            providers=["CPUExecutionProvider"],
        )
        if name.startswith("e"):
            from safetensors.numpy import load_file

            self.dense, self.norm, self.output = [
                load_file(str(self.path / f / "model.safetensors"))
                for f in ("2_Dense", "3_LayerNorm", "4_Dense")
            ]

    def head(self, x):
        from scipy.special import ndtr

        a = x[:, 0] @ self.dense["linear.weight"].T
        a = a * ndtr(a)
        a = (a - a.mean(1, keepdims=True)) / np.sqrt(a.var(1, keepdims=True) + 1e-5)
        a = a * self.norm["norm.weight"] + self.norm["norm.bias"]
        return (a @ self.output["linear.weight"].T + self.output["linear.bias"]).ravel()

    def encode(self, inputs, batch=4, marker=None):
        enc = self.tok.encode_batch(inputs)
        order = sorted(range(len(enc)), key=lambda i: len(enc[i].ids))
        out = [None] * len(enc)
        for start in range(0, len(order), batch):
            idx = order[start : start + batch]
            ids = [enc[i].ids for i in idx]
            types = [enc[i].type_ids for i in idx]
            if marker:
                for j, (a, b) in enumerate(zip(ids, types)):
                    # Reserve one slot for the ColBERT marker, preserving SEP.
                    if marker == 1 and len(a) > 31:
                        ids[j] = a = a[:30] + a[-1:]
                        types[j] = b = b[:31]
                    a.insert(1, marker)
                    b.insert(1, 0)
            size = max(map(len, ids))

            def pad(seq):
                return np.array(
                    [a + [0] * (size - len(a)) for a in seq], dtype=np.int64
                )

            values = dict(
                input_ids=pad(ids),
                token_type_ids=pad(types),
                attention_mask=pad([[1] * len(a) for a in ids]),
            )
            values["input_mask"] = values["attention_mask"]
            values["segment_ids"] = values["token_type_ids"]
            x = self.session.run(
                None, {i.name: values[i.name] for i in self.session.get_inputs()}
            )[0]
            if self.name.startswith("e"):
                x = self.head(x)
            for j, i in enumerate(idx):
                row = x[j]
                if self.name == "mx":
                    row = float(row.item())
                if self.name == "col":
                    keep = [t not in self.skip or marker == 1 for t in ids[j]]
                    row = unit(row[: len(ids[j])][keep])
                if self.name in ("gte", "splade", "sparsefp"):
                    row = row[: len(ids[j])].copy() if row.ndim == 2 else row.copy()
                out[i] = row
        return out

    def predict(self, pairs):
        if self.name == "col":
            import string

            self.skip = {self.tok.token_to_id(t) for t in string.punctuation}
            q = self.encode([pairs[0][0]], marker=1)[0]
            docs = self.encode([t for _, t in pairs], marker=2)
            self.vector_bytes = sum(d.nbytes for d in docs)
            return np.array([(q @ d.T).max(1).sum() for d in docs])
        return np.asarray(self.encode(pairs))


def ranker(name):
    from backend.services.inference import PairScorer

    if name == "torch":
        import torch
        from sentence_transformers import CrossEncoder

        torch.set_num_threads(2)
        return CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L2-v2", device="cpu", local_files_only=True
        )
    if name.startswith("L"):
        return PairScorer(name)
    if name == "dml":
        model = PairScorer("L2-fp32")
        opt = ort.SessionOptions()
        opt.enable_mem_pattern = False
        opt.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opt.intra_op_num_threads = 2
        devices = [
            x for x in ort.get_ep_devices() if x.ep_name == "DmlExecutionProvider"
        ]
        index = next(i for i, d in enumerate(devices) if d.device.vendor == "NVIDIA")
        model.session = ort.InferenceSession(
            ".phase1/phase2/L2/fp32.onnx",
            opt,
            providers=[
                ("DmlExecutionProvider", {"device_id": index}),
                "CPUExecutionProvider",
            ],
        )
        assert model.session.get_providers()[0] == "DmlExecutionProvider"
        return model
    return Tokens(name, 299 if name == "col" else 256)
