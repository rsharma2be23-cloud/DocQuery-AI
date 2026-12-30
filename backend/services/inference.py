"""Local CPU and optional DirectML and CUDA pair scorers."""

import os
import json
from pathlib import Path
from threading import Lock
import numpy as np
from .resources import THREADS, bounded
from .config import PROJECT_ROOT
from .sparse import checksum
from .telemetry import stage

ROOT = Path(os.getenv("RAG_ARTIFACTS", Path(PROJECT_ROOT) / ".phase1" / "phase2"))


class PairScorer:
    def __init__(self, backend):
        from tokenizers import Tokenizer

        depth, engine = backend.split("-")
        if backend != "L4-cuda" and (
            depth not in {"L6", "L4", "L2"}
            or engine
            not in {
                "fp32",
                "int8",
                "openvino",
                "dml",
            }
        ):
            raise ValueError(backend)
        folder = ROOT / depth
        config = json.loads((folder / "export.json").read_text())
        path = folder / ("int8.onnx" if engine == "int8" else "fp32.onnx")
        for p in (path, folder / "tokenizer.json"):
            if checksum(p) != config["files"][p.name]:
                raise ValueError("Model checksum mismatch")
        self.size = path.stat().st_size
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.limit = min(config["max_length"], bounded("RAG_PAIR_LIMIT", 512, 512))
        if self.limit < 4:
            raise ValueError("Pair limit must cover special tokens")
        self.tokenizer.enable_truncation(max_length=self.limit)
        self.batch = bounded("RAG_PAIR_BATCH", 20 if engine == "cuda" else 4, 32)
        self.lock = Lock()
        self.backend = backend
        if engine == "cuda":
            import torch
            from transformers import BertForSequenceClassification

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable")
            model = (
                BertForSequenceClassification.from_pretrained(
                    "cross-encoder/ms-marco-MiniLM-L4-v2",
                    revision="777b2f369bc1c2f850df8bd367ed1654bda4497b",
                    local_files_only=True,
                    use_safetensors=True,
                )
                .eval()
                .half()
                .to("cuda")
            )
            self.size = sum(p.numel() * p.element_size() for p in model.parameters())

            @torch.inference_mode()
            def cuda_run(inputs):
                batch = {k: torch.from_numpy(v).to("cuda") for k, v in inputs.items()}
                return model(**batch).logits.float().cpu().numpy()

            self.run = cuda_run
        elif engine == "openvino":
            import openvino as ov

            core = ov.Core()
            self.session = core.compile_model(
                str(path),
                "CPU",
                {
                    "INFERENCE_NUM_THREADS": THREADS,
                    "NUM_STREAMS": 1,
                    "INFERENCE_PRECISION_HINT": "f32",
                },
            )
            self.run = lambda inputs: self.session(inputs)[0]
        else:
            import onnxruntime as ort

            so = ort.SessionOptions()
            so.intra_op_num_threads = THREADS
            if backend == "L2-int8" and "RAG_THREADS" not in os.environ:
                # Measured desktop profile. Keep the two-thread container budget.
                if os.name == "nt" and (os.cpu_count() or 0) >= 16:
                    so.intra_op_num_threads = 4
            so.inter_op_num_threads = 1
            so.add_session_config_entry("session.intra_op.allow_spinning", "0")
            providers = ["CPUExecutionProvider"]
            if engine == "dml":
                # DirectML requires sequential execution and one Run at a time.
                so.enable_mem_pattern = False
                so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                devices = [
                    d
                    for d in ort.get_ep_devices()
                    if d.ep_name == "DmlExecutionProvider"
                ]
                index = int(os.getenv("RAG_DML_DEVICE", "0"))
                if not 0 <= index < len(devices):
                    raise ValueError("DirectML adapter unavailable")
                providers.insert(0, ("DmlExecutionProvider", {"device_id": index}))
            self.session = ort.InferenceSession(str(path), so, providers=providers)
            if (
                engine == "dml"
                and self.session.get_providers()[0] != "DmlExecutionProvider"
            ):
                raise RuntimeError("DirectML initialization failed")
            self.run = lambda inputs: self.session.run(None, inputs)[0]

    def predict(self, pairs):
        with stage("pair_tokenize"):
            encoded = self.tokenizer.encode_batch(pairs)
        order = sorted(range(len(pairs)), key=lambda i: len(encoded[i].ids))
        scores = np.empty(len(pairs))
        for pos in range(0, len(order), self.batch):
            indices = order[pos : pos + self.batch]
            width = max(len(encoded[i].ids) for i in indices)
            if width > self.limit:
                raise ValueError("Pair too long")
            inputs = {
                k: np.zeros((len(indices), width), dtype=np.int64)
                for k in ("input_ids", "attention_mask", "token_type_ids")
            }
            for j, i in enumerate(indices):
                e = encoded[i]
                n = len(e.ids)
                inputs["input_ids"][j, :n] = e.ids
                inputs["token_type_ids"][j, :n] = e.type_ids
                inputs["attention_mask"][j, :n] = 1
            with stage("pair_batch"), self.lock, stage("pair_compute"):
                scores[indices] = self.run(inputs).reshape(-1)
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite score")
        return scores
