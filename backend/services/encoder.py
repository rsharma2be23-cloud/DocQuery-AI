"""CPU embedding providers with model-specific instructions and normalized vectors."""

import os
from pathlib import Path
from threading import Lock
import numpy as np
from langchain_core.embeddings import Embeddings
from .resources import bounded
from .config import EMBEDDING_BATCH_SIZE, EMBEDDING_MODEL_NAME, EMBEDDING_THREADS

NAMES = {
    "mini": EMBEDDING_MODEL_NAME,
    "bge-small": "BAAI/bge-small-en-v1.5",
    "bge-base": "BAAI/bge-base-en-v1.5",
    "e5-small": "intfloat/e5-small-v2",
    "e5-base": "intfloat/e5-base-v2",
}


class Encoder(Embeddings):
    def __init__(self):
        self.key = os.getenv("RAG_ENCODER", "mini")
        if self.key not in NAMES:
            raise ValueError(
                f"Unknown RAG_ENCODER {self.key!r}. Choose from {', '.join(NAMES)}"
            )
        self.name = NAMES[self.key]
        self.batch = bounded(
            "RAG_EMBED_BATCH", EMBEDDING_BATCH_SIZE if self.key == "mini" else 8, 32
        )
        self.threads = bounded(
            "RAG_EMBED_THREADS", EMBEDDING_THREADS if self.key == "mini" else 1
        )
        self.e5 = self.key.startswith("e5")
        self.passage_prefix = "passage: " if self.e5 else ""
        self.query_prefix = (
            "query: "
            if self.e5
            else "Represent this sentence for searching relevant passages: "
            if self.key.startswith("bge")
            else ""
        )
        if self.e5:
            import torch
            from transformers import AutoModel, AutoTokenizer

            self.model = (
                AutoModel.from_pretrained(self.name, use_safetensors=True)
                .to("cpu")
                .eval()
            )
            self.tok = AutoTokenizer.from_pretrained(self.name)
            self.tokenizer = self.tok.backend_tokenizer
            self._tokenize_lock = Lock()
            self.revision = self.model.config._commit_hash or "unresolved"
            self.max_input_tokens = min(
                self.tok.model_max_length, self.model.config.max_position_embeddings
            )
            # PyTorch exposes a process-wide intra-op setting. Set it once at
            # initialization. The reranker may share this pool.
            torch.set_num_threads(self.threads)
        else:
            from fastembed import TextEmbedding

            self.model = TextEmbedding(
                model_name=self.name,
                threads=self.threads,
                local_files_only=os.getenv("HF_HUB_OFFLINE") == "1",
            )
            self.tokenizer = self.model.model.tokenizer
            self.max_input_tokens = self.tokenizer.truncation["max_length"]
            self.revision = Path(self.model.model._model_dir).name

    def _batch(self, texts):
        if not self.e5:
            vectors = np.array(list(self.model.embed(texts, batch_size=self.batch)))
        else:
            import torch

            with self._tokenize_lock:
                inputs = self.tok(
                    texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=self.max_input_tokens,
                )
            with torch.inference_mode():
                values = self.model(**inputs).last_hidden_state
                mask = inputs["attention_mask"].unsqueeze(-1)
                vectors = ((values * mask).sum(1) / mask.sum(1)).numpy()
        return (
            vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
        ).tolist()

    def embed_documents(self, texts):
        return [
            v
            for i in range(0, len(texts), self.batch)
            for v in self._batch(
                [self.passage_prefix + t for t in texts[i : i + self.batch]]
            )
        ]

    def embed_query(self, text):
        return self._batch([self.query_prefix + text])[0]
