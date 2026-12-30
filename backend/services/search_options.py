"""Application retrieval settings shared by offline experiments."""

import os
from dataclasses import dataclass

from .config import BM25_TOP_K, DENSE_TOP_K, RERANKER_CANDIDATE_COUNT, RRF_K
from .rrf import settings


@dataclass(frozen=True)
class SearchOptions:
    dense_k: int = DENSE_TOP_K
    sparse_k: int = BM25_TOP_K
    candidates: int = RERANKER_CANDIDATE_COUNT
    fusion: str = "rrf"
    damping: int = RRF_K
    weight: float = 0.5
    diversity: float = 1
    policy: str = ""

    def __post_init__(self):
        if self.policy not in ("", "rule", "learned"):
            raise ValueError("Unknown routing policy")
        if min(self.dense_k, self.sparse_k, self.candidates, self.damping) < 0:
            raise ValueError("Search depths and damping must be nonnegative")
        if not (self.dense_k or self.sparse_k):
            raise ValueError("Enable at least one retrieval branch")
        if self.fusion not in {"rrf", "weighted", "score", "adaptive", "agreement"}:
            raise ValueError("Unknown fusion mode")
        if not (0 <= self.weight <= 1 and 0 <= self.diversity <= 1):
            raise ValueError("Invalid weight")

    @classmethod
    def from_env(cls):
        agreement = os.getenv("RAG_FUSION") == "agreement"
        mode, damping, weight, diversity = settings(10 if agreement else RRF_K)
        return cls(
            int(os.getenv("RAG_DENSE_K", "100" if agreement else str(DENSE_TOP_K))),
            int(os.getenv("RAG_SPARSE_K", "100" if agreement else str(BM25_TOP_K))),
            int(os.getenv("RAG_RERANK_CANDIDATES", str(RERANKER_CANDIDATE_COUNT))),
            mode,
            damping,
            weight,
            diversity,
        )
