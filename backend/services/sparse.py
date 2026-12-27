"""BM25S CSC scorer populated with exact Okapi weights, including IDF floor."""

import hashlib
import json
import numpy as np


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def top(scores, k):
    if k <= 0:
        return []
    indices = np.flatnonzero(scores > 0)
    if indices.size > k:
        pos = scores[indices]
        cutoff = np.partition(pos, -k)[-k]
        above = indices[pos > cutoff]
        indices = np.concatenate((above, indices[pos == cutoff][: k - len(above)]))
    return indices[np.lexsort((indices, -scores[indices]))]


def files(folder):
    return [
        folder / name
        for name in ("data.npy", "indices.npy", "indptr.npy", "vocab.json")
    ]


def build(corpus, folder):
    from rank_bm25 import BM25Okapi
    from scipy.sparse import csr_matrix

    model = BM25Okapi(corpus)
    vocab = {w: i for i, w in enumerate(model.idf)}
    indices = []
    data = []
    ptr = [0]
    for words, n in zip(model.doc_freqs, model.doc_len):
        for w, f in words.items():
            indices.append(vocab[w])
            data.append(
                model.idf[w]
                * (
                    f
                    * (model.k1 + 1)
                    / (f + model.k1 * (1 - model.b + model.b * n / model.avgdl))
                )
            )
        ptr.append(len(data))
    matrix = csr_matrix((data, indices, ptr), shape=(len(corpus), len(vocab))).tocsc()
    paths = files(folder)
    for path, arr in zip(paths, [matrix.data, matrix.indices, matrix.indptr]):
        np.save(path, arr, allow_pickle=False)
    paths[-1].write_text(json.dumps(vocab), encoding="utf8")


class Sparse:
    def __init__(self, folder, count, jit):
        from bm25s import BM25

        paths = files(folder)
        data, idx, ptr = [
            np.load(p, mmap_mode="r" if count>=4096 else None, allow_pickle=False) for p in paths[:3]
        ]
        self.vocab = json.loads(paths[-1].read_text(encoding="utf8"))
        if not (
            data.dtype == np.float64
            and idx.dtype == ptr.dtype == np.int32
            and data.ndim == idx.ndim == ptr.ndim == 1
            and len(data) == len(idx) == ptr[-1]
            and len(ptr) == len(self.vocab) + 1
            and ptr[0] == 0
            and np.all(ptr[1:] >= ptr[:-1])
            and np.isfinite(data).all()
            and np.all((idx >= 0) & (idx < count))
            and sorted(self.vocab.values()) == list(range(len(self.vocab)))
        ):
            raise ValueError("Invalid CSC index")
        self.engine = BM25(dtype="float64", auto_compile=False)
        self.engine.nonoccurrence_array = None
        self.engine.scores = dict(data=data, indices=idx, indptr=ptr, num_docs=count)
        if jit:
            self.engine.activate_numba_scorer()

    def get_scores(self, tokens):
        return self.engine.get_scores_from_ids(
            [self.vocab[t] for t in tokens if t in self.vocab]
        )
