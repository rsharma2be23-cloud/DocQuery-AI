"""Create a private vector collection with optional reuse from its predecessor."""

from contextlib import ExitStack
from hashlib import sha256

import chromadb
import numpy as np

from . import vector_store
from .config import CHROMA_COLLECTION_NAME
from .hnsw import configuration
from .scope import scoped
from .telemetry import stage


def build(
    evidence,
    metadata,
    index_texts,
    previous_path=None,
    *,
    precomputed=None,
    batch_size=256,
):
    if not 1 <= batch_size <= 1024:
        raise ValueError("Invalid write batch")
    if not (len(evidence) == len(metadata) == len(index_texts)):
        raise ValueError("Misaligned vector inputs")
    if precomputed is not None and len(precomputed) != len(evidence):
        raise ValueError("Misaligned precomputed vectors")
    model = vector_store.get_embedding_model()
    name = vector_store.version(CHROMA_COLLECTION_NAME, model)
    path = scoped(vector_store.DB_DIR)
    identity_prefix = f"cpu-encoder-v1:{model.name}:{model.revision}:".encode("utf8")
    hits = 0
    embedded = 0
    with ExitStack() as stack:
        client = stack.enter_context(chromadb.PersistentClient(path=str(path)))
        collection = client.create_collection(
            name, embedding_function=None, configuration=configuration()
        )
        previous = None
        if previous_path and (previous_path / "chroma.sqlite3").is_file():
            source = stack.enter_context(
                chromadb.PersistentClient(path=str(previous_path))
            )
            try:
                previous = source.get_collection(name, embedding_function=None)
            except chromadb.errors.NotFoundError:
                pass

        size = min(batch_size, client.get_max_batch_size())
        for start in range(0, len(evidence), size):
            stop = start + size
            keys = [m["chunk_id"] for m in metadata[start:stop]]
            texts = index_texts[start:stop]
            digests = [
                sha256(identity_prefix + text.encode("utf8")).hexdigest()
                for text in texts
            ]
            reused = {}
            if previous is not None:
                old = previous.get(ids=keys, include=["embeddings", "metadatas"])
                reused = {
                    (key, (m or {}).get("_embedding_input")): vector
                    for key, m, vector in zip(
                        old["ids"], old["metadatas"], old["embeddings"]
                    )
                }
            keys_and_digests = list(zip(keys, digests))
            missing = {
                identity[1]: text
                for identity, text in zip(keys_and_digests, texts)
                if identity not in reused
            }
            if precomputed is None:
                with stage("document_embedding"):
                    new = dict(
                        zip(
                            missing,
                            model.embed_documents(list(missing.values())),
                            strict=True,
                        )
                    )
                vectors = [
                    reused[identity] if identity in reused else new[identity[1]]
                    for identity in keys_and_digests
                ]
                embedded += len(new)
            else:
                vectors = precomputed[start:stop]
            hits += sum(identity in reused for identity in keys_and_digests)
            collection.add(
                ids=keys,
                documents=evidence[start:stop],
                embeddings=np.asarray(vectors, dtype="float32"),
                metadatas=[
                    m | {"_embedding_input": digest}
                    for m, digest in zip(metadata[start:stop], digests)
                ],
            )
    vector_store.invalidate_handles()
    return {"reused_vectors": hits, "embedded_texts": embedded, "chunks": len(evidence)}
