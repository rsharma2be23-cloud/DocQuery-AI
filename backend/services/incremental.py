"""Reuse aligned records from the previous successful snapshot in the same UI session."""

from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import copyfile

from . import config, vision


def profile(context_mode):
    names = (
        "RAG_ENCODER",
        "RAG_CHUNKER",
        "RAG_CHUNK_SIZE",
        "RAG_OVERLAP",
        "RAG_PDF",
        "RAG_OCR",
        "RAG_TABLES",
        "RAG_OCR_LANGUAGE",
        "TESSDATA_PREFIX",
        "RAG_DOCLING_ARTIFACTS",
    )
    return (
        1,
        context_mode,
        vision.vision_available(),
        tuple(os.getenv(key) for key in names),
    )


def previous_records(previous, selected_profile):
    records = defaultdict(list)
    # A previously unavailable vision service may recover on the next upload.
    # Reparse when it is enabled so a partial description is never reused as final.
    if (
        not previous
        or selected_profile[2]
        or previous.get("ingest_profile")
        not in (selected_profile, json.loads(json.dumps(selected_profile)))
    ):
        return records
    chunks = previous.get("all_chunks", [])
    metadata = previous.get("all_metadatas", [])
    contexts = previous.get("all_contexts", [])
    if len(chunks) != len(metadata) or (
        selected_profile[1] != "off" and len(chunks) != len(contexts)
    ):
        return records
    for i, (text, meta) in enumerate(zip(chunks, metadata)):
        key = (meta["document_id"], meta["document_name"])
        records[key].append((text, meta, contexts[i] if contexts else ""))
    return records


def document_id(data):
    return sha256(data).hexdigest()


def copy_parents(records, source_directory, destination):
    parents = {meta["parent_id"] for _, meta, _ in records if "parent_id" in meta}
    if not parents:
        return
    target = destination / "parents"
    target.mkdir(exist_ok=True)
    source = Path(source_directory) / "parents"
    for parent in parents:
        name = parent + ".json"
        copyfile(source / name, target / name)


def prior_vector_path(previous):
    directory = previous.get("index_directory") if previous else None
    return Path(directory) / Path(config.DB_DIR).name if directory else None
