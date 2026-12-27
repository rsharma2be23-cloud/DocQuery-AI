"""Build privately, then let the UI publish one complete snapshot."""

from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from . import config, vector_store, bm25, vision
from .scope import generation
from .parser import extract_text_and_images
from .chunker import chunk_document_text
from .metadata import build_chunk_metadata


def prepare(files, progress=lambda _: None):
    chunks, metadata, names, seen = [], [], [], set()
    directory = Path(config.DATA_DIR) / "sessions" / uuid4().hex
    directory.mkdir(parents=True)
    with generation(directory), TemporaryDirectory() as tmp:
        for file in files:
            name = Path(file.name.replace("\\", "/")).name
            progress(f"Parsing {name}")
            path = Path(tmp) / "input.pdf"
            path.write_bytes(file.getvalue())
            pages, _, base = extract_text_and_images(str(path))
            if not pages:
                raise ValueError(f"Unable to read {name}")
            if base["document_id"] in seen:
                progress(f"Skipping duplicate {name}")
                continue
            seen.add(base["document_id"])
            base["document_name"] = name
            names.append(name)
            start = len(chunks)
            for page in pages:
                text = page["text"]
                parts = chunk_document_text(text)
                if text.strip() and not parts:
                    raise ValueError(f"Chunking failed for {name}")
                cursor = 0
                for part in parts:
                    m = build_chunk_metadata(
                        base, page["page_num"], len(chunks) - start
                    )
                    offset = text.find(part, cursor)
                    if offset >= 0:
                        m.update(start=offset, end=offset + len(part))
                        cursor = offset + 1
                    if page.get("section"):
                        m["section"] = page["section"]
                    m["evidence_id"] = (
                        m["page_id"]
                        + ":"
                        + str(offset if offset >= 0 else m["chunk_id"])
                        + ":"
                        + str(len(part))
                    )
                    chunks.append(part)
                    metadata.append(m)
            for caption, m in vision.describe_document_images(pages, base):
                m.update(
                    page_id=f"{base['document_id']}_p{m['page_number']}",
                    evidence_id=m["chunk_id"],
                )
                chunks.append(caption)
                metadata.append(m)
            if len(chunks) == start:
                raise ValueError(f"No searchable content in {name}")
        if not chunks:
            raise ValueError("No searchable files")
        progress("Indexing vectors and keywords")
        if vector_store.create_vector_db(chunks, metadata) is None:
            raise RuntimeError("Vector indexing failed")
        bm25.build_bm25_index(chunks, metadata)
    return dict(
        index_directory=str(directory),
        active_documents=names,
        all_chunks=chunks,
        all_metadatas=metadata,
        chat_history=[],
        db_ready=True,
    )
