"""Build privately, then let the UI publish one complete snapshot."""

from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from . import config, contextual, dense_build, incremental, bm25, vision
from .scope import generation
from .parser import extract_text_and_images
from .windows import segments
import json
from .metadata import build_chunk_metadata
from .intelligence import rows, figure_rows
from itertools import chain
from .telemetry import stage, observe


def prepare(
    files, progress=lambda _: None, *, previous=None, directory=None, allow_vision=None
):
    chunks, metadata, names, seen = [], [], [], set()
    contexts = []
    warnings = {}
    context_mode = contextual.mode()
    ingest_profile = incremental.profile(context_mode)
    reusable = incremental.previous_records(previous, ingest_profile)
    reused_documents = 0
    directory = (
        Path(directory)
        if directory is not None
        else Path(config.DATA_DIR) / "sessions" / uuid4().hex
    )
    directory.mkdir(parents=True)
    if allow_vision is None:
        from os import getenv

        allow_vision = getenv("RAG_ALLOW_VISION") == "on"
    with generation(directory), TemporaryDirectory(dir=directory) as tmp:
        for file in files:
            name = Path(file.name.replace("\\", "/")).name
            data = file.getvalue()
            fingerprint = incremental.document_id(data)
            if fingerprint in seen:
                progress(f"Skipping duplicate {name}")
                continue
            seen.add(fingerprint)
            records = reusable.get((fingerprint, name))
            if records:
                progress(f"Reusing parsed evidence for {name}")
                incremental.copy_parents(
                    records, previous["index_directory"], directory
                )
                names.append(name)
                reused_documents += 1
                if name in previous.get("processing_warnings", {}):
                    warnings[name] = previous["processing_warnings"][name]
                for text, meta, context in records:
                    chunks.append(text)
                    metadata.append(meta.copy())
                    if context_mode != "off":
                        contexts.append(context)
                continue
            progress(f"Parsing {name}")
            path = Path(tmp) / "input.pdf"
            path.write_bytes(data)
            with stage("pdf_parse"):
                pages, _, base = extract_text_and_images(
                    str(path), checkpoint=lambda: progress("Parsing page")
                )
            observe("pdf_pages", items=len(pages))
            if not pages:
                raise ValueError(f"Unable to read {name}")
            base["document_name"] = name
            issues = [
                f"Page {page['page_num']}. {issue}"
                for page in pages
                for issue in page.get("warnings", [])
            ]
            if issues:
                warnings[name] = issues
            names.append(name)
            start = len(chunks)
            for page in pages:
                progress("Processing page")
                text = page["text"]
                parts = list(segments(text))
                if text.strip() and not parts:
                    raise ValueError(f"Chunking failed for {name}")
                page_context = (
                    dict(contextual.captions(text)) if context_mode != "off" else {}
                )
                for part, offset, end, parent in parts:
                    m = build_chunk_metadata(
                        base, page["page_num"], len(chunks) - start
                    )
                    m.update(start=offset, end=end)
                    if "boxes" in page:
                        m.update(
                            page_boxes=json.dumps(page["boxes"]),
                            columns=page["columns"],
                            ocr=page.get("ocr", False),
                        )
                    if parent:
                        left, right = parent
                        parent_id = f"{m['page_id']}_{left}_{right}"
                        m["parent_id"] = parent_id
                        folder = directory / "parents"
                        folder.mkdir(exist_ok=True)
                        path = folder / (parent_id + ".json")
                        if not path.exists():
                            path.write_text(
                                json.dumps(
                                    dict(start=left, end=right, text=text[left:right])
                                ),
                                encoding="utf8",
                            )
                    for key in ("section", "subsection", "heading"):
                        if page.get(key):
                            m[key] = page[key]
                    m["evidence_id"] = (
                        m["page_id"]
                        + ":"
                        + str(offset if offset >= 0 else m["chunk_id"])
                        + ":"
                        + str(len(part))
                    )
                    chunks.append(part)
                    metadata.append(m)
                    if context_mode != "off":
                        parent_excerpt = (
                            text[parent[0] : min(parent[1], parent[0] + 240)]
                            if parent
                            else ""
                        )
                        contexts.append(
                            contextual.prefix(m | page_context, parent_excerpt)
                        )
                for item, m in chain(rows(page, base), figure_rows(page, base)):
                    chunks.append(item)
                    metadata.append(m)
                    if context_mode != "off":
                        contexts.append(contextual.prefix(m))
            descriptions = (
                vision.describe_document_images(pages, base) if allow_vision else []
            )
            for caption, m in descriptions:
                m.update(
                    page_id=f"{base['document_id']}_p{m['page_number']}",
                    evidence_id=m["chunk_id"],
                )
                chunks.append(caption)
                metadata.append(m)
                if context_mode != "off":
                    contexts.append(contextual.prefix(m))
            if len(chunks) == start:
                raise ValueError(f"No searchable content in {name}")
        if not chunks:
            raise ValueError("No searchable files")
        progress("Indexing vectors and keywords")
        index_texts = chunks
        if context_mode in {"dense", "both"}:
            index_texts = [
                contextual.indexed_text(t, c, dense=True)
                for t, c in zip(chunks, contexts)
            ]
        with stage("dense_build"):
            build_stats = dense_build.build(
                chunks, metadata, index_texts, incremental.prior_vector_path(previous)
            )
        lexical_options = {}
        if context_mode in {"lexical", "both"}:
            lexical_options["index_texts"] = [
                contextual.indexed_text(t, c, dense=False)
                for t, c in zip(chunks, contexts)
            ]
        with stage("sparse_build"):
            bm25.build_bm25_index(chunks, metadata, **lexical_options)
    return dict(
        index_directory=str(directory),
        active_documents=names,
        processing_warnings=warnings,
        all_chunks=chunks,
        all_metadatas=metadata,
        all_contexts=contexts,
        ingest_profile=ingest_profile,
        indexing_stats=build_stats | {"reused_documents": reused_documents},
        chat_history=[],
        db_ready=True,
    )
