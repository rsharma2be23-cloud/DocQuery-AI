"""Run against a detached worktree or current checkout. Never open live indexes."""

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from time import perf_counter


def run(root):
    sys.path.insert(0, str(root.resolve()))
    from backend.services import parser, chunker, bm25

    pdf = root / "data/sample_document.pdf"
    with tempfile.TemporaryDirectory() as folder:
        parser.IMAGES_DIR = folder
        bm25.BM25_INDEX_DIR = folder
        for attr in ("CORPUS_PATH", "CHUNKS_PATH", "METADATA_PATH", "MANIFEST_PATH"):
            setattr(bm25, attr, str(Path(folder) / Path(getattr(bm25, attr)).name))
        t = perf_counter()
        pages, _, meta = parser.extract_text_and_images(str(pdf))
        parsed = perf_counter()
        chunks = [
            c for p in pages for c in chunker.chunk_document_text(p["text"], 400, 50)
        ]
        split = perf_counter()
        if not chunks:
            raise RuntimeError("No chunks. Check tokenizer and PDF.")
        bm25.build_bm25_index(chunks, [meta] * len(chunks))
        built = perf_counter()
        hits = bm25.search_bm25("model", top_k=15)
        return dict(
            pdf_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),
            pages=len(pages),
            chunks=len(chunks),
            parse_s=parsed - t,
            split_s=split - parsed,
            bm25_build_s=built - split,
            first_search_s=perf_counter() - built,
            hits=len(hits),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    print(json.dumps(run(cli.parse_args().root), indent=2))
