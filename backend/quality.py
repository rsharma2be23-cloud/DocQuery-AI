"""Private offline PDF retrieval using a frozen optional Phase 7 profile."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .services.metadata import build_chunk_metadata
from .services.parser import extract_text_and_images
from .services.chunker import chunk_document_text
from .services.scope import generation


def retrieve(paths, query, profile="balanced", limit=5):
    # Keep heavyweight dependencies outside the default FastAPI import path.
    from evaluation.phase7.pipeline import build, frozen
    from evaluation.phase7 import OUT, read

    if profile not in ("balanced", "maximum") or not 1 <= limit <= 20:
        raise ValueError("Invalid profile or depth")
    gate = read(OUT / "confirmation.json")["gate"]
    required = ("bounded", "ci_positive", "domain_floor", "recall", "no_failures")
    if any(gate.get(name) is not True for name in required):
        raise RuntimeError("Confirmation gate did not pass")
    if not 1 <= len(paths) <= 16:
        raise ValueError("Supply 1 to 16 trusted PDFs")
    chunks = []
    metadata = []
    seen = set()
    with TemporaryDirectory() as private, generation(Path(private)):
        for path in paths:
            path = Path(path)
            if (
                path.suffix.lower() != ".pdf"
                or not path.is_file()
                or path.stat().st_size > 32 * 2**20
            ):
                raise ValueError("Invalid PDF input")
            pages, _, meta = extract_text_and_images(str(path))
            if not pages:
                raise ValueError("PDF has no readable pages")
            if meta["document_id"] in seen:
                continue
            seen.add(meta["document_id"])
            count = 0
            for page in pages:
                for chunk in chunk_document_text(page["text"]):
                    if len(chunks) >= 4096:
                        raise ValueError("Local chunk budget exceeded")
                    chunks.append(chunk)
                    metadata.append(build_chunk_metadata(meta, page["page_num"], count))
                    count += 1
            if not count:
                raise ValueError("PDF has no indexable text")
        engine, _ = build(chunks, frozen()[profile])
        _, positions = engine.search(query)
        return [dict(text=chunks[i], metadata=metadata[i]) for i in positions[:limit]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, nargs="+")
    parser.add_argument(
        "--profile", choices=["balanced", "maximum"], default="balanced"
    )
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()
    print(
        json.dumps(
            retrieve(args.pdf, input("Query > "), args.profile, args.limit), indent=2
        )
    )
