"""Extract page evidence and optional layout metadata within the active generation."""

from collections import Counter
import os
from pathlib import Path
import re
from threading import RLock

import fitz

from . import intelligence
from .config import IMAGES_DIR, debug_log
from .metadata import build_document_metadata
from .scope import scoped


pdf_lock = RLock()


def extract_text_and_images(pdf_path: str, *, checkpoint=lambda: None):
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"Could not find the PDF at: {pdf_path}")
    image_dir = Path(scoped(IMAGES_DIR))
    image_dir.mkdir(parents=True, exist_ok=True)
    meta = build_document_metadata(pdf_path, os.path.basename(pdf_path))
    policy = os.getenv("RAG_PDF", "light")
    if policy not in {"light", "auto", "layout", "docling"}:
        raise ValueError("Unknown PDF processing policy")
    pages, saved = [], []
    try:
        with pdf_lock, fitz.open(pdf_path) as pdf:
            title = ((pdf.metadata or {}).get("title") or "").strip()
            if title:
                meta["title"] = title
            entries = iter(pdf.get_toc())
            entry = next(entries, None)
            headings = {}
            margins = Counter()
            if policy != "light" and len(pdf) > 1:
                for page in pdf:
                    checkpoint()
                    margins.update(
                        {
                            intelligence.margin_key(block, page)
                            for block in page.get_text("blocks")
                        }
                        - {None}
                    )
            inferred = ""
            for offset, page in enumerate(pdf, 1):
                checkpoint()
                while entry and entry[2] <= offset:
                    level, heading, destination = entry
                    if destination > 0 and heading.strip():
                        headings = {
                            depth: value
                            for depth, value in headings.items()
                            if depth < level
                        }
                        headings[level] = heading
                    entry = next(entries, None)
                blocks = [b for b in page.get_text("blocks") if b[6] == 0]
                blocks.sort(key=lambda b: (round(b[0] / 100), b[1]))
                advanced = policy in {"layout", "docling"}
                columns = False
                if policy != "light":
                    filtered = [
                        b
                        for b in blocks
                        if margins[intelligence.margin_key(b, page)] < 2
                    ]
                    ordered, columns = intelligence.layout(page, filtered)
                    advanced = (
                        advanced
                        or len(filtered) < len(blocks)
                        or columns
                        or not filtered
                        or len(page.get_drawings()) >= 3
                        or bool(intelligence.captions(" ".join(b[4] for b in filtered)))
                    )
                    if advanced:
                        blocks = ordered
                if advanced:
                    text = "\n".join(intelligence.paragraph(b[4]) for b in blocks)
                else:
                    text = "\n".join(b[4].replace("-\n", "").strip() for b in blocks)
                images = []
                for index, image in enumerate(page.get_images(full=True)):
                    blob = pdf.extract_image(image[0])
                    if blob and len(blob["image"]) > 10240:
                        path = (
                            image_dir
                            / f"graph_{meta['document_id'][:8]}_p{offset}_{index}.{blob['ext']}"
                        )
                        path.write_bytes(blob["image"])
                        images.append(str(path))
                        saved.append(str(path))
                record = dict(page_num=offset, text=text, images=images)
                if headings:
                    ordered = [headings[depth] for depth in sorted(headings)]
                    record.update(section=ordered[0], heading=ordered[-1])
                    if len(ordered) > 1:
                        record["subsection"] = ordered[1]
                if advanced:
                    intelligence.analyze(page, record, blocks, columns)
                    if record.get("heading"):
                        inferred = record["heading"]
                    if inferred:
                        record.setdefault("section", inferred)
                pages.append(record)
        if policy == "docling" and any(p["columns"] > 1 or p["tables"] for p in pages):
            try:
                rich = intelligence.docling_pages(pdf_path)
                for record in pages:
                    if record["columns"] > 1 or record["tables"]:
                        markdown = rich.export_to_markdown(page_no=record["page_num"])
                        if markdown:
                            record.update(
                                text=markdown, boxes=[], layout_engine="docling"
                            )
            except (ImportError, OSError, RuntimeError, ValueError, KeyError):
                for record in pages:
                    record.setdefault("warnings", []).append(
                        "Docling unavailable. Used PyMuPDF layout."
                    )
        return pages, saved, meta
    except (OSError, RuntimeError, ValueError) as exc:
        debug_log("PDF", f"Parsing failed ({type(exc).__name__})")
        return [], [], {}
