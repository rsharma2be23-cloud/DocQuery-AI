"""Controlled PDF extraction, downstream retrieval and OCR metrics."""

from io import BytesIO
import os
import re
from tempfile import TemporaryDirectory
from pathlib import Path
import fitz
from langchain_core.documents import Document
from backend.services import config, ingest, retrieval
from backend.services.parser import extract_text_and_images
from backend.services.table_qa import evaluate
from evaluation.phase2 import timed, peak
from . import ROOT, REPORT, generation, save

SCAN = "The archive contains 120 records. The survey started in 2024."
HEADERS = ["Model", "Accuracy (%)", "Latency (ms)"]
CELLS = [["Atlas", "92.5", "20"], ["Vega", "89.5", "30"], ["Nova", "86", "40"]]
ORDER = ["LEFT ONE", "LEFT TWO", "RIGHT ONE", "RIGHT TWO"]


def fixture():
    with fitz.open() as pdf:
        for i in range(2):
            p = pdf.new_page()
            p.insert_text((40, 35), "Evaluation Archive")
            p.insert_text((40, 805), "Research Lab Footer")
            for x, y, s in [
                (40, 110, ORDER[0]),
                (340, 110, ORDER[2]),
                (70, 180, ORDER[1]),
                (340, 180, ORDER[3]),
            ]:
                p.insert_text((x, y), s)
        page = pdf.new_page()
        page.insert_text((40, 55), "Table 1. Evaluation metrics")
        for x in (40, 200, 360, 520):
            page.draw_line((x, 70), (x, 190))
        for i in range(5):
            page.draw_line((40, 70 + i * 30), (520, 70 + i * 30))
        for i, row in enumerate([HEADERS, *CELLS]):
            for j, cell in enumerate(row):
                page.insert_text((55 + j * 160, 91 + i * 30), cell)
        page.draw_rect((50, 300, 165, 385), fill=(0.2, 0.4, 0.6))
        page.insert_text((50, 405), "Figure 1. Atlas throughput by segment.")
        with fitz.open() as source:
            p = source.new_page()
            p.insert_text((55, 100), SCAN, fontsize=17)
            image = p.get_pixmap(matrix=fitz.Matrix(2, 2)).tobytes("png")
            scan = pdf.new_page()
            scan.insert_image(scan.rect, stream=image)
        upload = BytesIO(pdf.tobytes())
    upload.name = "results.pdf"
    return upload


def distance(a, b):
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(previous[j] + 1, row[-1] + 1, previous[j - 1] + (x != y)))
        previous = row
    return previous[-1] / max(1, len(a))


def run():
    os.environ.update(RAG_CACHE="off", RAG_RANKER="L2-int8")
    config.DATA_DIR = str(ROOT / "layout-bench")
    upload = fixture()
    out = {}
    with TemporaryDirectory(dir=ROOT) as temp:
        path = Path(temp) / "results.pdf"
        path.write_bytes(upload.getvalue())
        with generation(Path(temp) / "parsed"):
            for mode, ocr in [("light", "off"), ("auto", "off"), ("auto", "on")]:
                os.environ.update(RAG_PDF=mode, RAG_OCR=ocr)
                tag = f"{mode}-{ocr}"
                (pages, _, _), ms = timed(lambda: extract_text_and_images(str(path)))
                assert len(pages) == 4
                text = pages[0]["text"]
                order = [text.index(line) for line in ORDER]
                scan = " ".join(pages[-1]["text"].split())
                tables = pages[2].get("tables", [])
                matches = sum(
                    a == b
                    for a, b in zip(
                        sum(tables[0]["rows"], []) if tables else [], sum(CELLS, [])
                    )
                )
                out[tag] = dict(
                    parse_ms=ms,
                    ms_per_page=ms / 4,
                    pages_per_second=4000 / ms,
                    order_accuracy=sum(
                        order[i] < order[j] for i in range(4) for j in range(i + 1, 4)
                    )
                    / 6,
                    headers_removed="Research Lab Footer" not in text
                    and "Evaluation Archive" not in text,
                    cer=distance(SCAN, scan),
                    wer=distance(SCAN.split(), scan.split()),
                    table_cell_accuracy=matches / 9,
                    scanned=pages[-1].get("scanned", False),
                    warnings=pages[-1].get("warnings", []),
                )
                state, build_ms = timed(lambda: ingest.prepare([upload]))
                docs = [
                    Document(page_content=t, metadata=m)
                    for t, m in zip(state["all_chunks"], state["all_metadatas"])
                ]
                expected = [
                    ("max Accuracy", "Atlas = 92.5%"),
                    ("difference Accuracy for Atlas vs Vega", "3 percentage points"),
                    ("percent change Latency for Nova vs Atlas", "100%"),
                    ("mean Latency", "30 ms"),
                    ("sum Latency", "90 ms"),
                    ("value Accuracy for Vega", "89.5%"),
                    (
                        "compare Accuracy for Atlas vs Vega",
                        "Atlas = 92.5%; Vega = 89.5%",
                    ),
                ]
                correct = valid = 0
                for query, value in expected:
                    result = evaluate(query, docs)
                    if result and result["value"] == value:
                        correct += 1
                        valid += all(
                            c["document"] == "results.pdf"
                            and c["page"] == 3
                            and c["bbox"]
                            for c in result["sources"]
                        )
                with generation(state["index_directory"]):
                    hits, ms = timed(
                        lambda: retrieval.hybrid_search_with_diagnostics(
                            "Table evaluation accuracy latency Atlas Vega", k=5
                        )
                    )
                    figures, _ = retrieval.hybrid_search_with_diagnostics(
                        "Figure 1 Atlas throughput by segment", k=5
                    )
                table_hits = sum(d.metadata.get("type") == "table" for d in hits[0])
                figure_hits = sum(
                    d.metadata.get("type") == "figure_caption" for d in figures
                )
                out[tag].update(
                    build_ms=build_ms,
                    search_ms=ms,
                    peak_bytes=peak(),
                    table_recall_at_5=table_hits / 3,
                    figure_hit_at_5=bool(figure_hits),
                    table_answer_accuracy=correct / len(expected),
                    table_citations_correct=valid,
                )
    return out


if __name__ == "__main__":
    result = run()
    save(REPORT / "layout.json", result)
    print(result)
