"""Local PDF layout and table processing. No network-backed parser."""

from .table_qa import (
    evaluate as arithmetic,
)  # Compatibility for the recovered table probe
import json, os, re
from pathlib import Path
from .contextual import captions
from .telemetry import stage


def margin_key(block, page):
    if block[6] or len(block[4]) > 110:
        return None
    y0, y1 = block[1], block[3]
    band = (
        "top"
        if y1 <= page.rect.height * 0.10
        else "bottom"
        if y0 >= page.rect.height * 0.90
        else None
    )
    return (band, " ".join(block[4].casefold().split())) if band else None


def paragraph(text):
    text = re.sub(r"(?<=[a-z])-\s*\n(?=[a-z])", "", text)
    return " ".join(text.split())


def layout(page, blocks):
    middle = page.rect.width / 2
    if any(
        b[0] < middle - 15 and b[2] > middle + 15 and "\n" in b[4].strip()
        for b in blocks
    ):
        # PyMuPDF can merge text from two columns into a single block when
        # baselines align. Recover line positions before classifying columns.
        lines = []
        for block in page.get_text("dict", flags=0)["blocks"]:
            for line in block.get("lines", []):
                text = "".join(span["text"] for span in line["spans"])
                item = (*line["bbox"], text, len(lines), 0)
                lines.append(item)
        left = sum(line[2] < middle + 5 for line in lines)
        right = sum(line[0] >= middle - 5 for line in lines)
        if left >= 2 and right >= 2:
            # Keep only lines within blocks retained by margin filtering.
            blocks = [
                line
                for line in lines
                if any(
                    b[0] <= line[0]
                    and b[1] <= line[1]
                    and b[2] >= line[2]
                    and b[3] >= line[3]
                    for b in blocks
                )
            ]
    left = [b for b in blocks if b[2] < middle + 5]
    right = [b for b in blocks if b[0] >= middle - 5 and b not in left]
    spanning = [b for b in blocks if b not in left and b not in right]
    columns = len(left) >= 2 and len(right) >= 2
    if columns:
        blocks = sorted(
            spanning + left + right,
            key=lambda b: (sum(s[1] < b[1] for s in spanning), int(b in right), b[1]),
        )
    else:
        blocks = sorted(blocks, key=lambda b: (b[1], b[0]))
    return blocks, columns


def analyze(page, record, blocks, columns):
    text = record["text"]
    scanned = not text.strip() and bool(page.get_image_info())
    record.update(
        columns=2 if columns else 1,
        scanned=scanned,
        boxes=[list(b[:4]) for b in blocks],
    )
    if scanned and os.getenv("RAG_OCR") == "on":
        try:
            with stage("pdf_ocr"):
                layer = page.get_textpage_ocr(
                    full=True,
                    dpi=200,
                    language=os.getenv("RAG_OCR_LANGUAGE", "eng"),
                    tessdata=os.getenv("TESSDATA_PREFIX"),
                )
            record["text"] = page.get_text(textpage=layer).strip()
            record["boxes"] = [
                list(b[:4]) for b in page.get_text("blocks", textpage=layer)
            ]
            record["ocr"] = True
        except (RuntimeError, ValueError) as exc:
            record.setdefault("warnings", []).append(
                f"OCR could not process page ({type(exc).__name__})."
            )
    if scanned and not record.get("ocr"):
        record.setdefault("warnings", []).append("Scanned page has no searchable text.")
    text = record["text"]
    context = dict(captions(text))
    record.update(context)
    tables = []
    if (
        context.get("table_caption")
        or len(page.get_drawings()) >= 3
        or os.getenv("RAG_TABLES") == "always"
    ):
        for number, table in enumerate(page.find_tables().tables, 1):
            cells = table.extract()
            if len(cells) < 2:
                continue
            cells = [[" ".join((s or "").split()) for s in row] for row in cells]
            tables.append(
                dict(
                    number=number,
                    box=list(table.bbox),
                    headers=cells[0],
                    rows=cells[1:],
                    cell_boxes=[
                        [list(box) if box else None for box in r.cells]
                        for r in table.rows
                    ][1:],
                )
            )
    record["tables"] = tables
    regions = [r["bbox"] for r in page.get_image_info()]
    record["figures"] = []
    for block in blocks:
        for kind, title in captions(block[4]):
            if kind == "figure_caption":
                box = min(
                    regions,
                    default=block[:4],
                    key=lambda r: (
                        abs(r[3] - block[1])
                        + abs((r[0] + r[2]) - (block[0] + block[2])) / 2
                    ),
                )
                record["figures"].append(
                    dict(caption=title, bbox=list(box), caption_box=list(block[:4]))
                )
    if "heading" not in record and text:
        first = text.splitlines()[0]
        if 2 < len(first) < 100 and (
            first.isupper() or re.match(r"^\d+(\.\d+)*\s+[A-Z]", first)
        ):
            record["heading"] = first


def rows(page, base):
    for table in page.get("tables", []):
        headers = table["headers"]
        for i, values in enumerate(table["rows"], 1):
            key = f"{base['document_id']}_p{page['page_num']}_t{table['number']}_r{i}"
            meta = dict(
                base,
                type="table",
                chunk_id=key,
                evidence_id=key,
                page_number=page["page_num"],
                page_id=f"{base['document_id']}_p{page['page_num']}",
                bbox=json.dumps(table["box"]),
                cells=json.dumps([headers, values]),
                cell_boxes=json.dumps(
                    table.get("cell_boxes", [[]] * len(table["rows"]))[i - 1]
                ),
                table_id=key.rsplit("_r", 1)[0],
                table_rows=len(table["rows"]),
                table_caption=page.get("table_caption", f"Table {table['number']}"),
                heading=page.get("heading", ""),
            )
            header = page.get("table_caption", f"Table {table['number']}")

            def line(fields):
                return "| " + " | ".join(s.replace("|", r"\|") for s in fields) + " |"

            yield (
                "\n".join(
                    [header, line(headers), line(["---"] * len(headers)), line(values)]
                ),
                meta,
            )


def figure_rows(page, base):
    for i, figure in enumerate(page.get("figures", []), 1):
        key = f"{base['document_id']}_p{page['page_num']}_f{i}"
        yield (
            figure["caption"],
            dict(
                base,
                type="figure_caption",
                page_number=page["page_num"],
                page_id=f"{base['document_id']}_p{page['page_num']}",
                chunk_id=key,
                evidence_id=key,
                bbox=json.dumps(figure["bbox"]),
                caption_box=json.dumps(figure["caption_box"]),
                figure_caption=figure["caption"],
            ),
        )


def docling_pages(path):
    """Optional offline conversion with a pre-provisioned Docling artifact tree."""
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    artifacts = Path(os.environ["RAG_DOCLING_ARTIFACTS"])
    if not artifacts.is_dir() or os.environ.get("HF_HUB_OFFLINE") != "1":
        raise ValueError("Docling requires local artifacts and offline mode")
    opts = PdfPipelineOptions(
        artifacts_path=artifacts, enable_remote_services=False, do_ocr=False
    )
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
    )
    return converter.convert(path).document
