"""Deterministic queries over complete, authorized table snapshots."""

from collections import defaultdict
from decimal import Decimal, localcontext
import json
import re

QUERY = re.compile(
    r"(min|max|sum|mean|value|compare|difference|percent change) (.{1,140})", re.I
)
CELL = re.compile(
    r"([+-]?(?:\d{1,3}(?:,\d{3})+|\d{1,15})(?:\.\d{1,8})?)\s*(%|[A-Za-zµ]{1,10})?"
)
HEADER_UNIT = re.compile(r"\((%|[A-Za-zµ]{1,10})\)\s*$")


def evaluate(question, documents):
    query = QUERY.fullmatch(question.strip())
    if not query:
        return None
    op, request = query[1].lower(), query[2]
    column, _, target = request.partition(" for ")
    names = re.split(r"\s+vs\.?\s+", target.casefold()) if target else []
    size = {"value": 1, "compare": 2, "difference": 2, "percent change": 2}.get(op, 0)
    if len(names) != size or len(set(names)) != size:
        return None
    tables = defaultdict(list)
    for doc in documents:
        meta = doc.metadata
        if meta.get("type") == "table" and meta.get("table_id"):
            tables[meta["document_id"], meta["table_id"]].append(meta)
    answers = []
    for rows in tables.values():
        answer = _table(op, column, names, rows)
        if answer is not None:
            answers.append(answer)
    return answers[0] if len(answers) == 1 else None


def _table(op, column, names, rows):
    if len(rows) > 200 or any(m.get("table_rows") != len(rows) for m in rows):
        return None
    cells = []
    labels = set()
    try:
        headers = json.loads(rows[0]["cells"])[0]
        positions = [
            i
            for i, h in enumerate(headers)
            if column.casefold() == h.casefold()
            or column.casefold() == HEADER_UNIT.sub("", h).strip().casefold()
        ]
        if len(positions) != 1:
            return None
        j = positions[0]
        unit_match = HEADER_UNIT.search(headers[j])
        unit = unit_match[1] if unit_match else ""
        for meta in rows:
            other, values = json.loads(meta["cells"])
            if other != headers or len(values) != len(headers):
                return None
            label = values[0].casefold()
            if names and label not in names:
                continue
            if names and label in labels:
                return None
            labels.add(label)
            value = CELL.fullmatch(values[j])
            if not value or (unit and value[2] and unit != value[2]):
                return None
            boxes = json.loads(meta.get("cell_boxes", "[]"))
            cells.append(
                dict(
                    label=values[0],
                    value=Decimal(value[1].replace(",", "")),
                    unit=value[2] or unit,
                    id=f"{meta['evidence_id']}_c{j + 1}",
                    document=meta["document_name"],
                    page=meta["page_number"],
                    bbox=boxes[j] if j < len(boxes) else None,
                )
            )
    except (ValueError, IndexError, KeyError, TypeError, ArithmeticError):
        return None
    if len({c["unit"] for c in cells}) != 1 or len({c["id"] for c in cells}) != len(
        cells
    ):
        return None
    if names:
        if set(names) != labels:
            return None
        cells.sort(key=lambda c: names.index(c["label"].casefold()))
    values = [c["value"] for c in cells]
    unit = cells[0]["unit"]
    with localcontext() as ctx:
        ctx.prec = 28
        if op == "compare":
            text = "; ".join(
                f"{c['label']} = {display(c['value'], unit)}" for c in cells
            )
        elif op in {"min", "max"}:
            value = min(values) if op == "min" else max(values)
            cells = [c for c in cells if c["value"] == value]
            text = f"{', '.join(c['label'] for c in cells)} = {display(value, unit)}"
        elif op == "value":
            text = display(values[0], unit)
        elif op == "difference":
            text = display(
                values[0] - values[1], "percentage points" if unit == "%" else unit
            )
        elif op == "percent change":
            if values[1] <= 0:
                return None
            text = display((values[0] - values[1]) * 100 / values[1], "%")
        else:
            result = sum(values) if op == "sum" else sum(values) / len(values)
            text = display(result, unit)
    return dict(
        value=text,
        cells=[c["id"] for c in cells],
        sources=[{k: v for k, v in c.items() if k != "value"} for c in cells],
    )


def display(value, unit):
    formatted = f"{value:f}"
    if "." in formatted:
        formatted = formatted.rstrip("0").rstrip(".")
    return formatted + (" " + unit if unit and unit != "%" else unit)


def render(result):
    return (
        result["value"]
        + "\n\n"
        + "\n".join(
            f"{cell['label']} [{cell['document']}, page {cell['page']} · {cell['id']}]"
            for cell in result["sources"]
        )
    )
