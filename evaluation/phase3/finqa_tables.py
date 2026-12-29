"""FinQA dev arithmetic operator check with gold operand-to-cell mapping."""

from hashlib import sha256
from decimal import Decimal
import re
from langchain_core.documents import Document
from backend.services.intelligence import rows
from backend.services.table_qa import CELL, evaluate
from . import ROOT, REPORT, read, save

PROGRAM = re.compile(r"(add|subtract)\(([^, ]+), ([^, ]+)\)")


def number(text):
    match = CELL.fullmatch(text.strip())
    return Decimal(match[1].replace(",", "")) if match and not match[2] else None


def main():
    path = ROOT / "finqa-dev.json"
    dataset = read(path)
    results = []
    for item in dataset:
        qa = item["qa"]
        op = PROGRAM.fullmatch(qa["program"])
        table = item["table"]
        if (
            not op
            or len(table) < 3
            or not all(len(row) == len(table[0]) for row in table)
        ):
            continue
        try:
            a, b = map(Decimal, op.groups()[1:])
        except ArithmeticError:
            continue
        candidates = []
        for j, col in enumerate(table[0][1:], 1):
            values = [(i, number(row[j])) for i, row in enumerate(table[1:], 1)]
            selected_a = [i for i, v in values if a == v]
            selected_b = [i for i, v in values if b == v]
            if len(selected_a) == len(selected_b) == 1 and selected_a != selected_b:
                candidates.append((j, selected_a[0], selected_b[0]))
        if len(candidates) != 1:
            continue
        j, i, k = candidates[0]
        col = table[0][j].strip()
        if not col or col.count(" for "):
            continue
        if op[1] == "subtract":
            question = f"difference {col} for {table[i][0]} vs {table[k][0]}"
        elif len(table) == 3:
            question = f"sum {col}"
        else:
            continue
        identifier = item["id"]
        source, page_id = identifier.split(".pdf", 1)
        page_number = int(re.search(r"page_(\d+)", source)[1])
        page = dict(
            page_num=page_number,
            tables=[dict(number=1, headers=table[0], rows=table[1:], box=[])],
        )
        documents = [
            Document(page_content=text, metadata=meta)
            for text, meta in rows(
                page, dict(document_id=identifier, document_name=source + ".pdf")
            )
        ]
        result = evaluate(question, documents)
        expected = {f"{identifier}_p{page_number}_t1_r{n}_c{j + 1}" for n in (i, k)}
        result_text = result["value"] if result else ""
        found = re.match(r"^[+-]?\d+(?:\.\d+)?", result_text)
        correct = bool(
            found
            and abs(Decimal(found[0]) - Decimal(str(qa["exe_ans"])))
            <= Decimal("0.0001")
        )
        results.append(
            dict(
                id=identifier,
                operator=op[1],
                answered=bool(result),
                correct=correct,
                citations_correct=bool(result and set(result["cells"]) == expected),
            )
        )
        if len(results) == 24:
            break
    assert results
    report = dict(
        cases=results,
        sha256=sha256(path.read_bytes()).hexdigest(),
        split="development",
        methodology="First eligible single-operation add/subtract rows with uniquely matched gold operands in distinct rows of one column. Structured requests constructed from gold links. No natural-language question translation or PDF extraction scored.",
        total=len(results),
        correct=sum(r["correct"] for r in results),
        cited=sum(r["citations_correct"] for r in results),
    )
    save(REPORT / "finqa-tables.json", report)
    print({k: v for k, v in report.items() if k != "cases"})


if __name__ == "__main__":
    main()
