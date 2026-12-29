import json
import pytest
from langchain_core.documents import Document
from backend.services.table_qa import evaluate


def row(i, name, value, table="t", total=2):
    return Document(
        page_content="",
        metadata=dict(
            type="table",
            table_id=table,
            document_id="doc",
            document_name="report.pdf",
            page_number=2,
            evidence_id=f"{table}-r{i}",
            cells=json.dumps([["Model", "Accuracy (%)"], [name, value]]),
            table_rows=total,
            cell_boxes=json.dumps([[1, 2, 3, 4], [5, 6, 7, 8]]),
        ),
    )


@pytest.fixture
def rows():
    return [row(1, "Atlas", "92.5"), row(2, "Vega", "89.5%")]


def test_cited_comparison(rows):
    result = evaluate("difference Accuracy for Atlas vs Vega", rows)
    assert result["value"] == "3 percentage points"
    assert result["cells"] == ["t-r1_c2", "t-r2_c2"]
    assert all(s["page"] == 2 and s["bbox"] == [5, 6, 7, 8] for s in result["sources"])


def test_reject_incomplete_ambiguous_or_mixed_units(rows):
    assert evaluate("sum Accuracy", rows[:1]) is None
    assert evaluate("sum Accuracy", rows + rows) is None
    assert (
        evaluate(
            "sum Accuracy", rows + [row(2, "Atlas", "25", table="another", total=1)]
        )
        is None
    )
    assert evaluate("sum Accuracy", [rows[0], row(2, "Vega", "18 ms")]) is None
    assert evaluate("value Accuracy for Unknown", rows) is None
