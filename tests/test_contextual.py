from types import SimpleNamespace

from backend.services import bm25, contextual, windows
from backend.services.scope import generation


def test_context_respects_budget_without_shortening_evidence(monkeypatch):
    tokenizer = SimpleNamespace(
        encode=lambda text, add_special_tokens: SimpleNamespace(ids=text.split())
    )
    monkeypatch.setattr(windows, "tokenizer", lambda: (tokenizer, 4))
    text = contextual.indexed_text(
        "original evidence", "Title: Alpha Section: Beta", dense=True
    )
    assert text == "Title: Alpha\n\noriginal evidence"


def test_lexical_context_is_searchable_but_returns_original_evidence(tmp_path):
    with generation(tmp_path):
        bm25.build_bm25_index(
            ["original evidence", "different text", "third record"],
            [{"chunk_id": "a"}, {"chunk_id": "b"}, {"chunk_id": "c"}],
            index_texts=[
                "RareSection original evidence",
                "different text",
                "third record",
            ],
        )
        assert bm25.search_bm25("RareSection")[0][2] == "original evidence"
