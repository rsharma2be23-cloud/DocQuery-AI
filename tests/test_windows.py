import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from backend.services import windows


@pytest.mark.parametrize("kind", ["sentence", "section", "hierarchical", "token"])
def test_budget_and_offsets(kind, monkeypatch):
    tok = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    monkeypatch.setattr(windows, "tokenizer", lambda: (tok, 12))
    text = "First line.\nSecond line with evidence. " * 200
    spans = list(windows.segments(text, kind, 512, 0.1))
    assert all(
        text[a:b] == part and windows.count(part) <= 12 for part, a, b, p in spans
    )
    assert all(
        any(a <= i < b for _, a, b, p in spans)
        for i, c in enumerate(text)
        if not c.isspace()
    )
    if kind == "hierarchical":
        assert len({p for _, a, b, p in spans}) > 1


def test_expansion(tmp_path, monkeypatch):
    from backend.services.scope import generation
    from langchain_core.documents import Document
    import json

    monkeypatch.setattr(windows, "count", lambda text: len(text.split()))
    parent = "f" * 64 + "_p1_0_7"
    d = Document(
        page_content="one", metadata={"chunk_id": "child", "parent_id": parent}
    )
    with generation(tmp_path):
        folder = tmp_path / "parents"
        folder.mkdir()
        (folder / (parent + ".json")).write_text(
            json.dumps(dict(start=0, end=7, text="one two"))
        )
        assert windows.expand([d], 1) == [d]
        expanded = windows.expand([d, d], 2)
        assert len(expanded) == 1 and expanded[0].metadata["child_id"] == "child"
