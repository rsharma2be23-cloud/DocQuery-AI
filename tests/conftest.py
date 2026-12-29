import os
import sys
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


@pytest.fixture(autouse=True)
def offline_ci_token_count(monkeypatch):
    """Use a tiny tokenizer in CI tests that exercise evidence selection."""
    if os.getenv("DOCQUERY_CI_TOKENIZER") != "1":
        return
    from tokenizers import Tokenizer, models, pre_tokenizers
    from backend.services import windows

    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    monkeypatch.setattr(windows, "tokenizer", lambda: (tokenizer, 512))
