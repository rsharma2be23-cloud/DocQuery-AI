import os

import pytest

from backend.services.parser import extract_text_and_images

SAMPLE_PDF = os.path.join(os.path.dirname(__file__), "..", "data", "sample_document.pdf")


def test_extract_text_and_images_raises_on_missing_file():
    with pytest.raises(FileNotFoundError):
        extract_text_and_images("/definitely/not/a/real/path.pdf")


@pytest.mark.skipif(not os.path.exists(SAMPLE_PDF), reason="sample_document.pdf not staged")
def test_extract_text_and_images_returns_pages_and_metadata():
    pages, image_paths, doc_meta = extract_text_and_images(SAMPLE_PDF)
    assert len(pages) > 0
    assert all("page_num" in p and "text" in p and "images" in p for p in pages)
    assert doc_meta["document_id"]  # SHA-256 hash computed
    assert len(doc_meta["document_id"]) == 64
    assert doc_meta["document_name"] == "sample_document.pdf"
    # Some page should contain non-trivial extracted text.
    assert any(len(p["text"]) > 20 for p in pages)
