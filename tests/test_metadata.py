import hashlib

from backend.services.metadata import (
    compute_document_hash,
    build_document_metadata,
    build_chunk_metadata,
)


def test_compute_document_hash_matches_sha256(tmp_path):
    p = tmp_path / "doc.pdf"
    p.write_bytes(b"hello world, this is a fake pdf payload")
    expected = hashlib.sha256(p.read_bytes()).hexdigest()
    assert compute_document_hash(str(p)) == expected


def test_compute_document_hash_is_deterministic(tmp_path):
    p = tmp_path / "doc.pdf"
    p.write_bytes(b"same bytes")
    assert compute_document_hash(str(p)) == compute_document_hash(str(p))


def test_compute_document_hash_changes_with_content(tmp_path):
    p1 = tmp_path / "a.pdf"
    p2 = tmp_path / "b.pdf"
    p1.write_bytes(b"content A")
    p2.write_bytes(b"content B")
    assert compute_document_hash(str(p1)) != compute_document_hash(str(p2))


def test_build_document_metadata_fields(tmp_path):
    p = tmp_path / "report.pdf"
    p.write_bytes(b"report bytes")
    meta = build_document_metadata(str(p), "report.pdf")
    assert meta["document_id"] == compute_document_hash(str(p))
    assert meta["document_name"] == "report.pdf"
    assert meta["document_version"] == meta["document_id"]
    assert meta["ingest_timestamp"].endswith("Z")


def test_build_chunk_metadata_includes_page_and_chunk_id():
    base = {"document_id": "abc123", "document_name": "x.pdf"}
    chunk_meta = build_chunk_metadata(base, page_number=3, chunk_idx=5)
    assert chunk_meta["page_number"] == 3
    assert chunk_meta["chunk_index"] == 5
    assert chunk_meta["chunk_id"] == "abc123_p3_c5"
    # Original base metadata must still be present (not dropped).
    assert chunk_meta["document_id"] == "abc123"
    assert chunk_meta["document_name"] == "x.pdf"
