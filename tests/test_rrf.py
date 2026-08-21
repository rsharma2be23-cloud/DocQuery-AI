from backend.services.rrf import rrf_merge


def _doc(chunk_id, page=1):
    return {"chunk_id": chunk_id, "page_number": page}


def test_rrf_prefers_items_ranked_high_in_both_lists():
    dense = [(_doc("c1"), 0.9, "text c1"), (_doc("c2"), 0.8, "text c2"), (_doc("c3"), 0.7, "text c3")]
    bm25 = [(_doc("c2"), 5.0, "text c2"), (_doc("c1"), 4.0, "text c1"), (_doc("c4"), 3.0, "text c4")]

    fused = rrf_merge(dense, bm25, k=60)
    fused_ids = [m["chunk_id"] for m, _, _ in fused]

    # c1 and c2 appear in both lists near the top -> should outrank c3/c4,
    # which only appear in one list each.
    assert fused_ids[0] in ("c1", "c2")
    assert fused_ids[1] in ("c1", "c2")
    assert set(fused_ids) == {"c1", "c2", "c3", "c4"}


def test_rrf_formula_matches_reciprocal_rank_sum():
    dense = [(_doc("c1"), 1.0, "t1")]
    bm25 = [(_doc("c1"), 1.0, "t1")]
    fused = rrf_merge(dense, bm25, k=60)
    # rank 1 in both lists -> 1/(60+1) + 1/(60+1)
    expected = 1.0 / 61 + 1.0 / 61
    assert abs(fused[0][1] - expected) < 1e-9


def test_rrf_deduplicates_by_chunk_id():
    dense = [(_doc("c1"), 1.0, "t1"), (_doc("c1"), 1.0, "t1")]
    bm25 = []
    fused = rrf_merge(dense, bm25, k=60)
    ids = [m["chunk_id"] for m, _, _ in fused]
    assert ids.count("c1") == 1


def test_rrf_handles_bm25_only_results():
    dense = []
    bm25 = [(_doc("c9"), 2.0, "t9")]
    fused = rrf_merge(dense, bm25, k=60)
    assert len(fused) == 1
    assert fused[0][0]["chunk_id"] == "c9"


def test_rrf_never_crashes_on_missing_chunk_id():
    # Legacy/partial metadata without chunk_id must not raise KeyError.
    dense = [({"page_number": 1}, 1.0, "same text")]
    bm25 = [({"page_number": 1}, 1.0, "same text")]
    fused = rrf_merge(dense, bm25, k=60)
    assert len(fused) == 1  # falls back to text-based dedup key
