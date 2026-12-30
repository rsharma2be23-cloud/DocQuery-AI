import pytest
from evaluation.phase4y.common import evaluate, delta


def test_oracle_depth_and_paired_delta():
    q = dict(gold=["a", "b"])
    ids = ["a"] + list(map(str, range(19))) + ["b"]
    r = evaluate(ids, q)
    assert r["recall@20"] == 0.5 and r["recall@50"] == 1
    assert delta([r], [r])["recall@10"] == [0, 0, 0]
    with pytest.raises(ValueError):
        delta([r], [])


def test_postings_and_adaptive_fusion():
    import numpy as np
    from scipy.sparse import csc_matrix, csr_matrix
    from evaluation.phase4y.candidates import inverted, blend

    x = csc_matrix([[1.0, 0, 2], [0, 9, 3]])
    for q in (csr_matrix([[4.0, 0, 3]]), csr_matrix((1, 3))):
        np.testing.assert_allclose(inverted(x, q), (x @ q.T).toarray().ravel())
    assert blend([[1, 2], []]) == [1, 2]
    assert blend([[1, 2], [2, 3]])[0] == 2


def test_agreement_profile(monkeypatch):
    from backend.services.rrf import fuse
    from backend.services.search_options import SearchOptions

    monkeypatch.setenv("RAG_FUSION", "agreement")
    for key in ("RAG_DENSE_K", "RAG_SPARSE_K", "RAG_RRF_K"):
        monkeypatch.delenv(key, raising=False)
    opt = SearchOptions.from_env()
    assert opt.dense_k == opt.sparse_k == 100 and opt.damping == 10
    a, b, c = [({"chunk_id": k}, 0, k) for k in "abc"]
    assert fuse("", [a, b], [b, c], opt.fusion, 10)[0][1] == pytest.approx(
        1 / 12 + 0.8 / 11
    )
    assert fuse("", [a], [c], opt.fusion, 10)[1][1] == pytest.approx(0.35 / 11)
    assert fuse("", [], [c], opt.fusion, 10)[0][1] == pytest.approx(1 / 11)


def test_segmented_maxsim_and_calibration():
    import numpy as np
    from evaluation.phase4y.late import maxsim, pack
    from evaluation.phase4y.confidence import report

    q = np.eye(2, dtype="f")
    docs = [pack(q), pack(-q[:1]), pack(q[1:])]
    np.testing.assert_allclose(maxsim(q, docs), [2, -1, 1])
    r = report(np.array([1, 0, 1, 0]), np.array([1.0, 0, 0.9, 0.8]))
    assert r["at80"]["risk"] == pytest.approx(1 / 3)
    assert r["at80"]["false_accept"] == 0.5 and r["at80"]["coverage"] == 0.75


def test_citation_checks_and_abstentions():
    from evaluation.phase4y.judge import assess, extract, metrics, verify

    lines = {"E1": "Delta audit. The recorded dose was 13 mg."}
    q = "What dose did Delta record?"
    assert extract(q, lines) == ("13 mg", ["E1"])
    for answer in ("13 kg", "31 mg"):
        assert not verify(q, lines, (answer, ["E1"]))[0]
    assert not extract(q.replace("Delta", "Gamma"), lines)[0]
    c = dict(gold=["Delta"], answer="13 mg", lines=lines, titles=["Delta"])
    missed = assess(c, ("", []))
    assert metrics([missed | dict(ms=1)])["risk"] is None
    assert not assess(c, ("13 mg", ["E2"]))["supported"]


def test_retrieval_view_boundaries(tmp_path):
    import json
    from backend.workspaces import Workspaces, ServiceError

    store = Workspaces(tmp_path)
    try:
        index = "a" * 32
        for name in ("alpha", "beta"):
            path = store.location(name, index)
            path.mkdir(parents=True)
            meta = dict(document_id="same", document_name=name)
            (path / "snapshot.json").write_text(
                json.dumps(
                    dict(all_metadatas=[meta, meta], all_chunks=["private", "body"])
                )
            )
            with store.db() as db:
                db.execute("INSERT INTO live VALUES (?,?)", (name, index))
        for name in ("alpha", "beta", "alpha"):
            with store.snapshot(name, retrieval_only=True) as (_, data):
                assert "all_chunks" not in data and len(data["all_metadatas"]) == 1
                assert data["all_metadatas"][0].pop("document_name") == name
        with store.snapshot("alpha") as (_, data):
            assert data["all_chunks"][0] == "private"
        alpha = store.location("alpha", index)
        (alpha / "snapshot.json").write_text("bad")
        with pytest.raises(ServiceError):
            with store.snapshot("alpha", retrieval_only=True):
                pass
        store.purge(alpha)
        assert alpha not in store.retrieval_views
    finally:
        store.close()


def test_mask_other_positive_slots_and_weak_negatives():
    from evaluation.phase4y.common import false_negatives

    batch = [
        dict(domain="a", p="1", h="3", gold=["1", "2"]),
        dict(domain="a", p="1", h="2", gold=["1"]),
        dict(domain="b", p="2", h="1", gold=["2"]),
    ]
    assert false_negatives(batch) == [
        [False, True, False, False, True, False],
        [True, False, False, False, False, False],
        [False] * 6,
    ]
