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
