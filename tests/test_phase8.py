from evaluation.phase8 import OLD, OUT, read


def test_cohorts():
    lock = read(OUT / "lock.json")
    for name in ("scidocs", "arguana"):
        prev = read(OLD / f"split-{name}.json")
        ids = set(lock[name]["ids"])
        assert len(ids) == 200 and ids.isdisjoint(prev["ids"])
        assert prev["archive_sha256"] == lock[name]["archive"]
    assert len(set(lock["qa"]["ids"])) == 600
    assert set(lock["qa"]["ids"]).isdisjoint(
        x["id"] for x in read(OLD.parent / "phase4c/qa-manifest.json")["cases"]
    )


def test_candidate_metrics_before_reranking():
    import numpy as np
    from evaluation.phase8 import summary

    s = np.arange(21)[None, :]
    m = summary(s, list(range(21)), [dict(grades={20: 1})], -s)
    assert m["ndcg@10"] == 1 and m["candidate20"] == 0


def test_segmented_maxsim():
    import numpy as np
    from evaluation.phase8.late import sim

    x = np.array([[1, 0], [0, 1], [0, -1]])
    np.testing.assert_array_equal(sim(np.eye(2), x, [2, 1]), [[1, 0], [1, -1]])


def test_route_depth():
    import numpy as np
    from evaluation.phase8.routing import blend

    score = blend(np.array([1.0, 0.8, 0.3]), np.array([0, 1]), 2, 0.8)
    assert np.argsort(-score).tolist() == [1, 0, 2]


def test_student_receipts():
    a, b = [read(OUT / f"D-{s}.json") for s in [43, 97]]
    assert a["trained"] == b["trained"] == 24576
    assert a["sha256"] != b["sha256"]
    assert len(a["history"]) == len(b["history"]) == 4


def test_listwise_curves():
    for fold in read(OUT / "E.json").values():
        for arm in ("ranknet", "lambda", "listnet", "approx"):
            assert len(fold[arm]["curve"]) == 32
            assert len(fold[arm]["weights"]) == 11


def test_two_hop_panel():
    rows = read(OUT / "F.json")["runs"]
    assert len({r["id"] for r in rows}) == 96
    assert {r["kind"] for r in rows} == {"bridge", "comparison"}
    assert all(
        v["both"] <= v["recall2"] <= 1 for r in rows for v in r["metrics"].values()
    )


def test_decoder_reorders_same_pool():
    for d in ("nfcorpus", "fiqa", "scifact"):
        arms = read(OUT / f"A-{d}-decoder.json")["arms"]
        assert len({v["candidate20"] for v in arms.values()}) == 1


def test_replay_receipts():
    g = read(OUT / "G.json")
    assert g["parity"]["replay"]["cos_min"] > 0.9999
    assert all(v["failed"] == 0 and v["attempts"] == 128 for v in g["load"].values())


def test_reader_fit_and_generation_separate():
    h = read(OUT / "H.json")
    assert h["fit"] + h["calibration"] == 1000
    assert 0 < h["cfg"]["cut"] < 1 and h["cfg"]["coef"] < 0
    assert set(read(OUT / "lock.json")["qa"]["ids"]).isdisjoint(
        r["id"] for r in read(OUT / "H-generated.json")["rows"]
    )

def test_locked_methods():
    from pathlib import Path
    from evaluation.phase8 import key
    plan=read(OUT/"freeze.json")
    assert plan["profiles"]["maximum"]==read(OLD/"freeze.json")["profiles"]["maximum"]
    assert plan["profiles"]["challenger"]["depth"]==32
    for p,h in plan["code"].items():
        assert key(Path(p).read_text(encoding="utf8"))==h

def test_all_reserved_queries_counted():
    for d in ("arguana","scidocs"):
        for a in ("balanced","maximum","challenger","hybrid","replay"):
            rows=read(OUT/f"I-{d}-{a}.json")["rows"]
            assert [r["id"] for r in rows]==read(OUT/"lock.json")[d]["ids"]
            assert all(r["id"] not in r["order"] and len(set(r["order"]))==len(r["order"]) for r in rows)
    assert read(OUT/"retrieval.json")["gates"]["efficiency"]
