from evaluation.phase8 import OLD, OUT, read


def test_cohorts():
    lock = read(OUT/"lock.json")
    for name in ("scidocs","arguana"):
        prev = read(OLD/f"split-{name}.json")
        ids = set(lock[name]["ids"])
        assert len(ids)==200 and ids.isdisjoint(prev["ids"])
        assert prev["archive_sha256"]==lock[name]["archive"]
    assert len(set(lock["qa"]["ids"]))==600
    assert set(lock["qa"]["ids"]).isdisjoint(x["id"] for x in read(OLD.parent/"phase4c/qa-manifest.json")["cases"])
