from evaluation.phase3.splits import groups


def test_transitive_evidence_groups():
    rows = [{"gold": keys} for keys in (["a"], ["z"], ["b", "z"], ["b", "a"])]
    assert list(groups(rows).values()) == [rows]
