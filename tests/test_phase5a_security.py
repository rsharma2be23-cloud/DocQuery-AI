from evaluation.phase5a.security import ambiguous_endpoint, suite


def test_fixed_evidence_integrity_cases():
    results = suite()
    assert len(results) == 9
    assert all(row["passed"] for row in results)


def test_ambiguous_evidence_lookup_fails_closed():
    assert ambiguous_endpoint()
