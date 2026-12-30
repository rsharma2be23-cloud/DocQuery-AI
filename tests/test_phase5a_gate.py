from evaluation.phase5a.gate import evaluate, latency_gate, rejected


def test_release_gate_detects_deliberate_quality_regression():
    assert rejected(evaluate()) == []
    assert rejected(evaluate(challenger=True)) == ["mrr@10", "verified"]


def test_local_latency_budget_threshold():
    assert latency_gate(100, 135)
    assert not latency_gate(100, 135.1)
