from evaluation.phase5a.gate import evaluate, latency_gate, rejected


def test_release_gate_detects_deliberate_quality_regression():
    assert rejected(evaluate()) == []
    assert rejected(evaluate(challenger=True)) == ["mrr@10", "verified"]


def test_local_latency_budget_threshold():
    assert latency_gate(100, 135)
    assert not latency_gate(100, 135.1)


def test_faster_failures_do_not_pass_the_load_gate():
    from evaluation.phase5a.gate import compare_load

    run = dict(
        engine="cpu",
        fixture="index",
        questions="query-set",
        target_offered_per_second=2,
        duration_target_s=65,
        workspaces=4,
        steady=dict(offered=130, success=130, successful_ms={"p95": 300}),
    )
    assert compare_load(run, run)
    rejected = run | dict(
        steady=dict(offered=130, success=129, successful_ms={"p95": 100})
    )
    assert not compare_load(run, rejected)
