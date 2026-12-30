from fastapi.testclient import TestClient
from backend.main import create_app
from backend.observability import Recorder


def test_bounded_correlated_histogram():
    recorder = Recorder()
    log = recorder.bind("server-generated")
    for _ in range(400):
        log("rerank", 0.041, 3)
    log("private patient note", 5, 8)
    data = recorder.snapshot()
    assert data["stages"]["rerank"]["p95_bound"] == 0.05
    assert data["events"] == {"rerank": 400}
    assert len(data["trace"]) == 192
    assert all(row["request_id"] == "server-generated" for row in data["trace"])
    assert (
        'docquery_stage_latency_seconds_bucket{stage="rerank",le="0.05"} 400'
        in recorder.prometheus()
    )


def test_operator_snapshot_restricted_and_metadata_only(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCQUERY_METRICS_WORKSPACE", "alpha")
    tokens = {"alpha": "a" * 48, "beta": "b" * 48}
    app = create_app(tmp_path, tokens, readiness=lambda: None)
    with TestClient(app) as client:
        secret = "Local private question"
        owner = {"Authorization": "Bearer " + tokens["alpha"]}
        other = {"Authorization": "Bearer " + tokens["beta"]}
        response = client.post("/v1/retrieve", json={"query": secret}, headers=other)
        assert response.status_code == 409
        assert client.get("/v1/ops/telemetry", headers=other).status_code == 403
        status = client.get("/v1/ops/telemetry", headers=owner)
        assert status.status_code == 200
        assert secret not in status.text and tokens["beta"] not in status.text
        assert status.json()["responses"]["409"] == 1
        assert status.json()["executor"]["capacity"] == 8
        assert (
            "docquery_operation_latency_seconds_bucket"
            in client.get("/metrics", headers=owner).text
        )


def test_disabled_observation_preserves_correlation(tmp_path):
    with TestClient(
        create_app(tmp_path, {"bench": "x" * 48}, observability=False)
    ) as client:
        response = client.get("/health")
        assert response.headers["X-Request-ID"]
        assert not client.app.state.telemetry.snapshot()["responses"]


def test_concurrent_stage_totals_and_trace_isolation():
    from concurrent.futures import ThreadPoolExecutor

    collector = Recorder()

    def emit(identity):
        observe = collector.bind(str(identity))
        for _ in range(60):
            observe("pdf_parse", .05, identity)

    with ThreadPoolExecutor(8) as workers:
        list(workers.map(emit, range(8)))
    data = collector.snapshot()
    assert data["stages"]["pdf_parse"]["count"] == 480
    assert data["items"]["pdf_parse"] == 1680
    assert len(data["trace"]) == 192
    assert all(int(e["request_id"]) == e["items"] for e in data["trace"])
