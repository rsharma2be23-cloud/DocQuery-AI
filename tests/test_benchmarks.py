import pytest
from evaluation.benchmarks import stats, Timer
from evaluation.benchmarks.scale import scale
import json


def test_percentiles():
    x = stats([1, 2, 3, 4])
    assert x["p50"] == 2.5 and x["p95"] == pytest.approx(3.85)
    assert x == stats([4, 1, 3, 2])
    t = Timer()
    with pytest.raises(ValueError), t.stage("error"):
        raise ValueError()
    assert len(t.samples["error"]) == 1


def test_scale(tmp_path):
    out = tmp_path / "run.json"
    scale(1000, out)
    data = json.loads(out.read_text())
    assert (
        data["warm_ms"]["n"] == 20
        and data["cache_hit_rate"] == 1
        and data["index_bytes"] > 0
    )
    with pytest.raises(FileExistsError):
        scale(1000, out)


def test_generation_hook():
    from types import SimpleNamespace

    t = Timer()
    _, tokens = t.generate(lambda: SimpleNamespace(usage_metadata={"total_tokens": 12}))
    assert tokens == 12 and len(t.samples["generation"]) == 1
