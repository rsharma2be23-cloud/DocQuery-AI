"""Log published numeric summaries to the existing offline SQLite tracker."""

import json, os
from evaluation.experiments import track
from evaluation.repro import digest, save
from . import ROOT, REPORT


def flatten(d, prefix=""):
    for k, v in d.items():
        key = prefix + k
        if isinstance(v, dict):
            if k not in ("stages", "first_stages"):
                yield from flatten(v, key + ".")
        elif type(v) in (int, float):
            yield key, v


def main():
    os.environ["MLFLOW_ENABLE_TELEMETRY"] = "false"
    os.environ["DO_NOT_TRACK"] = "1"
    import mlflow
    from mlflow.tracking import MlflowClient

    out = {}
    for path in sorted(REPORT.glob("*.json")):
        doc = json.loads(path.read_text())
        signature = digest(doc)
        checkpoint = ROOT / "tracking" / (signature + ".json")
        values = dict(flatten(doc))
        if not values:
            continue
        if not checkpoint.exists():
            rid = track(values, signature, tags={"phase": "4Y", "report": path.stem})
            save(checkpoint, dict(run_id=rid))
        rid = json.loads(checkpoint.read_text())["run_id"]
        mlflow.set_tracking_uri(
            "sqlite:///" + (ROOT.parent / "mlflow.db").resolve().as_posix()
        )
        run = MlflowClient().get_run(rid)
        assert run.data.tags["input_sha256"] == signature
        assert all(
            run.data.metrics[k.replace("@", "_at_")] == v for k, v in values.items()
        )
        out[path.stem] = dict(run_id=rid, signature=signature, metrics=len(values))
    save(ROOT / "tracking.json", out)
    print(len(out), sum(v["metrics"] for v in out.values()))


if __name__ == "__main__":
    main()
