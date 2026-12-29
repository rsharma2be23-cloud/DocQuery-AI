"""Record the local API benchmark in the existing SQLite MLflow store."""

import json
from pathlib import Path
from .experiments import track

if __name__ == "__main__":
    data = json.loads(
        Path("evaluation/reports/phase4-api-verified.json").read_text(encoding="utf8")
    )
    metrics = {
        f"concurrency_{n}_{key}": value
        for n, case in data["cases"].items()
        for key, value in case.items()
    }
    run = track(
        metrics,
        data["inputs"],
        tags=dict(
            git_sha=data["git_sha"],
            workload=data["workload"],
            platform=json.dumps(data["hardware"]),
            model=json.dumps(data["model"]),
        ),
    )
    print(run)
