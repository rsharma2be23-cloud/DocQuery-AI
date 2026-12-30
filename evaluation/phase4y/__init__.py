"""Phase 4Y research only."""

from pathlib import Path
from evaluation.repro import save

ROOT = Path(".phase1/4y")
REPORT = Path("evaluation/reports/phase4y")


def publish(label, data):
    path = REPORT / (label + ".json")
    if path.exists():
        raise FileExistsError(path)
    save(path, data)
