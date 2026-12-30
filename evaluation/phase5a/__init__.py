"""Phase 5A private operational evaluation helpers."""

from pathlib import Path
import json

ROOT = Path(".phase1/5a")
REPORT = Path("evaluation/reports/phase5a")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))
