"""Frozen Phase 4C evaluation. Raw data and intermediate generations stay local."""

from pathlib import Path
import json
from hashlib import file_digest, sha256

ROOT = Path(".phase1/4c")
REPORT = Path("evaluation/reports/phase4c")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def key(value):
    return sha256(value.encode()).hexdigest()
