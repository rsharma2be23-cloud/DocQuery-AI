"""Fetch only named public artifacts. No model code, pickle, or hosted inference."""

from hashlib import file_digest
import json
from pathlib import Path
from shutil import disk_usage
import sys
import requests
from . import ROOT


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def fetch(key):
    entry = json.loads(Path(__file__).with_name("artifacts.json").read_text())[key]
    for name, sha in entry["files"].items():
        dest = ROOT / key / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and checksum(dest) == sha:
            continue
        tmp = dest.with_suffix(".download")
        url = (
            f"https://huggingface.co/{entry['repo']}/resolve/{entry['revision']}/{name}"
        )
        with requests.get(url, stream=True, timeout=120) as response:
            response.raise_for_status()
            with tmp.open("wb") as out:
                for block in response.iter_content(2**20):
                    if disk_usage(ROOT).free < 10 * 2**30 or out.tell() > 600 * 2**20:
                        raise OSError("Cache budget exceeded")
                    out.write(block)
        if checksum(tmp) != sha:
            raise ValueError("Unexpected model artifact")
        tmp.replace(dest)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        fetch(key)
