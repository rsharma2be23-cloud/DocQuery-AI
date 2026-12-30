"""Pinned public weights, no remote model code."""

from pathlib import Path
import hashlib
import json
import requests
from evaluation.phase4x.assets import checksum
from . import ROOT


def fetch():
    for key, src in json.loads(
        Path(__file__).with_name("manifest.json").read_text()
    ).items():
        for name, h in src["files"].items():
            dest = ROOT / key / name
            dest.parent.mkdir(exist_ok=True, parents=True)

            def valid(path):
                if len(h) == 64:
                    return checksum(path) == h
                data = path.read_bytes()
                return (
                    hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == h
                )

            if dest.exists() and valid(dest):
                continue
            tmp = dest.with_suffix(".part")
            url = (
                f"https://huggingface.co/{src['repo']}/resolve/{src['revision']}/{name}"
            )
            offset = tmp.stat().st_size if tmp.exists() else 0
            with requests.get(
                url,
                headers={"Range": f"bytes={offset}-"} if offset else {},
                stream=True,
                timeout=120,
            ) as r:
                r.raise_for_status()
                with tmp.open("ab" if r.status_code == 206 else "wb") as f:
                    for block in r.iter_content(2**20):
                        f.write(block)
            if not valid(tmp):
                raise ValueError(name)
            tmp.replace(dest)
            print(name, flush=True)


if __name__ == "__main__":
    fetch()
