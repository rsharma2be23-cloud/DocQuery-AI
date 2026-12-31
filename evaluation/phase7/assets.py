"""Fetch only pinned config, tokenizer and safetensors into the private cache."""

from hashlib import sha1
import sys
import requests
from . import ROOT, OUT, checksum, save, read

MODELS = {
    "granite": (
        "ibm-granite/granite-embedding-english-r2",
        "47ea694b257b703fee9253d75c2b1f2985180498",
    ),
    "teacher": ("BAAI/bge-reranker-base", "2cfc18c9415c912f9d8155881c133215df768a70"),
    "ettin": (
        "cross-encoder/ettin-reranker-150m-v1",
        "025501c4e0f9bbeb4c5b198318e0089ff061cc14",
    ),
}


def fetch(name):
    repo, rev = MODELS[name]
    base = "https://huggingface.co/"
    files = [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors",
    ]
    if name == "ettin":
        files += [
            f"{s}/model.safetensors" for s in ("2_Dense", "3_LayerNorm", "4_Dense")
        ]
    manifest = OUT / f"{name}-assets.json"
    if manifest.exists():
        hashes = read(manifest)["files"]
    else:
        response = requests.get(
            f"{base}api/models/{repo}/revision/{rev}?blobs=true", timeout=35
        )
        response.raise_for_status()
        hashes = {
            x["rfilename"]: x.get("lfs", {}).get("sha256", x["blobId"])
            for x in response.json()["siblings"]
            if x["rfilename"] in files
        }
        assert set(files) == hashes.keys()
        save(manifest, dict(repo=repo, revision=rev, files=hashes))
    for file in files:
        dest = ROOT / name / file
        dest.parent.mkdir(parents=True, exist_ok=True)
        h = hashes[file]

        def valid(path):
            if len(h) == 64:
                return checksum(path) == h
            data = path.read_bytes()
            return sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == h

        if dest.exists() and valid(dest):
            continue
        tmp = dest.with_suffix(".part")
        start = tmp.stat().st_size if tmp.exists() else 0
        with requests.get(
            f"{base}{repo}/resolve/{rev}/{file}",
            stream=True,
            timeout=100,
            headers={"Range": f"bytes={start}-"} if start else {},
        ) as r:
            if r.status_code not in (200, 206):
                raise ValueError((file, r.status_code))
            with tmp.open("ab" if r.status_code == 206 else "wb") as out:
                for block in r.iter_content(2**20):
                    out.write(block)
        if not valid(tmp):
            raise ValueError(file)
        tmp.replace(dest)
        print(name, file, flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        fetch(name)
