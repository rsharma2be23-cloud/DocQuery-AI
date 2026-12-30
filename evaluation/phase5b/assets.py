"""Provision public, revision-pinned CPU assets outside the image."""

from hashlib import sha256
import json
from urllib.request import urlopen
from time import sleep
from . import ROOT

MODELS = ROOT / "models"
E = "d13954661f83248295ba75c1ed411eef3b7b936e"
L = "1b5cd67b15209f24824c50370e0397743aa9b787"
ENC = {
    "model.onnx": "bbd7b466f6d58e646fdc2bd5fd67b2f5e93c0b687011bd4548c420f7bd46f0c5",
    "config.json": "1b4d8e2a3988377ed8b519a31d8d31025a25f1c5f8606998e8014111438efcd7",
    "special_tokens_map.json": "5d5b662e421ea9fac075174bb0688ee0d9431699900b90662acd44b2a350503a",
    "tokenizer.json": "851ca67100d372ca3ae031a6abd168f53489eebfd7d89523f35c5c9b4d372c3c",
    "tokenizer_config.json": "abda01c8c14c5151ae498aceb30db406d6b91242c394fd88d3b6fd5a63a101e6",
}
RANK = {
    "int8.onnx": "2c7f4c682cf9320acb3748c619b2e21d24ef460e2f96b98b0ab6b190c5eb2ca9",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
}


def get(path, url, expected):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and sha256(path.read_bytes()).hexdigest() == expected:
        return
    for attempt in range(3):
        try:
            with urlopen(url, timeout=90) as f:
                data = f.read()
            break
        except OSError:
            if attempt == 2:
                raise
            sleep(3)
    if sha256(data).hexdigest() != expected:
        raise ValueError(path)
    path.write_bytes(data)


if __name__ == "__main__":
    root = MODELS / "fastembed/models--qdrant--all-MiniLM-L6-v2-onnx"
    for f, key in ENC.items():
        get(
            root / "snapshots" / E / f,
            f"https://huggingface.co/qdrant/all-MiniLM-L6-v2-onnx/resolve/{E}/{f}",
            key,
        )
    (root / "refs").mkdir(exist_ok=True)
    (root / "refs/main").write_text(E)
    rank = MODELS / "phase2/L2"
    for f, key in RANK.items():
        remote = f if f == "tokenizer.json" else "onnx/model_quint8_avx2.onnx"
        get(
            rank / f,
            f"https://huggingface.co/cross-encoder/ms-marco-MiniLM-L2-v2/resolve/{L}/{remote}",
            key,
        )
    (rank / "export.json").write_text(
        json.dumps(dict(files=RANK, revision=L, max_length=512))
    )
    get(
        MODELS / "tokens/9b5ad71b2ce5302211f9c61530b329a4922fc6a4",
        "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken",
        "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7",
    )
