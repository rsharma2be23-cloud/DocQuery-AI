"""Record runtime and machine provenance without importing model engines."""

import os
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
import psutil
from evaluation.repro import save
from . import REPORT, checksum


def main():
    packages = (
        "fastembed",
        "onnxruntime",
        "numpy",
        "scipy",
        "chromadb",
        "fastapi",
        "bm25s",
        "transformers",
        "torch",
        "sentence-transformers",
        "pyarrow",
        "ruff",
        "psutil",
    )
    gpu = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    mem = psutil.virtual_memory()
    result = dict(
        platform=platform.platform(),
        processor=platform.processor(),
        logical_cpus=os.cpu_count(),
        physical_cpus=psutil.cpu_count(logical=False),
        ram_bytes=mem.total,
        python=platform.python_version(),
        packages={k: version(k) for k in packages},
        gpu=gpu,
        cuda_overlay=sorted(
            p.name for p in Path(".phase1/4y/cuda").glob("torch-*.dist-info")
        ),
        app_commit="59a2d290e5f366707c485d83fe77bd5e212dbfbb",
        api_lock_sha256=checksum(Path("requirements-api.txt")),
    )
    save(REPORT / "environment.json", result)
    print(result["gpu"], flush=True)


if __name__ == "__main__":
    main()
