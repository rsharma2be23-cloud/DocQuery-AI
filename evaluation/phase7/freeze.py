"""Materialize the decision before accessing the confirmation labels."""

import platform
from pathlib import Path
from statistics import mean
from . import OUT, ROOT, key, read, checksum, save
from .data import TEST
from .pipeline import profile


def choose(plan, cal):
    # Calibration is a veto. Rank by development only.
    ref = cal["bare"]
    eligible = [
        k
        for k in plan["chosen"]
        if mean(cal[k]) >= mean(ref)
        and min(a - b for a, b in zip(cal[k], ref)) >= -0.02
    ]
    spec = lambda k: plan["values"][k]["spec"]
    maximum = next(iter(eligible), "bare")
    balanced = next((k for k in eligible if spec(k)[1] is None), "bare")
    return balanced, maximum


def main():
    import torch, psutil

    plan = read(OUT / "shortlist.json")
    cal = read(OUT / "calibration.json")
    balanced, maximum = choose(plan, cal)
    labels = dict(balanced=balanced, maximum=maximum, bare="bare", hybrid="hybrid")
    profiles = {k: profile(plan["values"][v]["spec"]) for k, v in labels.items()}
    paths = [
        "backend/services/quality_ranking.py",
        "evaluation/phase4x/branches.py",
    ] + [
        f"evaluation/phase7/{p}.py"
        for p in (
            "combine",
            "confirm",
            "data",
            "dense",
            "pipeline",
            "rankers",
            "freeze",
        )
    ]
    document = dict(
        labels=labels,
        profiles=profiles,
        fast="MiniLM L6 v2 CPU ONNX embeddings / Chroma top 15 + BM25 top 15 / RRF60 / L4 CUDA 20",
        cpu="same, L2 INT8",
        archives={d: checksum(ROOT / f"{d}.zip") for d in TEST},
        code={p: key(Path(p).read_text(encoding="utf8")) for p in paths},
        selection="best development nDCG among finalists with calibration mean >= bare and each domain >= bare minus .02. Balanced excludes cross encoders.",
        protocol="e666ba8",
        hardware=dict(
            gpu=torch.cuda.get_device_name(),
            cuda=torch.version.cuda,
            torch=str(torch.__version__),
            python=platform.python_version(),
            ram=psutil.virtual_memory().total,
            platform=platform.platform(),
        ),
        seed=43,
    )
    path = OUT / "freeze.json"
    if path.exists():
        if document != read(path):
            raise ValueError("Already frozen")
    else:
        save(path, document)
    print(labels, checksum(path))


if __name__ == "__main__":
    main()
