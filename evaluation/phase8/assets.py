"""Use Phase 7's digest-verified downloader with isolated paths."""

import sys
from unittest.mock import patch
from evaluation.phase7 import assets
from . import ROOT, OUT

MODELS = {
    "compact": (
        "ibm-granite/granite-embedding-small-english-r2",
        "2ab6fa8ea2d674564defd37171ae19079b864b33",
    ),
    "decoder": (
        "Qwen/Qwen3-Embedding-0.6B",
        "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
    ),
    "reader": (
        "deepset/tinyroberta-squad2",
        "12b287c9df677e28b07f0a023850dba68c997dbf",
    ),
}

if __name__ == "__main__":
    with patch.multiple(assets, ROOT=ROOT, OUT=OUT, MODELS=MODELS):
        for name in sys.argv[1:]:
            assets.fetch(name)
