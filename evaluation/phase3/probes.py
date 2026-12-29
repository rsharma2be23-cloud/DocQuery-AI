"""Separate CPU samples for historical modes and a depth-only NFCorpus control."""

from .measure import run, SearchOptions

if __name__ == "__main__":
    for split in ("held", "external"):
        run(
            split,
            "balanced",
            SearchOptions(sparse_k=25, candidates=0, fusion="adaptive", diversity=0.75),
            sample=32,
        )
        run(split, "deployed", SearchOptions(), sample=32)
    run("external", "five", SearchOptions(candidates=5), sample=32)
