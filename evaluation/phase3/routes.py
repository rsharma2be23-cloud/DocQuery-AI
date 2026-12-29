"""Run after the validation sweep and offline fit."""
from .measure import SearchOptions, run

if __name__ == "__main__":
    for split in ("held", "external"):
        for policy in ("rule", "learned"):
            run(split, policy, SearchOptions(policy=policy))
