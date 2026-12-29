"""Secondary post-hoc span audit of saved outputs, separate from strict copy rubric."""

from . import REPORT, read, save, digest
from .workloads import CASES, NLI_CASES
from .reliability import fixture, norm, parse, summary

ALIASES = {
    1: ["turin"],
    2: ["copper"],
    3: ["mira"],
    4: ["rainfall"],
    5: ["1,200", "1,200 samples"],
    6: ["12 may 2024"],
    7: ["92.56%"],
    8: ["5–10 mg"],
    9: ["34", "34 ms"],
    22: ["oslo"],
    24: ["17"],
}


def audit():
    run = read(REPORT / "generation.json")
    assert run["workload"] == digest([CASES, NLI_CASES])
    scores = []
    ids = []
    for row, (kind, q, lines, gold) in zip(run["per_query"], CASES, strict=True):
        i = row["id"]
        _, refs, _ = fixture(i, lines)
        claims = parse(row["raw"], refs)
        result = dict(row["scores"]["raw"])
        if len(claims) == len(gold) == 1 and i in ALIASES:
            c = claims[0]
            valid = refs[f"E{gold[0]}"]
            if norm(c.text) in ALIASES[i]:
                assert norm(c.text) in norm(valid.text)
                result.update(
                    correct=True,
                    supported=1,
                    accurate=result["numeric"],
                    valid_citations=int(c.evidence_id == valid.evidence_id),
                )
                ids.append(i)
        scores.append(result)
    return dict(
        method="Post-hoc exact short spans on single-support cases, accepting omitted unit only if supplied in question. Empty decoder output counted as abstention as in primary run.",
        aliases=digest(ALIASES),
        additional_matches=ids,
        raw=summary(scores),
    )


if __name__ == "__main__":
    result = audit()
    save(REPORT / "short-answers.json", result)
    print(result)
