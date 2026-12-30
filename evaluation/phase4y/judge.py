"""One short claim per question. Strict answer and article attribution proxy."""

from collections import Counter
import json
import re
from evaluation.phase3 import read, digest
from evaluation.phase4x import ROOT as X, stats
from evaluation.phase2 import timed
from .qa import prompt
from . import ROOT, publish


def normalize(s):
    return " ".join(re.findall(r"[\w]+(?:[.,]\d+)*%?", s.lower()))


def f1(a, b):
    x = normalize(a).split()
    y = normalize(b).split()
    if not x or not y:
        return float(x == y)
    return 2 * sum((Counter(x) & Counter(y)).values()) / (len(x) + len(y))


def extract(q, lines):
    # A deliberately limited field/value reader. Require subject and field.
    fields = []
    for key, line in lines.items():
        m = re.fullmatch(
            r"([\w -]+) audit\. The recorded ([\w -]+) was ([\d.,]+(?:%| [\w]+))\.",
            line,
        )
        if m and all(normalize(v) in normalize(q).split() for v in m.groups()[:2]):
            fields.append((m[3], [key]))
    return fields[0] if len(fields) == 1 else ("", [])


def parse(raw):
    try:
        obj = json.loads(raw)
        if isinstance(obj["answer"], str) and isinstance(obj["sources"], list):
            return obj["answer"].strip(), list(dict.fromkeys(obj["sources"]))
    except (TypeError, KeyError, ValueError):
        pass
    return "", []


def verify(q, lines, pred):
    answer, ids = pred
    if not answer or not ids or not set(ids) <= lines.keys():
        return "", []
    text = " ".join(lines[k] for k in ids)
    if any(" audit. The recorded " in t for t in lines.values()):
        v = extract(q, lines)
        if normalize(v[0]) != normalize(answer) or v[1] != ids:
            return "", []
    elif len(ids) < 2 or (
        normalize(answer) not in ("yes", "no")
        and (" " + normalize(answer) + " ") not in (" " + normalize(text) + " ")
    ):
        return "", []
    return pred


def assess(c, pred):
    a, ids = pred
    g = c["answer"]
    titles = {key: t for key, t in zip(c["lines"], c["titles"])}
    gold = set(c["gold"])
    cited = {titles.get(i, "?") for i in ids} if a else set()
    correct = normalize(a) == normalize(g) and bool(a) == bool(g)
    return dict(
        answered=bool(a),
        positive=bool(g),
        em=correct,
        f1=f1(a, g),
        gold=len(gold),
        cited=len(cited),
        matched=len(cited & gold),
        complete=bool(a and gold and gold <= cited),
        supported=bool(a and correct and cited == gold),
    )


def ratio(x, y):
    return x / y if y else None


def metrics(rows):
    n = len(rows)

    def total(k):
        return sum(r[k] for r in rows)

    p = total("positive")
    a = total("answered")
    hits = sum(r["em"] and r["answered"] for r in rows)
    abstain = total("em") - hits
    ca = sum(r["answered"] and r["positive"] for r in rows)
    return dict(
        n=n,
        answerable=p,
        answered=a,
        em=total("em") / n,
        answerable_em=ratio(hits, p),
        token_f1=total("f1") / n,
        coverage=ratio(ca, p),
        risk=ratio(a - hits, a),
        faithfulness_proxy=ratio(total("supported"), a),
        unsupported_proxy=ratio(a - total("supported"), a),
        hallucination_proxy=ratio(
            sum(r["answered"] and not r["positive"] for r in rows), n - p
        ),
        citation_precision=ratio(total("matched"), total("cited")),
        citation_recall=ratio(total("matched"), total("gold")),
        citation_completeness=ratio(total("complete"), ca),
        abstain_precision=ratio(abstain, n - a),
        abstain_recall=ratio(abstain, n - p),
        abstain_f1=ratio(2 * abstain, n - a + n - p),
        wall_ms=stats([r["ms"] for r in rows]),
    )


def run():
    cases = read(ROOT / "qa.json")
    result = {}
    for arm in ("oracle", "retrieved"):
        group = [c for c in cases if c["arm"] == arm]
        out = result[arm] = {}
        for size in ("large", "small"):
            model = next(
                ((X / "qwen") if size == "small" else ROOT / "large").glob("*.gguf")
            )
            rows = []
            for c in group:
                request = prompt(c["q"], c["lines"])
                rows.append(
                    read(
                        ROOT
                        / size
                        / ("answer-" + digest([model.name, request]) + ".json")
                    )
                )
            out[size] = read(ROOT / (size + "-startup.json")) | {
                k: stats([r[k] for r in rows if r[k] is not None])
                for k in ("ms", "ttft_ms", "tps", "input_tokens", "output_tokens")
            }
            out[size]["peak_bytes"] = max(r["peak_bytes"] for r in rows)
            out[size]["raw_fingerprint"] = digest([r["raw"] for r in rows])
            for mode in ["generated", "verified", "fallback"] + (
                ["extract"] if size == "large" else []
            ):
                scored = []
                for c, r in zip(group, rows):

                    def predict():
                        if mode == "extract":
                            return extract(c["q"], c["lines"])
                        pred = parse(r["raw"])
                        if mode == "generated":
                            return pred
                        checked = verify(c["q"], c["lines"], pred)
                        if mode == "fallback" and not checked[0]:
                            return extract(c["q"], c["lines"])
                        return checked

                    pred, ms = timed(predict)
                    scored.append(
                        assess(c, pred)
                        | dict(
                            domain=c["domain"],
                            ms=c["prep_ms"]
                            + ms
                            + (0 if mode == "extract" else r["ms"]),
                        )
                    )
                out[size][mode] = metrics(scored) | {
                    k: metrics([v for v in scored if v["domain"] == k])
                    for k in ("pdf", "hotpot")
                }
                print(
                    arm,
                    size,
                    mode,
                    *[out[size][mode][k] for k in ("em", "answered", "risk")],
                )
    publish(
        "qa",
        dict(
            signature=digest(
                [{k: v for k, v in c.items() if k != "prep_ms"} for c in cases]
            ),
            results=result,
        ),
    )


if __name__ == "__main__":
    run()
