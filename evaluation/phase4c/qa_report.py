"""Evaluate independently annotated references, grounding proxies and abstention."""

from decimal import Decimal, InvalidOperation
import json
from statistics import mean
from evaluation.metrics import generation
from evaluation.phase4y.judge import metrics, ratio
from evaluation.repro import save
from . import ROOT, REPORT, read
from .qa import file
from .metrics import paired


def numeric(answer, references):
    def parse(s):
        cleaned = s.strip().replace(",", "")
        percent = cleaned.endswith("%")
        value = Decimal(cleaned.removesuffix("%"))
        if not value.is_finite():
            raise InvalidOperation()
        return value, percent

    try:
        value, unit = parse(answer)
    except InvalidOperation:
        return False
    for r in references:
        try:
            ref, ref_unit = parse(r)
        except InvalidOperation:
            continue
        if unit == ref_unit and abs(value - ref) <= Decimal(".0001"):
            return True
    return False


def score(row, answer, citations, ms, verbatim, *, format_valid=True):
    gold = row["support"]
    refs = row["references"]
    positive = any(a.strip() for a in refs)
    result = generation(dict(answer=answer, references=refs))
    text_exact = bool(
        format_valid and result["exact_match"] and bool(answer) == positive
    )
    numeric_correct = numeric(answer, refs) if row["domain"] == "finqa" else None
    # Generic word normalization erases signs and percentage symbols.
    exact = format_valid and (
        text_exact if numeric_correct is None else numeric_correct
    )
    matched = sum(bool(set(citations) & set(g)) for g in gold) if answer else 0
    valid = sum(any(c in g for g in gold) for c in citations) if answer else 0
    complete = bool(answer and gold and matched == len(gold))
    return dict(
        id=row["id"],
        domain=row["domain"],
        ms=ms,
        em=exact,
        text_exact=text_exact,
        f1=result["token_f1"] if format_valid else 0.0,
        positive=positive,
        answered=bool(answer),
        abstained=format_valid and not answer,
        format_valid=format_valid,
        gold=len(gold),
        cited=len(citations) if answer else 0,
        matched=matched,
        valid=valid,
        complete=complete,
        supported=bool(exact and complete and valid == len(citations) and verbatim),
        numerical_correct=numeric_correct,
    )


def aggregate(rows):
    summary = metrics(rows)
    summary["text_normalized_em"] = mean(r["text_exact"] for r in rows)
    total_abstentions = sum(r["abstained"] for r in rows)
    negative = sum(not r["positive"] for r in rows)
    correct_abstentions = sum(r["abstained"] and not r["positive"] for r in rows)
    summary.update(
        schema_failures=sum(not r["format_valid"] for r in rows),
        valid_abstentions=total_abstentions,
        abstain_precision=ratio(correct_abstentions, total_abstentions),
        abstain_recall=ratio(correct_abstentions, negative),
        abstain_f1=ratio(2 * correct_abstentions, total_abstentions + negative),
    )
    cited = sum(r["cited"] for r in rows)
    summary["citation_precision"] = (
        sum(r["valid"] for r in rows) / cited if cited else None
    )
    answerable = [r for r in rows if r["positive"]]
    scores = [
        r["numerical_correct"] for r in rows if r["numerical_correct"] is not None
    ]
    summary["numerical_correctness"] = mean(scores) if scores else None
    summary["answerable_correctness_proxy"] = (
        mean(r["em"] or bool(r["numerical_correct"]) for r in answerable)
        if answerable
        else None
    )
    summary["human_entailment_review"] = None
    return summary


def valid_structure(result):
    try:
        value = json.loads(result["raw"])
        return (
            isinstance(value, dict)
            and set(value) == {"answer", "sources"}
            and isinstance(value["answer"], str)
            and isinstance(value["sources"], list)
            and len(value["sources"]) <= 2
            and all(key in ("E1", "E2") for key in value["sources"])
        )
    except (KeyError, TypeError, ValueError):
        return False


def report():
    rows = read(ROOT / "qa-inputs.json")
    values = {label: [] for label in ("generated", "oracle", "extraction", "fallback")}
    failures = []
    for row in rows:
        shared = read(file("qa-contexts", row))
        public = read(file("qa-retrieved", row))
        oracle = read(file("qa-oracle", row))
        extraction = score(
            row,
            *shared["extraction"],
            shared["retrieval_ms"] + shared["extract_ms"],
            True,
        )
        generated = score(
            row,
            public["answer"],
            public["cites"],
            public["ms"] + shared["retrieval_ms"],
            public["verified"],
            format_valid=valid_structure(public),
        )
        upper = score(
            row,
            oracle["answer"],
            oracle["cites"],
            oracle["ms"],
            oracle["verified"],
            format_valid=valid_structure(oracle),
        )
        use_generated = public["verified"] and generated["format_valid"]
        fallback = (generated if use_generated else extraction) | {
            "ms": generated["ms"] + (0.0 if use_generated else shared["extract_ms"]),
            "used_extraction": not use_generated,
        }
        for label, record in zip(
            values, (generated, upper, extraction, fallback), strict=True
        ):
            values[label].append(record)
        gold = row["support"]
        failures.append(
            dict(
                id=row["id"],
                domain=row["domain"],
                kind=row["case_type"],
                all_support_retrieved=bool(
                    gold and all(set(g) & set(shared["ranked"]) for g in gold)
                ),
                all_support_shown=bool(
                    gold and all(set(g) & set(public["shown"]) for g in gold)
                ),
                false_answer=generated["answered"] and not generated["positive"],
                raw_correct=generated["em"],
                oracle_correct=upper["em"],
                numeric_correct=generated["numerical_correct"],
                invalid_citation=any(x.startswith("invalid:") for x in public["cites"]),
                raw_generation_ms=public["ms"],
                raw_ttft_ms=public["ttft_ms"],
                raw_input_tokens=public["input_tokens"],
                raw_output_tokens=public["output_tokens"],
            )
        )
    summary = {
        k: dict(
            overall=aggregate(rs),
            domains={
                d: aggregate([r for r in rs if r["domain"] == d])
                for d in ("squad", "hotpot", "finqa")
            },
            rows=rs,
        )
        for k, rs in values.items()
    }
    comparisons = {
        label: paired(
            [r["em"] for r in values["generated"]], [r["em"] for r in values[label]]
        )
        for label in ("oracle", "extraction", "fallback")
    }
    save(
        REPORT / "qa.json",
        dict(
            arms=summary,
            paired_exact=comparisons,
            case_diagnostics=failures,
            decoder=read(ROOT / "qa-decoder.json"),
        ),
    )
    for k, value in summary.items():
        print(
            k,
            value["overall"]["em"],
            value["overall"]["coverage"],
            value["overall"]["citation_recall"],
        )


if __name__ == "__main__":
    report()
