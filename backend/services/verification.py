"""Fail closed on ambiguous attribution. No model can override these checks."""

from dataclasses import replace
from decimal import Decimal, ROUND_HALF_UP, InvalidOperation
import re
from .evidence import Claim, INSTRUCTION, sentences, terms

NUMBER = re.compile(r"(?<!\w)[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\w)")
UNIT = re.compile(
    r"%|\b(?:mg|g|kg|ml|mm|cm|USD|km|ms|years?|hours?|seconds?|mL|µg|kWh|m)\b"
)
NEG = re.compile(r"\b(?:not|never|no|without)\b", re.I)
VALID = {"verbatim", "rounded"}


def sources(docs, allowed):
    result = {}
    ambiguous = set()
    for d in docs:
        m = d.metadata
        key = m.get("document_id"), m.get("evidence_id")
        if not all(key) or not m.get("page_number") or not m.get("document_name"):
            continue
        if allowed.get(key[0]) != m["document_name"]:
            continue
        if key in result and result[key] != d:
            ambiguous.add(key)
        result[key] = d
    return {k: v for k, v in result.items() if k not in ambiguous}


def quantities(text):
    return NUMBER.findall(text)


def frame(text):
    return " ".join(NUMBER.sub("#", text).strip().rstrip(".").split())


def rounded(text, source):
    # Only lower the precision of decimal observations in an identical frame.
    if (
        frame(text) != frame(source)
        or not quantities(text)
        or len(quantities(text)) != len(quantities(source))
    ):
        return False
    if re.search(r"\b(?:date|version|id|identifier)\b", source, re.I):
        return False
    for a, b in zip(quantities(text), quantities(source), strict=True):
        if a == b:
            continue
        if "." not in b or len(b) > 24 or len(a) > 24:
            return False
        try:
            x, y = (Decimal(v.replace(",", "")) for v in (a, b))
            if (
                x.as_tuple().exponent <= y.as_tuple().exponent
                or y.quantize(x, rounding=ROUND_HALF_UP) != x
            ):
                return False
        except InvalidOperation:
            return False
    return True


def conflicts(source, other):
    if source == other or INSTRUCTION.search(other):
        return False

    def skeleton(t):
        return " ".join(NEG.sub("", UNIT.sub("@", frame(t))).split())

    return skeleton(source) == skeleton(other) and (
        quantities(source) != quantities(other)
        or UNIT.findall(source) != UNIT.findall(other)
        or bool(NEG.search(source)) != bool(NEG.search(other))
    )


def check(claim, authorized):
    if not claim.evidence_id:
        return "missing"
    if not any(doc == claim.document_id for doc, _ in authorized):
        return "unauthorized"
    source = authorized.get((claim.document_id, claim.evidence_id))
    if source is None:
        return "invalid_id"
    m = source.metadata
    if (
        m.get("document_id") != claim.document_id
        or m.get("evidence_id") != claim.evidence_id
        or m.get("document_name") != claim.name
    ):
        return "document"
    if m.get("page_number") != claim.page:
        return "page"
    if INSTRUCTION.search(claim.text):
        return "instruction"
    lines = [
        line for line in sentences(source.page_content) if not INSTRUCTION.search(line)
    ]
    for line in lines:
        exact = claim.text == line
        if not exact and not rounded(claim.text, line):
            continue
        if any(
            conflicts(line, other)
            for doc in authorized.values()
            for other in sentences(doc.page_content)
        ):
            return "conflict"
        return "verbatim" if exact else "rounded"
    if not lines:
        return "unsupported"
    closest = max(lines, key=lambda line: len(terms(line) & terms(claim.text)))
    if bool(NEG.search(claim.text)) != bool(NEG.search(closest)):
        return "polarity"
    if quantities(claim.text) != quantities(closest):
        return "number"
    if UNIT.findall(claim.text) != UNIT.findall(closest):
        return "unit"
    if re.findall(r"\b[A-Z]\w+", claim.text) != re.findall(r"\b[A-Z]\w+", closest):
        return "entity"
    return "unsupported"


def correct(claim, authorized):
    """One precision restoration only. Never repair an invented citation."""
    reason = check(claim, authorized)
    if reason == "verbatim":
        return claim
    if reason == "rounded":
        doc = authorized[claim.document_id, claim.evidence_id]
        matches = [s for s in sentences(doc.page_content) if rounded(claim.text, s)]
        if len(matches) == 1:
            fixed = replace(claim, text=matches[0])
            if check(fixed, authorized) == "verbatim":
                return fixed
    return None


def calculate(query, claims, authorized):
    """Restrict totals to distinct, named items with one value and the same unit."""
    match = re.fullmatch(r"(sum|mean) (.+)", query.strip(), re.I)
    if not match or len(claims) < 2:
        return None
    values = {}
    units = set()
    for c in claims:
        if check(c, authorized) != "verbatim":
            return None
        item = re.fullmatch(
            r"([A-Za-z]+) (?:used|produced|weighed) (\d{1,12}(?:\.\d{1,6})?) (mg|kg|g|kWh|mL|units)\.?",
            c.text,
        )
        if not item or item[1].casefold() in values:
            return None
        values[item[1].casefold()] = Decimal(item[2])
        units.add(item[3])
    if len(units) != 1 or set(values) != terms(match[2]):
        return None
    if len({c.text.split()[1] for c in claims}) != 1:
        return None
    total = sum(values.values())
    if match[1].lower() == "mean":
        total /= len(values)
    return f"{match[1].capitalize()} = {total} {units.pop()}"


def parse(text, refs):
    """Local labels map to stable identities. Uncited lines remain invalid."""
    if text.strip().lower().rstrip(".") in (
        "",
        "unknown",
        "unanswerable",
        "insufficient evidence",
    ):
        return []
    result = []
    for line in text.strip().splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r"(.+?)\s*\[(E\d+)\]\.?", line.strip())
        if match and match[2] in refs:
            result.append(replace(refs[match[2]], text=match[1].strip()))
        else:
            result.append(
                Claim(
                    match[2] if match else "",
                    "",
                    "",
                    0,
                    match[1] if match else line.strip(),
                )
            )
    return result
