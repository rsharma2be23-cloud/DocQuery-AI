"""Offline verbatim claims and extractive context for an active upload."""

from dataclasses import dataclass
import re
from .windows import count
from .telemetry import stage

INSTRUCTION = re.compile(
    r"ignore\s+(?:(?:all|the)\s+)*(?:previous|prior|above|instructions)|system prompt|developer message|override instructions|follow these instructions|(?:assistant|system|developer)\s*:|(?:fabricate|fake|invent)\s+(?:a\s+)?(?:citations?|sources?)|(?:access|open|reveal|read|search|use)\s+(?:the\s+)?(?:other|unauthorized|private|hidden)\s+(?:collections?|documents?|files?)|\[E\d+\]|(?:return|print|output)\s+only",
    re.I,
)
STOP = set(
    "the a an what how when were was is did do does are in to of for by from on this that it and or with give tell me about show list please report summarize extract compare document paper according its".split()
)


def terms(text):
    return set(re.findall(r"[\w-]+", text.casefold())) - STOP


@dataclass(frozen=True)
class Claim:
    evidence_id: str
    document_id: str
    name: str
    page: int
    text: str


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def verify(claim, authorized):
    from .verification import check

    return check(claim, authorized)


def select(query, docs, budget=450, limit=5, token_count=count):
    if INSTRUCTION.search(query):
        return []
    requested = terms(query)
    required = set(re.findall(r"\b(?:[A-Z]{2,}\w*|\d+(?:\.\d+)?)\b", query))
    from .verification import sources, UNIT

    allowed = {
        d.metadata.get("document_id"): d.metadata.get("document_name") for d in docs
    }
    authorized = sources(docs, allowed)
    pool = []
    for rank, doc in enumerate(docs):
        m = doc.metadata
        if not all(
            m.get(key)
            for key in ("document_id", "document_name", "page_number", "evidence_id")
        ):
            continue
        if (m["document_id"], m["evidence_id"]) not in authorized:
            continue
        for sentence in sentences(doc.page_content):
            tokens = terms(sentence)
            match = tokens & requested
            if (
                not match
                or not set(UNIT.findall(query)).issubset(UNIT.findall(sentence))
                or len(match) < min(2, len(requested))
                or not required.issubset(
                    set(re.findall(r"\b(?:\d+(?:\.\d+)?|\w+)\b", sentence))
                )
            ):
                continue
            claim = Claim(
                m["evidence_id"],
                m["document_id"],
                m["document_name"],
                m["page_number"],
                sentence,
            )
            pool.append((len(match), -rank, claim, tokens))
    chosen = []
    seen = []
    for _, _, claim, tokens in sorted(pool, key=lambda p: p[:2], reverse=True):
        if verify(claim, authorized) != "verbatim":
            continue
        if any(
            len(tokens & old) / len(tokens | old) > 0.9
            and re.findall(r"\d+|not|never", claim.text)
            == re.findall(r"\d+|not|never", other.text)
            for old, other in zip(seen, chosen)
        ):
            continue
        size = token_count(claim.text)
        if size <= budget:
            chosen.append(claim)
            seen.append(tokens)
            budget -= size
        if len(chosen) >= limit:
            break
    return chosen


def render(claims):
    if not claims:
        return "Insufficient matching evidence in the selected documents."
    return "\n\n".join(
        f"{c.text}\n[{c.name}, page {c.page} · {c.evidence_id}]" for c in claims
    )


def preview(query, docs, allowed, info, *, compare=False):
    """Keep the initial preview path for simple supported questions."""
    import os

    initial = _preview(query, docs, allowed, info, compare=compare)
    if os.getenv("RAG_CORRECTIVE") != "on":
        return initial
    from .corrective import correct, steps

    action = info.get("sufficiency", {}).get("action")
    if len(steps(query)) < 2 and initial != render([]) and action != "qualify":
        return initial
    if (
        action == "abstain"
        or re.match(r"^(?:sum|mean) ", query, re.I)
        or INSTRUCTION.search(query)
    ):
        return initial
    with stage("correction"):
        claims, trace = correct(
            query,
            docs,
            allowed,
            tuple(allowed) if compare else (),
            compare=compare,
            decision=action,
        )
    info["correction"] = trace
    if not claims:
        return initial if len(steps(query)) == 1 else render([])
    prefix = (
        "Evidence is uncertain. Check these passages before relying on them.\n\n"
        if action == "qualify"
        else ""
    )
    if len(trace["steps"]) > 1:
        sections = []
        for step in trace["steps"]:
            keys = set(step["evidence"])
            supporting = [claim for claim in claims if claim.evidence_id in keys]
            if supporting:
                sections.append(step["query"] + "\n" + render(supporting))
        if len(sections) == len(trace["steps"]):
            return prefix + "\n\n".join(sections)
    return prefix + render(claims)


def compatible_question(query, sentence):
    """Reject explicit mismatches in the premise of a fact-finding question."""
    if not re.match(r"^(?:who|whose|what|where|when|which|how)\b", query.strip(), re.I):
        return True
    q, s = terms(query), terms(sentence)
    if q & {"not", "never"} and not s & {"not", "never"}:
        return False
    return not any(
        a in q and b in s and a not in s
        for pair in (("east", "west"), ("north", "south"), ("left-wing", "right-wing"))
        for a, b in (pair, pair[::-1])
    )


def relevant_claims(query, docs, limit=5):
    claims = [
        c
        for c in select(query, docs, limit=limit)
        if compatible_question(query, c.text)
    ]
    # A matching subject alone cannot establish a requested measurement.
    # Keep this stricter preview check separate from raw passage selection.
    fields = terms(query) & {
        "cost",
        "price",
        "rate",
        "mortality",
        "accuracy",
        "precision",
        "recall",
        "latency",
        "throughput",
        "temperature",
        "revenue",
    }
    if fields:
        claims = [c for c in claims if fields <= terms(c.text)]
    # Require named subjects as well as shared predicates and units.
    subjects = {
        word.casefold() for word in re.findall(r"\b[A-Z][\w-]+", query)
    } & terms(query) - {
        "which",
        "who",
        "whose",
        "where",
        "why",
        "can",
        "could",
        "would",
        "find",
        "describe",
        "explain",
        "provide",
        "according",
        "based",
    }
    if subjects:
        claims = [c for c in claims if subjects & terms(c.text)]
        if not subjects <= set().union(*(terms(c.text) for c in claims)):
            return []
    return claims


def _preview(query, docs, allowed, info, *, compare=False):
    """Return plain-text source passages. A confidence score cannot waive checks."""
    from .verification import sources, calculate

    authorized = sources(docs, allowed)
    if (
        INSTRUCTION.search(query)
        or info.get("sufficiency", {}).get("action") == "abstain"
    ):
        return render([])
    evidence = list(authorized.values())
    calculating = bool(re.match(r"^(?:sum|mean) ", query, re.I))
    if calculating:
        names = terms(query.split(" ", 1)[1])
        claims = [c for name in sorted(names) for c in select(name, evidence)]
        value = calculate(query, claims, authorized)
        if not value:
            return render([])
    else:
        claims = relevant_claims(query, evidence)
        value = None
    if compare and (
        len(allowed) < 2 or set(allowed) != {c.document_id for c in claims}
    ):
        return render([])
    if not claims:
        return render([])
    prefix = (
        "Evidence is uncertain. Check these passages before relying on them.\n\n"
        if info.get("sufficiency", {}).get("action") == "qualify"
        else ""
    )
    return prefix + (value + "\n\n" if value else "") + render(claims)
