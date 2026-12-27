"""Offline verbatim claims and extractive context for an active upload."""

from dataclasses import dataclass
import re
from .windows import count

INSTRUCTION = re.compile(
    r"ignore (?:all |the )?(?:previous|prior|above)|system prompt|developer message|override instructions|follow these instructions|^assistant:",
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
    source = authorized.get((claim.document_id, claim.evidence_id))
    if (
        not source
        or source.metadata.get("document_name") != claim.name
        or source.metadata.get("page_number") != claim.page
    ):
        return "unauthorized"
    if INSTRUCTION.search(claim.text):
        return "instruction"
    if claim.text in sentences(source.page_content):
        return "verbatim"
    for pattern, reason in [
        (r"\b(?:no|not|never|without)\b", "polarity"),
        (r"[-+]?\d+(?:[.,]\d+)*", "number"),
        (r"%|\b(?:mg|kg|ml|mm|cm|USD|km|years?)\b", "unit"),
        (r"\b[A-Z]\w+", "entity"),
    ]:
        if not set(re.findall(pattern, claim.text)) <= set(
            re.findall(pattern, source.page_content)
        ):
            return reason
    return "unsupported"


def select(query, docs, budget=450, limit=5, token_count=count):
    requested = terms(query)
    required = set(re.findall(r"\b(?:[A-Z]{2,}\w*|\d+(?:\.\d+)?)\b", query))
    authorized = {}
    pool = []
    for rank, doc in enumerate(docs):
        m = doc.metadata
        if not all(
            m.get(key)
            for key in ("document_id", "document_name", "page_number", "evidence_id")
        ):
            continue
        authorized[m["document_id"], m["evidence_id"]] = doc
        for sentence in sentences(doc.page_content):
            tokens = terms(sentence)
            match = tokens & requested
            if (
                not match
                or len(match) < min(2, len(requested))
                or not required.issubset(set(re.findall(r"\b[\w.]+\b", sentence)))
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
