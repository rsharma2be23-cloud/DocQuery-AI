"""Bounded, opt-in correction for authorized evidence previews."""

from dataclasses import replace
from time import monotonic
import os
import re

from . import evidence, retrieval
from .search_options import SearchOptions
from .windows import count

MAX_SEARCHES = 4
MAX_HITS = 10
MAX_CONTEXT = 450
DEADLINE_SECONDS = 2
QUESTION = r"(?:who|what|which|when|where|how|does|did|is|was)\b"


def steps(query):
    """Split explicit questions. A dependent clause may use '{previous}'."""
    clauses = re.split(r";\s*|\s+and\s+(?=" + QUESTION + ")", query.strip(), flags=re.I)
    return tuple(part.strip() for part in clauses if part.strip())


def scoped(docs, allowed):
    return [
        d
        for d in docs
        if d.metadata.get("document_name") == allowed.get(d.metadata.get("document_id"))
        and d.metadata.get("document_id") in allowed
    ]


def resolve(query, docs, required, compare=False):
    claims = evidence.relevant_claims(query, docs, limit=3)
    ids = {c.document_id for c in claims}
    if set(required) - ids or (compare and len(ids) < 2):
        return []
    return claims


def compress(groups, budget=MAX_CONTEXT):
    """Select full verified sentences by rank and step. Keep every step represented."""
    from .verification import quantities, UNIT, NEG

    selected, covered = [], set()
    for rank in range(max(map(len, groups), default=0)):
        for step, group in enumerate(groups):
            if rank >= len(group):
                continue
            claim = group[rank]
            words = evidence.terms(claim.text)

            def signature(text):
                return quantities(text), UNIT.findall(text), NEG.findall(text)

            def proper(text):
                return set(re.findall(r"\b[A-Z][\w-]*\b", text))

            duplicate = next(
                (
                    old
                    for old in selected
                    if old.document_id == claim.document_id
                    and (
                        old.text == claim.text
                        or (
                            signature(old.text) == signature(claim.text)
                            and proper(old.text) == proper(claim.text)
                            and len(words & evidence.terms(old.text))
                            >= 0.9 * len(words | evidence.terms(old.text))
                        )
                    )
                ),
                None,
            )
            if duplicate:
                covered.add(step)
                continue
            cost = count(evidence.render([claim])) + 2
            if cost <= budget:
                selected.append(claim)
                covered.add(step)
                budget -= cost
    return selected if len(covered) == len(groups) else []


def context_budget():
    try:
        return max(
            1,
            min(MAX_CONTEXT, int(os.getenv("RAG_CORRECTIVE_TOKENS", str(MAX_CONTEXT)))),
        )
    except ValueError:
        return MAX_CONTEXT


def correct(query, base, allowed, required=(), *, compare=False, decision=None):
    deadline = monotonic() + DEADLINE_SECONDS
    clauses = steps(query)
    trace = dict(searches=[], steps=[], stop="initial")
    if (
        not 1 <= len(clauses) <= 3
        or len(query) > 1000
        or evidence.INSTRUCTION.search(query)
    ):
        return [], trace
    batches = [scoped(base, allowed)]
    seen = set()
    options = replace(
        SearchOptions.from_env(),
        dense_k=24,
        sparse_k=22,
        candidates=0,
        policy="",
        fusion="rrf",
        diversity=0.85,
    )

    def search(q, route, document_id=None):
        key = (" ".join(q.lower().split()), route, document_id)
        remaining = deadline - monotonic()
        if key in seen or len(seen) >= MAX_SEARCHES or remaining <= 0:
            return False
        seen.add(key)
        opts = replace(
            options,
            dense_k=0 if route == "lexical" else 24,
            sparse_k=0 if route == "semantic" else 22,
        )

        def request():
            if document_id:
                return retrieval.search_vector_db(q, k=3, document_id=document_id)
            return retrieval.hybrid_search_with_diagnostics(
                q, k=MAX_HITS, rerank=False, options=opts
            )[0]

        from .branches import submit_isolated
        from concurrent.futures import TimeoutError

        try:
            future = submit_isolated(request)
            found = future.result(timeout=max(0, deadline - monotonic()))
        except TimeoutError:
            future.cancel()
            trace["stop"] = "deadline"
            return False
        except Exception as exc:
            trace["searches"].append(
                {"query": q, "route": route, "error": type(exc).__name__}
            )
            return False
        batches.append(scoped(found, allowed))
        trace["searches"].append(
            {
                "query": q,
                "route": route,
                "hits": len(batches[-1]),
                "document": document_id,
            }
        )
        return True

    def fused():
        scores, docs = {}, {}
        for batch in batches:
            for rank, doc in enumerate(batch, 1):
                key = doc.metadata.get("evidence_id") or doc.metadata.get("chunk_id")
                if key:
                    identity = (doc.metadata.get("document_id"), key)
                    scores[identity] = scores.get(identity, 0) + 1 / (60 + rank)
                    docs.setdefault(identity, doc)
        return [docs[key] for key in sorted(scores, key=scores.get, reverse=True)]

    groups = []
    compare_step = compare and len(clauses) == 1
    for i, clause in enumerate(clauses):
        if "{previous}" in clause:
            if not groups:
                break
            # Only bind an explicit named value at the end of a verified fact.
            binding = re.search(
                r'\b(?:named|called)\s+[“"]?([A-Z][\w-]*(?: [A-Z][\w-]*){0,3})',
                groups[-1][0].text,
            )
            if not binding:
                break
            target = subquery = clause.replace("{previous}", binding[1])
            hop_docs = lambda: [
                doc
                for doc in fused()
                if binding[1].casefold() in doc.page_content.casefold()
            ]
        else:
            subquery = target = clause
            hop_docs = fused
        claims = resolve(
            target, hop_docs(), required if len(clauses) == 1 else (), compare_step
        )
        uncertain = i == 0 and decision in ("qualify", "abstain")
        if not claims or uncertain:
            present = {c.document_id for c in evidence.relevant_claims(target, fused())}
            for doc_id in required:
                if len(seen) >= MAX_SEARCHES or monotonic() >= deadline:
                    break
                if doc_id not in present:
                    search(subquery, "document", doc_id)
            compact = " ".join(sorted(evidence.terms(subquery)))
            for value, route in [
                (subquery, "hybrid"),
                (compact, "lexical"),
                (subquery, "semantic"),
            ]:
                if (
                    resolve(
                        target,
                        hop_docs(),
                        required if len(clauses) == 1 else (),
                        compare_step,
                    )
                    and not uncertain
                ):
                    break
                search(value, route)
                uncertain = False
            claims = resolve(
                target, hop_docs(), required if len(clauses) == 1 else (), compare_step
            )
        if not claims:
            break
        groups.append(claims)
        trace["steps"].append(
            dict(
                query=target,
                evidence=[c.evidence_id for c in claims],
                depends_on=[i] if "{previous}" in clause else [],
            )
        )
    if len(groups) != len(clauses) or set(required) - {
        c.document_id for g in groups for c in g
    }:
        if trace["stop"] != "deadline":
            trace["stop"] = "insufficient"
        return [], trace
    result = compress(groups, context_budget())
    # Recheck against all retrieved evidence, including conflicting later hits.
    from .verification import sources, check

    authorized = sources(fused(), allowed)
    if any(check(c, authorized) != "verbatim" for c in result):
        result = []
    trace["stop"] = "supported" if result else "insufficient"
    return result, trace
