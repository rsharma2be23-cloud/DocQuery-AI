from enum import Enum
import re

from .config import debug_log


class Intent(Enum):
    NORMAL = "normal"
    FOLLOW_UP = "follow_up"
    COMPARISON = "comparison"
    SUMMARY = "summary"
    EXTRACT = "extract"
    INVENTORY = "inventory"


# Deterministic, rule-based intent detection. Fast and dependency-free —
# no LLM call is made just to classify intent, so the inventory shortcut
# in particular stays instant.
INVENTORY_PHRASES = (
    "what documents do you have",
    "what all documents do you have",
    "which documents have i uploaded",
    "what documents have i uploaded",
    "what files do you have",
    "which files have i uploaded",
    "what files are available",
    "which files are available",
)


def detect_intent(query: str) -> Intent:
    q = query.lower().strip()

    if any(p in q for p in INVENTORY_PHRASES):
        return Intent.INVENTORY

    # Summarization commands.
    if re.search(r"\bsummarize\b|\bsummary\b|\bsummarise\b", q):
        return Intent.SUMMARY

    # Structured extraction commands.
    if re.search(r"\bextract\b|\bexperiments?\b|\bdatasets?\b|\bmetrics\b", q):
        return Intent.EXTRACT

    # Multi-document comparison.
    if re.search(r"\bcompare\b|\bcomparison\b|\bdifferences?\b|\bvs\.?\b|\bversus\b", q):
        return Intent.COMPARISON

    # Follow-up: pronouns/references that likely point at prior turns.
    if re.search(r"\b(it|they|them|its|their|this|that|these|those|the (former|latter))\b", q):
        return Intent.FOLLOW_UP

    return Intent.NORMAL


if __name__ == "__main__":
    samples = [
        "What documents do you have?",
        "Summarize the methodology",
        "Extract the dataset details",
        "Compare the results of paper A and paper B",
        "What are its limitations?",
        "How does this work?",
    ]
    for s in samples:
        result = detect_intent(s)
        debug_log("INTENT", f"{s} => {result}")
        print(s, "=>", result)
