"""Small labeled paraphrase and identifier contrasts. Synthetic, separate from BEIR."""

import numpy as np
from backend.services.vector_store import get_embedding_model
from evaluation.phase2 import timed
from .models import Tokens, unit
from . import stats, publish

# Each prompt targets the same row's sentence. All other rows are distractors.
CASES = [
    ("Who paid for the project?", "The university financed the research."),
    ("Where were the instruments made?", "The devices were manufactured in Norway."),
    ("When did enrollment end?", "Recruitment closed on 2 July."),
    ("What kept the machine cool?", "A water loop dissipated heat from the motor."),
    (
        "Which material replaced iron?",
        "The second prototype substituted copper for steel and iron.",
    ),
    ("How did the team limit spending?", "The group cut costs by renting equipment."),
    ("Which trial used a 12 mg dose?", "Experiment K used a dose of 12 mg."),
    ("Which trial used a 12 kg load?", "Experiment L used a load of 12 kg."),
    ("What was the p95 delay of API-v2?", "API-v2 reported p95 latency of 19 ms."),
    ("What was the p99 delay of API-v2?", "API-v2 reported p99 latency of 41 ms."),
    ("Which sample had elevated IL-6?", "Sample A had elevated IL-6."),
    ("Which sample had elevated IL-8?", "Sample B had elevated IL-8."),
]


def main():
    result = {}
    for engine in ("mini", "gte"):
        if engine == "mini":
            model = get_embedding_model()
            encode = model.embed_documents
        else:
            gte = Tokens("gte", 512)

            def encode(texts):
                return unit(np.array([row.mean(0) for row in gte.encode(texts)]))

        x = np.array(encode([s for _, s in CASES]))
        runs = [timed(lambda: encode([q])[0]) for q, _ in CASES]
        orders = np.argsort(-(np.asarray([v for v, _ in runs]) @ x.T), kind="stable")
        ranks = [int(np.flatnonzero(row == i)[0] + 1) for i, row in enumerate(orders)]
        result[engine] = dict(
            ranks=ranks,
            ms=stats([t for _, t in runs]),
            paraphrase_hits=ranks[:6].count(1),
            technical_hits=ranks[6:].count(1),
        )
    publish("synthetic-embeddings", result)
    print(result)


if __name__ == "__main__":
    main()
