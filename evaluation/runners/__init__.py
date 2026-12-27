from evaluation.metrics import retrieval, generation, aggregate, reliability


def score(rows):
    results = []
    for row in rows:
        result = {}
        if row.get("gold"):
            opts = {
                k: row[k]
                for k in (
                    "candidates",
                    "before",
                    "exact",
                    "docs",
                    "gold_docs",
                    "evidence",
                    "gold_evidence",
                    "contexts",
                )
                if k in row
            }
            result.update(retrieval(row["ranked"], row["gold"], **opts))
        if row.get("references"):
            result.update(generation(row))
        results.append(result)
    return {
        **aggregate(results),
        **reliability(rows),
        "rows": len(rows),
        "denominators": {
            k: sum(k in m for m in results) for k in sorted(set().union(*results))
        },
    }
