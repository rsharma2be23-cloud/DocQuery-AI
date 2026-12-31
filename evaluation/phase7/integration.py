"""Real private PDF smoke. Publish checks only, no query or text."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from backend.quality import retrieve
from evaluation.phase6.demo import fixtures, QUESTION
from . import OUT, save


def main():
    result = {}
    with TemporaryDirectory() as root:
        sample = Path(root) / "inputs"
        fixtures(sample)
        files = sorted(sample.glob("*.pdf"))
        assert len(files) == 2
        for profile in ("balanced", "maximum"):
            start = perf_counter()
            rows = retrieve(files + [files[0]], QUESTION, profile, limit=10)
            first = rows[0]
            assert first["metadata"]["page_number"] == 2
            assert first["metadata"]["document_name"] == files[0].name
            assert "92" in first["text"]
            assert len({r["metadata"]["document_id"] for r in rows}) == 2
            assert len({r["metadata"]["chunk_id"] for r in rows}) == len(rows)
            result[profile] = dict(
                documents=2,
                duplicate_input=True,
                unique_hits=len(rows),
                correct_page=True,
                evidence_preserved=True,
                wall_s=perf_counter() - start,
            )
    save(OUT / "pdf-integration.json", result)
    print(result)


if __name__ == "__main__":
    main()
