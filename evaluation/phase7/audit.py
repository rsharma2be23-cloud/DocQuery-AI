"""After freeze only. Report overlap without censoring queries."""

from evaluation.metrics import norm
from evaluation.phase4c.data import load, ARCHIVES
from . import ROOT, OUT, read, save, key
from .data import dataset, TEST, DEV, archive


def run():
    training = read(ROOT / "mine-scifact.json") + read(ROOT / "mine-fiqa.json")
    train_q = {key(norm(r["q"])) for r in training}
    train_d = set()
    for name in ("scifact", "fiqa"):
        docs = archive(name, "train")[0]
        train_d.update(
            key(norm(docs[r[k]]))
            for r in training
            if r["domain"] == name
            for k in ("p", "h")
        )
    prior = {key(norm(r["question"])) for d in DEV for r in dataset(d)[1]}
    historical = set()
    prior_docs = set()
    for d in ARCHIVES:
        docs, rows, _ = load(d)
        historical.update(key(norm(r["question"])) for r in rows)
        prior_docs.update(key(norm(t)) for t in docs.values())
    report = {}
    for d in TEST:
        docs, rows = dataset(d)
        q = {key(norm(r["question"])) for r in rows}
        articles = {key(norm(t)) for t in docs.values()}
        report[d] = dict(
            train_query=len(q & train_q),
            dev_cal_query=len(q & prior),
            historical_query=len(q & historical),
            train_document=len(articles & train_d),
            historical_document=len(articles & prior_docs),
            self_ids=sum(r["id"] in docs for r in rows),
            query_in_corpus=len(q & articles),
            self_removed={
                a: sum(r["self_removed"] for r in read(OUT / f"G-{d}-{a}.json")["rows"])
                for a in ("cpu", "fast", "balanced", "maximum", "bare")
            },
        )
    save(OUT / "audit.json", report)
    print(report)


if __name__ == "__main__":
    run()
