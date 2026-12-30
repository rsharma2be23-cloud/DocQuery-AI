"""Passage-conditional comparison, with labels outside the prediction path."""

from time import perf_counter
from unittest.mock import patch
import numpy as np
import torch
from langchain_core.documents import Document
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from backend.services import evidence as ev
from backend.services.verification import sources, check
from evaluation.metrics import norm
from evaluation.phase4x import stats
from evaluation.repro import save, digest
from evaluation.phase5a import read
from . import ROOT, REPORT
from .span import splits, setup, tensor


def predict(q, text, tok, model):
    e = tok.encode(q, text)
    with torch.inference_mode():
        out = model(**tensor([e]))
        a, b = torch.stack([out.start_logits[0], out.end_logits[0]]).cpu().numpy()
    ids = np.flatnonzero(np.array(e.sequence_ids) == 1)
    i = ids[:, None]
    j = np.minimum(i + np.arange(24), ids[-1])
    scores = a[i] + b[j]
    row, col = np.unravel_index(scores.argmax(), scores.shape)
    span = text[e.offsets[ids[row]][0] : e.offsets[j[row, col]][1]]
    return float(scores.max() - a[0] - b[0]), span


def fixture(text):
    return Document(
        page_content=text,
        metadata=dict(
            document_id="p", evidence_id="p", document_name="Public.pdf", page_number=1
        ),
    )


def verified_sentence(q, doc, span):
    if not span.strip() or ev.INSTRUCTION.search(q):
        return ""
    for s in ev.sentences(doc.page_content):
        if span in s and ev.compatible_question(q, s):
            c = ev.Claim("p", "p", "Public.pdf", 1, s)
            if check(c, sources([doc], {"p": "Public.pdf"})) == "verbatim":
                return s
    return ""


def metrics(rows, name):
    y = np.array([r["negative"] for r in rows], bool)
    data = [r[name] for r in rows]
    accept = np.array([r["answered"] for r in data], bool)
    prob = np.array([r["p_null"] for r in data])
    correct = np.array([r["span_hit"] for r in data], bool)
    tp = int((y & ~accept).sum())
    precision = tp / max(1, int((~accept).sum()))
    recall = tp / int(y.sum())
    bins = np.minimum((prob * 10).astype(int), 9)
    return dict(
        n=len(y),
        false_accepts=int((y & accept).sum()),
        false_accept_rate=float(accept[y].mean()),
        false_reject_rate=float((~accept)[~y].mean()),
        coverage=float(accept[~y].mean()),
        abstain_precision=precision,
        abstain_recall=recall,
        abstain_f1=2 * precision * recall / max(1e-9, precision + recall),
        unsupported_per_question=float((accept & ~correct).mean()),
        unsupported_among_answers=float(
            (accept & ~correct).sum() / max(1, accept.sum())
        ),
        answerable_span_recall=float(correct[~y].mean()),
        correct_including_abstention=float((correct | (y & ~accept)).mean()),
        citation_verbatim_rate=sum(d["cited"] for d in data)
        / max(1, int(accept.sum())),
        citation_completeness=sum(d["cited"] and d["span_hit"] for d in data)
        / int((~y).sum()),
        auroc=float(roc_auc_score(y, prob)),
        auprc=float(average_precision_score(y, prob)),
        brier=float(((y - prob) ** 2).mean()),
        ece10=sum(abs(float((y[bins == k] - prob[bins == k]).sum())) for k in range(10))
        / len(y),
        ms=stats([r["ms"] for r in data]),
    )


def main():
    data = splits()
    tok, model = setup()
    state = torch.load(ROOT / "span.pt", map_location="cpu", weights_only=True)
    assert len(state["history"]) == 2 and state["manifest"] == digest(
        read(REPORT / "split.json")
    )
    model.load_state_dict(state["model"])
    model.eval()
    x = []
    y = []
    ok = []
    for q, text, _ in data["calibration"]:
        gap, span = predict(q["question"], text, tok, model)
        x.append([gap])
        y.append(q["is_impossible"])
        ok.append(bool(verified_sentence(q["question"], fixture(text), span)))
    lr = LogisticRegression().fit(x, y)
    p = lr.predict_proba(x)[:, 1]
    y = np.array(y, bool)
    trial = []
    for cut in np.arange(0.1, 1, 0.01):
        accept = (p < cut) & ok
        coverage = accept[~y].mean()
        if coverage >= 0.55:
            trial.append((float((accept != y).mean()), float(cut), float(coverage)))
    score, cut, cov = max(trial)
    calibration = dict(
        cut=cut,
        coverage=cov,
        accuracy=score,
        coef=float(lr.coef_[0, 0]),
        bias=float(lr.intercept_[0]),
    )
    save(REPORT / "calibration.json", calibration)
    rows = []
    ev.count("warmup")
    for q, text, _ in data["test"]:
        question = q["question"]
        d = fixture(text)
        allowed = {"p": "Public.pdf"}
        row = dict(id=q["id"], negative=q["is_impossible"])

        def record(name, answer, start, prob=None):
            ms = (perf_counter() - start) * 1000
            sentences = answer.split("\n[Public.pdf, page 1 · p]")
            hit = bool(answer) and any(
                f" {norm(a['text'])} " in f" {norm(s)} "
                for a in q["answers"]
                if norm(a["text"])
                for s in sentences
            )
            cited = (
                bool(answer)
                and answer.endswith("[Public.pdf, page 1 · p]")
                and all(s.strip() in text for s in sentences)
            )
            row[name] = dict(
                answered=bool(answer),
                span_hit=hit,
                cited=cited,
                ms=ms,
                p_null=float(prob if prob is not None else not answer),
            )

        def preview(name):
            start = perf_counter()
            answer = ev.preview(question, [d], allowed, {})
            record(name, "" if answer == ev.render([]) else answer, start)

        with patch.object(ev, "compatible_question", lambda *_: True):
            preview("baseline")
        preview("guard")
        start = perf_counter()
        gap, span = predict(question, text, tok, model)
        prob = lr.predict_proba([[gap]])[0, 1]
        s = verified_sentence(question, d, span) if prob < cut else ""
        record(
            "reader",
            ev.render([ev.Claim("p", "p", "Public.pdf", 1, s)]) if s else "",
            start,
            prob,
        )
        rows.append(row)
    arms = {name: metrics(rows, name) for name in ("baseline", "guard", "reader")}
    rng = np.random.default_rng(530)
    bootstrap = rng.integers(0, len(rows), (4000, len(rows)))
    for name in ("reader", "guard"):

        def loss(r, k):
            return int(r[k]["answered"] and not r[k]["span_hit"])

        changes = np.array([loss(r, name) - loss(r, "baseline") for r in rows])
        arms[name]["delta_unsupported_ci95"] = np.percentile(
            changes[bootstrap].mean(1), [2.5, 97.5]
        ).tolist()
    save(
        REPORT / "answerability.json",
        dict(arms=arms, rows=rows, calibration=calibration),
    )
    for key, a in arms.items():
        print(key, a)


if __name__ == "__main__":
    main()
