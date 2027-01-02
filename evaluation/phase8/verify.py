"""Passage-conditional extraction. No evidence text is published."""

from time import perf_counter
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from evaluation.phase5b.answerability import fixture, verified_sentence
from evaluation.phase5b.span import splits
from evaluation.metrics import norm
from backend.services import evidence as ev
from . import ROOT, OUT, read, report, latency, key, compact


def reader():
    from transformers import AutoTokenizer, AutoModelForQuestionAnswering

    path = ROOT / "reader"
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForQuestionAnswering.from_pretrained(
        path, local_files_only=True, use_safetensors=True
    ).eval()
    return tok, model


def infer(tok, model, q, ctx):
    import torch

    start = perf_counter()
    doc = fixture(ctx)
    ans = ev.preview(q, [doc], {"p": "Public.pdf"}, {})
    guard = (
        []
        if ans == ev.render([])
        else [v.split("\n[Public.pdf, page 1")[0] for v in ans.split("\n\n")]
    )
    mid = perf_counter()
    x = tok(
        q,
        ctx,
        truncation="only_second",
        max_length=512,
        return_offsets_mapping=True,
        return_tensors="pt",
    )
    offsets = x.pop("offset_mapping")[0].numpy()
    with torch.inference_mode():
        out = model(**x)
    a, b = out.start_logits.numpy()[0], out.end_logits.numpy()[0]
    ids = np.flatnonzero(np.array(x.sequence_ids()) == 1)
    i = ids[:, None]
    j = np.minimum(i + np.arange(30), ids[-1])
    scores = a[i] + b[j]
    u, v = np.unravel_index(scores.argmax(), scores.shape)
    span = ctx[offsets[ids[u], 0] : offsets[j[u, v], 1]].strip()
    gap = float(scores.max() - a[0] - b[0])
    sentence = verified_sentence(q, doc, span)
    return dict(
        guard=guard,
        gap=gap,
        span=span,
        sentence=sentence,
        guard_ms=1000 * (mid - start),
        reader_ms=1000 * (perf_counter() - mid),
    )


def rows(items, name):
    tok, model = reader()
    results = []
    for qa, ctx, title in items:
        q = qa["question"]
        path = ROOT / name / (key(qa["id"]) + ".json")
        if not path.exists():
            compact(path, infer(tok, model, q, ctx))
        r = read(path)
        refs = [norm(a["text"]) for a in qa["answers"] if norm(a["text"])]

        def hit(s):
            return any(" " + a + " " in " " + norm(s) + " " for a in refs)

        r.update(
            id=qa["id"],
            null=qa["is_impossible"],
            article=key(title),
            reader_hit=hit(r["sentence"]),
            guard_hit=any(map(hit, r["guard"])),
            exact=norm(r["span"]) in refs,
            guard_copy=all(t in ctx for t in r["guard"]),
            reader_copy=r["sentence"] in ctx,
        )
        results.append(r)
    return results


def metrics(y, p, ok, correct, copied, ms):
    rejected = ~ok
    good = ok & correct
    bins = np.minimum((10 * p).astype(int), 9)
    return dict(
        n=len(y),
        negative=int(y.sum()),
        accepted=int(ok.sum()),
        false_accept=int(ok[y].sum()),
        far=float(ok[y].mean()),
        frr=float(rejected[~y].mean()),
        coverage=float(ok[~y].mean()),
        abstention_f1=float(f1_score(y, rejected)),
        correct_with_abstention=float((good | (y & rejected)).mean()),
        answerable_reference_recall=float(good[~y].mean()),
        reference_precision=float(good.sum() / max(1, ok.sum())),
        unsupported_proxy=float((ok & ~correct).sum() / max(1, ok.sum())),
        verbatim=float((ok & copied).sum() / max(1, ok.sum())),
        citation_precision=float((good & copied).sum() / max(1, ok.sum())),
        citation_recall=float((good & copied).sum() / (~y).sum()),
        auroc=float(roc_auc_score(y, p)),
        auprc=float(average_precision_score(y, p)),
        brier=float(((y - p) ** 2).mean()),
        ece=sum(float(abs((y[bins == i] - p[bins == i]).sum())) for i in range(10))
        / len(y),
        ms=latency(ms),
    )


def score(data, cfg):
    def field(k):
        return np.array([r[k] for r in data])

    y = field("null")
    g = np.array([bool(r["guard"]) for r in data])
    valid = np.array([bool(r["sentence"]) for r in data])
    p = 1 / (1 + np.exp(-np.clip(cfg["bias"] + field("gap") * cfg["coef"], -60, 60)))
    res = {
        "guard": metrics(
            y,
            (~g).astype(float),
            g,
            field("guard_hit"),
            field("guard_copy"),
            field("guard_ms").tolist(),
        )
    }
    curve = []
    for cut in list(np.linspace(0.01, 0.99, 99)) + [cfg["cut"]]:
        ok = (p < cut) & valid
        curve.append(
            dict(
                cut=float(cut),
                far=float(ok[y].mean()),
                coverage=float(ok[~y].mean()),
                answered=float(ok.mean()),
                risk=float((ok & ~field("reader_hit")).sum() / max(1, ok.sum())),
            )
        )
    res.update(
        reader=metrics(
            y,
            p,
            ok,
            field("reader_hit"),
            field("reader_copy"),
            field("reader_ms").tolist(),
        ),
        accepted_span_em=float((ok & field("exact")).sum() / max(1, ok.sum())),
        curve=curve,
        matched_descriptive=min(
            curve, key=lambda r: abs(r["coverage"] - res["guard"]["coverage"])
        ),
    )
    return res, y, g, ok, p


def main():
    data = rows(splits()["calibration"], "cal")
    select = [r for r in data if int(r["article"], 16) % 2 == 0]
    check = [r for r in data if r not in select]
    lr = LogisticRegression().fit(
        [[r["gap"]] for r in select], [r["null"] for r in select]
    )
    cfg = dict(coef=float(lr.coef_[0, 0]), bias=float(lr.intercept_[0]), cut=0.5)
    base = score(check, cfg)[0]
    eligible = [
        r
        for r in base["curve"]
        if r["coverage"] >= max(0.75, base["guard"]["coverage"] + 0.03)
    ]
    cfg["cut"] = (
        min(eligible, key=lambda r: (r["far"] + 1 - r["coverage"], r["far"]))["cut"]
        if eligible
        else 0.99
    )
    res = score(check, cfg)[0]
    report("H", dict(fit=len(select), calibration=len(check), cfg=cfg, metrics=res))
    print(
        cfg, res["guard"]["coverage"], res["reader"]["coverage"], res["reader"]["far"]
    )


if __name__ == "__main__":
    main()
