"""Adapt a retrieval projection and a separate pairwise cross encoder. Training data only."""

from time import perf_counter
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file
from . import ROOT, OUT, digest, read, save, checksum
from .data import DEV, archive, dataset
from .dense import Dense, index
from .candidates import report, resources, ranks


def records():
    sci, fi = [read(ROOT / f"mine-{n}.json") for n in ("scifact", "fiqa")]
    assert digest(sci + fi) == read(OUT / "mining.json")["fingerprint"]
    for name, rows in (("scifact", sci), ("fiqa", fi)):
        docs = archive(name, "train")[0]
        for r in rows:
            r.update(positive=docs[r["p"]], negative=docs[r["h"]])
    return sci, fi


def mask(batch, hard):
    cols = [
        (r["domain"], r[k]) for k in (("p", "h") if hard else ("p",)) for r in batch
    ]
    return [
        [
            i != j and r["domain"] == d and k in r["gold"]
            for j, (d, k) in enumerate(cols)
        ]
        for i, r in enumerate(batch)
    ]


def pairs(sci, fi):
    return [item for pair in zip(sci, fi) for item in pair]


def finish(model, initial, name, config, curve, start):
    state = {
        k: v.detach().contiguous().cpu()
        for k, v in model.named_parameters()
        if v.requires_grad
    }
    changed = sum(int((v != initial[k]).sum()) for k, v in state.items())
    assert changed and np.isfinite(curve).all()
    dest = ROOT / f"train-{name}.safetensors"
    save_file(state, str(dest))
    save(
        OUT / f"train-{name}.json",
        dict(
            config=config,
            loss=curve,
            train_s=perf_counter() - start,
            trained=sum(v.numel() for v in state.values()),
            changed=changed,
            sha256=checksum(dest),
            **resources(),
        ),
    )


class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.Linear(768, 32, bias=False)
        self.up = nn.Linear(32, 768, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return F.normalize(x + self.up(F.gelu(self.down(x))), dim=1)


def embed():
    sci, fi = records()
    model = Dense("granite")

    def encode(texts):
        return np.vstack(
            [model.encode(texts[i : i + 12]) for i in range(0, len(texts), 12)]
        )

    path = ROOT / "train-embeddings.npz"
    if not path.exists():
        np.savez(
            path,
            x=np.stack(
                [
                    encode([r[k] for r in sci + fi])
                    for k in ("q", "positive", "negative")
                ],
                1,
            ),
        )
    x = torch.from_numpy(np.load(path)["x"]).cuda()
    for i, r in enumerate(sci + fi):
        r["i"] = i
    panels = {}
    for d in DEV:
        docs, rows = dataset(d)
        matrix, seconds = index(model, list(docs.values()))
        panels[d] = (
            np.asarray(list(docs)),
            rows[:64],
            torch.from_numpy(matrix).cuda(),
            torch.from_numpy(encode([r["question"] for r in rows[:64]])).cuda(),
        )
    for arm in ("single", "mixed", "hard", "distill"):
        rng = np.random.default_rng(43)
        torch.manual_seed(43)
        data = sci if arm == "single" else pairs(sci, fi)
        net = Adapter().cuda()
        before = {k: v.detach().cpu().clone() for k, v in net.named_parameters()}
        opt = torch.optim.AdamW(net.parameters(), lr=0.001)
        curve = []
        start = perf_counter()
        for epoch in range(4):
            order = rng.permutation(len(data))
            for i in range(0, len(order), 16):
                b = [data[j] for j in order[i : i + 16]]
                v = x[[r["i"] for r in b]]
                q, p, h = [net(v[:, k]) for k in range(3)]
                hard = arm in ("hard", "distill")
                logits = q @ (torch.cat([p, h]) if hard else p).T / 0.03
                logits = logits.masked_fill(
                    torch.tensor(mask(b, hard), device="cuda"), -1e4
                )
                loss = F.cross_entropy(logits, torch.arange(len(b), device="cuda"))
                if arm == "distill":
                    teacher = torch.tensor(
                        [r["margin"] for r in b], device="cuda"
                    ).clamp(max=10)
                    loss = loss + 0.2 * F.smooth_l1_loss(
                        (q * (p - h)).sum(1) / 0.03, teacher / 2
                    )
                opt.zero_grad()
                loss.backward()
                opt.step()
                curve.append(float(loss.detach()))
        finish(
            net,
            before,
            arm,
            dict(
                seed=43,
                encoder=model.revision,
                rank=32,
                batch=16,
                lr=0.001,
                epochs=4,
                temperature=0.03,
                examples=len(data),
                precision="FP32 adapter on frozen FP16 features",
            ),
            curve,
            start,
        )
        with torch.no_grad():
            for d, (keys, rows, m, q) in panels.items():
                t = perf_counter()
                doc = net(m)
                torch.cuda.synchronize()
                setup = perf_counter() - t
                orders = []
                times = []
                for query in q:
                    t = perf_counter()
                    scores = (doc @ net(query[None])[0]).cpu().numpy()
                    orders.append(keys[ranks(scores)])
                    times.append(1000 * (perf_counter() - t))
                report(
                    OUT / f"E-{d}-{arm}.json",
                    rows,
                    orders,
                    times,
                    cost="cached vectors, projection and search",
                    build_s=setup,
                    bytes=m.numel() * 4,
                    **resources(),
                )


def rerank():
    from transformers import BertForSequenceClassification, AutoTokenizer

    sci, fi = records()
    data = pairs(sci, fi)
    rev = "777b2f369bc1c2f850df8bd367ed1654bda4497b"
    repo = "cross-encoder/ms-marco-MiniLM-L4-v2"
    tok = AutoTokenizer.from_pretrained(repo, revision=rev, local_files_only=True)
    net = BertForSequenceClassification.from_pretrained(
        repo, revision=rev, use_safetensors=True, local_files_only=True
    ).cuda()
    net.train()
    torch.manual_seed(43)
    for k, v in net.named_parameters():
        v.requires_grad_(
            k.startswith(("bert.encoder.layer.3.", "classifier.", "bert.pooler."))
        )
    before = {
        k: v.detach().cpu().clone()
        for k, v in net.named_parameters()
        if v.requires_grad
    }
    opt = torch.optim.AdamW([v for v in net.parameters() if v.requires_grad], lr=1e-5)

    def predict(rows, limit):
        return net(
            **tok(
                rows,
                padding=True,
                truncation=True,
                max_length=limit,
                return_tensors="pt",
            ).to("cuda")
        ).logits.flatten()

    curve = []
    start = perf_counter()
    rng = np.random.default_rng(43)
    for epoch in range(2):
        order = rng.permutation(len(data))
        for i in range(0, len(order), 6):
            batch = [data[j] for j in order[i : i + 6]]
            raw = predict(
                [(r["q"], r[k]) for r in batch for k in ("positive", "negative")], 256
            ).view(-1, 2)
            diff = raw[:, 0] - raw[:, 1]
            loss = F.softplus(-diff).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
            opt.step()
            curve.append(float(loss.detach()))
    finish(
        net,
        before,
        "ranknet",
        dict(
            revision=rev,
            loss="pairwise logistic",
            seed=43,
            epochs=2,
            batch=6,
            lr=1e-5,
            limit=256,
            examples=len(data),
            precision="FP32",
        ),
        curve,
        start,
    )
    net.eval().half()
    with torch.no_grad():
        for d in DEV:
            docs, rows = dataset(d)
            keys = np.asarray(list(docs))
            pool = np.load(ROOT / f"C-{d}-granite-L4-cuda-50-64.npz")["idx"]
            orders = []
            times = []
            scores = []
            for r, ids in zip(rows, pool):
                t = perf_counter()
                pos = sorted(range(len(ids)), key=lambda j: len(docs[keys[ids[j]]]))
                s = np.empty(len(ids))
                for i in range(0, len(pos), 20):
                    chunk = pos[i : i + 20]
                    s[chunk] = (
                        predict(
                            [(r["question"], docs[keys[ids[j]]]) for j in chunk], 512
                        )
                        .float()
                        .cpu()
                        .numpy()
                    )
                assert np.isfinite(s).all()
                scores.append(s)
                orders.append(keys[ids[ranks(s)]])
                times.append(1000 * (perf_counter() - t))
            np.savez(ROOT / f"ranknet-{d}.npz", scores=scores)
            report(
                OUT / f"E-{d}-ranknet.json",
                rows[:64],
                orders,
                times,
                cost="FP16 reranking only",
                **resources(),
            )


if __name__ == "__main__":
    for stage in sys.argv[1:]:
        {"embed": embed, "rerank": rerank}[stage]()
