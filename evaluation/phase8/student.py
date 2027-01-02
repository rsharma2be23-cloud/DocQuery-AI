"""Query-only rank-8 LoRA on compact Granite with cached full-batch negatives."""

from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file
from evaluation.phase7.train import records, pairs, mask
from . import ROOT, DEV, cache, report, checksum, summary, read, OUT
from .protocol import dev
from .embeddings import Encoder, index


class Residual(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, 8, bias=False)
        self.up = nn.Linear(8, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x))


def run():
    path = ROOT / "bank.npz"
    model = Encoder("compact")
    data = pairs(*records())
    if not path.exists():
        x, _ = index(model, [r[k] for k in ("positive", "negative") for r in data])
        teacher = np.load(ROOT.parent / "7/train-embeddings.npz")["x"]
        teacher = teacher[[i for j in range(48) for i in (j, 96 + j)]]
        cache(path, x=x, teacher=teacher)
    panels = []
    for d in DEV[:2]:
        docs, rows = dev(d)
        train = {r["q"].casefold() for r in data}
        assert not any(r["question"].casefold() in train for r in rows)
        panels.append((d, docs, rows, index(model, list(docs.values()))[0]))
    with np.load(path) as z:
        bank = torch.tensor(z["x"], device="cuda")
        a = z["teacher"]
        teacher = torch.tensor(a[:, 0] @ np.vstack([a[:, 1], a[:, 2]]).T, device="cuda")
    invalid = torch.tensor(mask(data, True), device="cuda")
    n = len(data)
    labels = torch.arange(n, device="cuda")
    queries = [r["q"] for r in data]

    def embed(text):
        batch = model.tok(
            text, padding=True, truncation=True, max_length=512, return_tensors="pt"
        ).to("cuda")
        h = model.model(**batch).last_hidden_state[:, 0].float()
        return F.normalize(h, dim=1)

    model.model.float().requires_grad_(False)

    def encode(q):
        return torch.cat([embed(q[i : i + 12]).detach() for i in range(0, len(q), 12)])

    anchor = encode(queries)
    for layer in model.model.layers[-2:]:
        layer.attn.Wqkv = Residual(layer.attn.Wqkv).cuda()
    params = {k: v for k, v in model.model.named_parameters() if v.requires_grad}
    assert sum(p.numel() for p in params.values()) == 24576
    for seed in (43, 97):
        dest = ROOT / f"student-{seed}.pt"
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        for layer in model.model.layers[-2:]:
            layer.attn.Wqkv.down.reset_parameters()
            nn.init.zeros_(layer.attn.Wqkv.up.weight)
        opt = torch.optim.AdamW(params.values(), lr=0.001)
        history = []
        if dest.exists():
            state = torch.load(dest, weights_only=True)
            model.model.load_state_dict(state["model"], strict=False)
            opt.load_state_dict(state["opt"])
            history = state["history"]
            rng.bit_generator.state = state["rng"]
        for epoch in range(len(history), 4):
            start = perf_counter()
            losses = []
            for ids in np.split(rng.permutation(n), 8):
                opt.zero_grad()
                vec = embed([queries[i] for i in ids])
                sim = vec @ bank.T
                veto = invalid[ids].clone()
                if epoch == 0:
                    veto[:, n:] = True
                gold = labels[ids]
                other = teacher[ids] > teacher[ids, gold, None] - 0.01
                other.scatter_(1, gold[:, None], False)
                veto |= other
                # Refresh the competing list under the current query encoder.
                rivals = sim.masked_fill(veto, -10).topk(32).indices
                active = (
                    torch.zeros_like(veto)
                    .scatter_(1, rivals, True)
                    .scatter_(1, gold[:, None], True)
                )
                veto |= ~active
                logits = (sim * 35).masked_fill(veto, -1e5)
                soft = ((teacher[ids] * 35).masked_fill(veto, -1e5)).softmax(1)
                loss = (
                    0.55 * F.cross_entropy(logits, gold)
                    + 0.45
                    * F.kl_div(logits.log_softmax(1), soft, reduction="batchmean")
                    + 2 * (1 - (vec * anchor[ids]).sum(1)).mean()
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(params.values()), 1)
                opt.step()
                losses.append(float(loss.detach()))
            train_s = perf_counter() - start
            scores = {}
            for d, docs, rows, x in panels:
                t = perf_counter()
                v = encode([r["question"] for r in rows]).cpu().numpy()
                scores[d] = dict(
                    qps=len(v) / (perf_counter() - t),
                    metrics=summary(v @ x.T, docs, rows),
                )
            history.append(
                dict(loss=float(np.mean(losses)), train_s=train_s, validation=scores)
            )
            print(
                seed,
                epoch,
                history[-1]["loss"],
                [v["metrics"]["ndcg@10"] for v in scores.values()],
                flush=True,
            )
            temp = dest.with_suffix(".tmp")
            torch.save(
                dict(
                    history=history,
                    opt=opt.state_dict(),
                    model={k: v.detach() for k, v in params.items()},
                    rng=rng.bit_generator.state,
                ),
                temp,
            )
            temp.replace(dest)
        weights = dest.with_suffix(".safetensors")
        save_file({k: v.detach().cpu() for k, v in params.items()}, str(weights))
        report(
            f"D-{seed}",
            dict(
                seed=seed,
                history=history,
                trained=sum(p.numel() for p in params.values()),
                bytes=weights.stat().st_size,
                sha256=checksum(weights),
                peak_cuda=torch.cuda.max_memory_allocated(),
                model=model.revision,
            ),
        )


if __name__ == "__main__":
    run()
