"""Real MiniLM encoder adaptation. GPU-only, frozen bottom four blocks."""

import random
import time
import torch
from torch.nn import functional as F
from safetensors.torch import save_file, load_file
from tokenizers import Tokenizer
from transformers import BertModel
import numpy as np
from evaluation.phase2 import timed, peak
from evaluation.phase3 import read, save, digest, workload
from . import ROOT, publish
from .panel import panels, score
from .common import delta, false_negatives


def main():
    assert torch.cuda.is_available()
    seed = 43
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    tok = Tokenizer.from_file(str(ROOT / "mini" / "tokenizer.json"))
    tok.enable_truncation(max_length=128)
    tok.enable_padding()
    data = read(ROOT / "triples.json")
    from evaluation.phase3 import norm

    assert len(data["scifact"]) == 128 and len(data["nfcorpus"]) == 64
    questions = {norm(r["q"]) for group in data.values() for r in group}
    assert len(questions) == 192
    docs = {name: workload(name)[0] for name in data}
    report = dict(
        seed=seed,
        device=torch.cuda.get_device_name(0),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        config=dict(
            lr=2e-5,
            temperature=0.05,
            batch=8,
            epochs=2,
            limit=128,
            train_blocks=[4, 5],
            teacher="L2-int8-192",
            loss="masked MNR + optional 0.25 soft BCE on pair difference at T=2",
        ),
        arms={},
        panels={},
    )
    for name, rows, keys, texts, x in panels():
        assert questions.isdisjoint(norm(r["question"]) for r in rows)
        panel = read(ROOT / (name + "-pilot.json"))
        assert digest([keys, texts, rows]) == panel["signature"]
        panel.pop("ref")
        report["panels"][name] = panel
    for arm in ("base", "single", "mixed", "distill"):
        random.seed(seed)
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = BertModel.from_pretrained(
            ROOT / "mini", local_files_only=True, attn_implementation="eager"
        ).to("cuda")
        model.requires_grad_(False)
        params = {
            k: v.requires_grad_(True)
            for k, v in model.named_parameters()
            if k.startswith(("encoder.layer.4.", "encoder.layer.5."))
        }

        def encode(texts):
            batch = tok.encode_batch(texts)
            ids = torch.tensor([x.ids for x in batch], device="cuda")
            mask = torch.tensor([x.attention_mask for x in batch], device="cuda")
            values = model(input_ids=ids, attention_mask=mask).last_hidden_state
            return F.normalize((values * mask.unsqueeze(-1)).sum(1), dim=-1)

        records = (
            data["scifact"]
            if arm == "single"
            else data["scifact"][:64] + data["nfcorpus"]
        )
        if arm == "base":
            records = []
        signature = digest([report["config"], arm, records])
        root = ROOT / signature
        root.mkdir(exist_ok=True)
        curve = []
        seconds = 0
        size = 0
        torch.cuda.reset_peak_memory_stats()
        if records:
            opt = torch.optim.AdamW(params.values(), lr=2e-5)
            model.train()
            checkpoint = root / "done.json"
            weights = root / "blocks.safetensors"
            if checkpoint.exists():
                curve, seconds = read(checkpoint)
                model.load_state_dict(load_file(weights), strict=False)
            else:
                start = time.perf_counter()
                for ep in range(2):
                    order = random.sample(records, len(records))
                    for i in range(0, len(order), 8):
                        batch = order[i : i + 8]
                        opt.zero_grad(set_to_none=True)
                        q = encode([r["q"] for r in batch])
                        v = encode(
                            [docs[r["domain"]][r[k]] for k in ("p", "h") for r in batch]
                        )
                        scores = q @ v.T / 0.05
                        mask = torch.tensor(false_negatives(batch), device="cuda")
                        loss = F.cross_entropy(
                            scores.masked_fill(mask, -torch.inf),
                            torch.arange(len(batch), device="cuda"),
                        )
                        if arm == "distill":
                            margin = (
                                scores.diagonal() - scores[:, len(batch) :].diagonal()
                            )
                            target = torch.tensor(
                                [r["margin"] for r in batch], device="cuda"
                            )
                            loss = loss + 0.25 * F.binary_cross_entropy_with_logits(
                                margin / 2, (target / 2).sigmoid()
                            )
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(
                            params.values(), 1, error_if_nonfinite=True
                        )
                        opt.step()
                        curve.append(loss.item())
                    print(arm, ep, np.mean(curve[-16:]), flush=True)
                torch.cuda.synchronize()
                seconds = time.perf_counter() - start
                assert len(curve) == 32 and all(
                    p.grad is not None for p in params.values()
                )
                save_file(
                    {k: v.detach().cpu().contiguous() for k, v in params.items()},
                    weights,
                )
                save(checkpoint, [curve, seconds])
            size = weights.stat().st_size
        model.eval()
        out = report["arms"][arm] = dict(
            fingerprint=signature,
            n=len(records),
            curve=curve,
            train_seconds=seconds,
            trainable=sum(v.numel() for v in params.values()) if records else 0,
            adapter_bytes=size,
            model_bytes=sum(v.numel() * v.element_size() for v in model.parameters()),
            train_peak_allocated=torch.cuda.max_memory_allocated(),
            results={},
        )
        with torch.inference_mode():
            encode(["warm up"]).cpu()
            for name, rows, keys, texts, _ in panels():
                dest = root / (name + ".json")
                if not dest.exists():
                    x, ms = timed(
                        lambda: np.vstack(
                            [
                                encode(texts[i : i + 16]).cpu().numpy()
                                for i in range(0, len(keys), 16)
                            ]
                        )
                    )
                    q, qt = zip(
                        *(
                            timed(lambda: encode([r["question"]])[0].cpu().numpy())
                            for r in rows
                        )
                    )
                    result, per = score(
                        keys,
                        rows,
                        x,
                        np.vstack(q),
                        qt,
                        read(ROOT / (name + "-pilot.json"))["ref"],
                    )
                    if arm != "base":
                        result["vs_base"] = delta(
                            read(ROOT / ("base-" + name + ".json")), per
                        )
                    else:
                        save(ROOT / ("base-" + name + ".json"), per)
                    save(
                        dest,
                        result
                        | dict(
                            docs_s=len(keys) * 1000 / ms,
                            peak_bytes=peak(),
                            gpu_peak=torch.cuda.max_memory_allocated(),
                        ),
                    )
                out["results"][name] = read(dest)
                print(arm, name, out["results"][name]["quality"]["ndcg@10"], flush=True)
        if records:
            del opt
        del params
    publish("encoder", report)


if __name__ == "__main__":
    main()
