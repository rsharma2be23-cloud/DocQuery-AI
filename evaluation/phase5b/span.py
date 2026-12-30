"""Train a local span-vs-null challenger. No access to any Phase 4C labels."""

import hashlib
import random
import time
import torch
from tokenizers import Tokenizer
from transformers import BertForQuestionAnswering
from evaluation.repro import digest, save
from evaluation.phase5a import read
from evaluation.metrics import norm
from . import ROOT, REPORT

REV = "777b2f369bc1c2f850df8bd367ed1654bda4497b"
MODEL = "cross-encoder/ms-marco-MiniLM-L4-v2"
SEED = 530


def splits():
    path = ROOT.parent / "4c/squad-train.json"
    with path.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    pilot = read(REPORT.parent / "phase5a/public-safety.json")
    assert sha == pilot["source_sha256"]
    used = {r["id"] for r in pilot["cases"]}
    data = read(path)["data"]
    skipped = {
        t["title"]
        for t in data
        if any(q["id"] in used for p in t["paragraphs"] for q in p["qas"])
    }
    seen = set()
    groups = {name: [[], []] for name in ("train", "calibration", "test")}
    for t in data:
        if t["title"] in skipped:
            continue
        bucket = int(digest(t["title"]), 16) % 10
        name = "train" if bucket < 7 else "calibration" if bucket == 7 else "test"
        for p in t["paragraphs"]:
            for q in p["qas"]:
                key = norm(q["question"])
                if key in seen:
                    continue
                seen.add(key)
                groups[name][int(q["is_impossible"])].append(
                    (q, p["context"], t["title"])
                )
    result = {}
    manifest = {
        "source_sha256": sha,
        "excluded_articles": len(skipped),
        "revision": REV,
        "seed": SEED,
    }
    for (name, buckets), n in zip(groups.items(), (6000, 500, 300), strict=True):
        rows = []
        for b in buckets:
            assert len(b) >= n
            rows.extend(sorted(b, key=lambda r: digest(r[0]["id"]))[:n])
        random.Random(SEED).shuffle(rows)
        result[name] = rows
        manifest[name] = dict(
            n=len(rows),
            articles=len({r[2] for r in rows}),
            ids=digest([r[0]["id"] for r in rows]),
        )
    assert len({digest(r[1]) for rows in result.values() for r in rows}) == sum(
        len({digest(r[1]) for r in rows}) for rows in result.values()
    )
    path = REPORT / "split.json"
    if path.exists():
        assert read(path) == manifest
    else:
        save(path, manifest)
    return result


def setup():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    tok = Tokenizer.from_file(str(ROOT.parent / "phase2/L4/tokenizer.json"))
    tok.no_padding()
    tok.enable_truncation(max_length=256, strategy="only_second")
    model = BertForQuestionAnswering.from_pretrained(
        MODEL, revision=REV, local_files_only=True, use_safetensors=True, num_labels=2
    ).cuda()
    return tok, model


def tensor(rows):
    width = max(len(e.ids) for e in rows)
    return {
        key: torch.tensor(
            [getattr(e, attr) + [0] * (width - len(e.ids)) for e in rows], device="cuda"
        )
        for key, attr in zip(
            ("input_ids", "attention_mask", "token_type_ids"),
            ("ids", "attention_mask", "type_ids"),
        )
    }


def train():
    rows = splits()["train"]
    tok, model = setup()
    encoded = []
    for q, text, _ in rows:
        e = tok.encode(q["question"], text)
        a = b = 0
        if q["answers"]:
            ref = q["answers"][0]
            a = e.char_to_token(ref["answer_start"], 1)
            b = e.char_to_token(ref["answer_start"] + len(ref["text"]) - 1, 1)
            if a is None or b is None:
                continue
        encoded.append((e, a, b))
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=4e-5)
    scaler = torch.amp.GradScaler("cuda")
    ROOT.mkdir(exist_ok=True)
    path = ROOT / "span.pt"
    history = []
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        assert state["manifest"] == digest(read(REPORT / "split.json"))
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        history = state["history"]
    for epoch in range(len(history), 2):
        torch.manual_seed(SEED + epoch)
        order = random.Random(SEED + epoch).sample(encoded, len(encoded))
        start = time.perf_counter()
        losses = []
        for i in range(0, len(order), 16):
            batch, a, b = zip(*order[i : i + 16])
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(
                    **tensor(batch),
                    start_positions=torch.tensor(a, device="cuda"),
                    end_positions=torch.tensor(b, device="cuda"),
                ).loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
            if i % 2400 == 0:
                print(epoch, i, round(loss.item(), 3), flush=True)
        history.append(
            dict(
                epoch=epoch + 1,
                mean_loss=sum(losses) / len(losses),
                seconds=time.perf_counter() - start,
            )
        )
        temp = path.with_suffix(".tmp")
        torch.save(
            dict(
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                scaler=scaler.state_dict(),
                history=history,
                manifest=digest(read(REPORT / "split.json")),
            ),
            temp,
        )
        temp.replace(path)
        save(
            REPORT / "training.json",
            dict(
                history=history,
                retained=len(encoded),
                torch=str(torch.__version__),
                device=torch.cuda.get_device_name(),
                peak_bytes=torch.cuda.max_memory_allocated(),
            ),
        )


if __name__ == "__main__":
    train()
