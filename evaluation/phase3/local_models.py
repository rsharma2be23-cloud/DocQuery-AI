"""Opt-in download of pinned public ONNX assets. Inference always offline."""

from hashlib import sha256
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from . import ROOT

GEN = "flan-t5-small"
NLI = "mobilebert-uncased-mnli"
REVISIONS = {
    GEN: "311454e83bc784267fd7eef5940ee854144abbec",
    NLI: "8b0ea66ab7b190bba77418ba03b67d69cfc9a1ee",
}
FILES = {
    GEN: {
        "tokenizer.json": "d7af4599a1914d04aaf44839418757f40ccca4c78033edeba369484978378335",
        "onnx/decoder_model_quantized.onnx": "7f090cbd1281a9c896a070b424ceb18df45da6e78d16895a14c72387708db216",
        "onnx/encoder_model_quantized.onnx": "968ce399b8dcdfd4c36833db51e9f78f327f7272ee9e2777fc2b3c8693208e90",
        "config.json": "a405fa336368f00e595e3a3f8f445e0318996f6d277008df11a577425a58e28d",
    },
    NLI: {
        "onnx/model_quantized.onnx": "1dc36bc1f41b1d1da9e8f28f69f8dc6fa316410b2cde057756ddfb7083a48021",
        "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
        "config.json": "93b1698798a8ff921b49c40d3afa7584342b94b06fde7851d342134eadaf61c7",
    },
}


def assets(download=False):
    for name, files in FILES.items():
        for file, key in files.items():
            path = ROOT / name / file
            if download and not path.exists():
                from urllib.request import urlretrieve

                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".part")
                urlretrieve(
                    f"https://huggingface.co/Xenova/{name}/resolve/{REVISIONS[name]}/{file}",
                    tmp,
                )
                if sha256(tmp.read_bytes()).hexdigest() != key:
                    raise ValueError(file)
                tmp.replace(path)
            if sha256(path.read_bytes()).hexdigest() != key:
                raise ValueError(path)


def session(name, file):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(ROOT / name / "onnx" / (file + "_quantized.onnx")),
        opts,
        providers=["CPUExecutionProvider"],
    )


class Generator:
    def __init__(self):
        self.tokenizer = Tokenizer.from_file(str(ROOT / GEN / "tokenizer.json"))
        self.encoder = session(GEN, "encoder_model")
        self.decoder = session(GEN, "decoder_model")

    def __call__(self, prompt):
        tokens = self.tokenizer.encode(prompt).ids
        if len(tokens) > 512:
            raise ValueError("Prompt exceeds local budget")
        ids = np.array([tokens], dtype=np.int64)
        mask = np.ones_like(ids)
        state = self.encoder.run(None, dict(input_ids=ids, attention_mask=mask))[0]
        output = [0]
        for _ in range(64):
            logits = self.decoder.run(
                ["logits"],
                dict(
                    input_ids=np.array([output], dtype=np.int64),
                    encoder_attention_mask=mask,
                    encoder_hidden_states=state,
                ),
            )[0]
            token = int(logits[0, -1].argmax())
            if token == 1:
                break
            output.append(token)
        return self.tokenizer.decode(output[1:], skip_special_tokens=True)


class Entailment:
    def __init__(self):
        self.tokenizer = Tokenizer.from_file(str(ROOT / NLI / "tokenizer.json"))
        self.model = session(NLI, "model")

    def __call__(self, premise, hypothesis):
        pair = self.tokenizer.encode(premise, hypothesis)
        inputs = {
            name: np.asarray([data], dtype=np.int64)
            for name, data in zip(
                ("input_ids", "attention_mask", "token_type_ids"),
                (pair.ids, pair.attention_mask, pair.type_ids),
            )
        }
        logits = self.model.run(None, inputs)[0]
        return ["entailment", "neutral", "contradiction"][int(logits.argmax())]


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--download", action="store_true")
    assets(p.parse_args().download)
