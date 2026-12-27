"""Export trusted cached safetensors. Dynamic unsigned weights for AVX2."""

from pathlib import Path
import sys
import json
from . import ROOT
from backend.services.sparse import checksum


def export(depth):
    from huggingface_hub import hf_hub_download
    import torch
    import onnx
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from onnxruntime.quantization import quantize_dynamic, QuantType

    name = (
        "cross-encoder/ms-marco-MiniLM-L" + ("-6" if depth == 6 else str(depth)) + "-v2"
    )
    folder = ROOT / f"L{depth}"
    folder.mkdir(exist_ok=True)
    manifest = folder / "export.json"
    if manifest.exists() and all(
        checksum(folder / k) == v
        for k, v in json.loads(manifest.read_text())["files"].items()
    ):
        return
    model = AutoModelForSequenceClassification.from_pretrained(
        name, local_files_only=True, use_safetensors=True, attn_implementation="eager"
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True)
    tokenizer.save_pretrained(folder)

    class Wrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bert = model

        def forward(self, input_ids, attention_mask, token_type_ids):
            return self.bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            ).logits

    inputs = tokenizer(
        ["test", "two"], ["example", "pair"], padding=True, return_tensors="pt"
    )
    keys = ["input_ids", "attention_mask", "token_type_ids"]
    fp = folder / "fp32.onnx"
    quant = folder / "int8.onnx"
    with torch.no_grad():
        torch.onnx.export(
            Wrapper().eval(),
            tuple(inputs[k] for k in keys),
            str(fp),
            input_names=keys,
            output_names=["logits"],
            dynamic_axes={k: {0: "batch", 1: "length"} for k in keys}
            | {"logits": {0: "batch"}},
            opset_version=18,
            dynamo=False,
        )
    onnx.checker.check_model(str(fp))
    quantize_dynamic(
        str(fp),
        str(quant),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul"],
    )
    onnx.checker.check_model(str(quant))
    nodes = sum(n.op_type == "MatMulInteger" for n in onnx.load(str(quant)).graph.node)
    assert nodes >= depth
    data = dict(
        model=name,
        revision=Path(
            hf_hub_download(name, "config.json", local_files_only=True)
        ).parent.name,
        integer_nodes=nodes,
        max_length=model.config.max_position_embeddings,
        files={p.name: checksum(p) for p in folder.iterdir() if p != manifest},
    )
    manifest.write_text(json.dumps(data))
    print(name, nodes, flush=True)


if __name__ == "__main__":
    export(int(sys.argv[1]))
