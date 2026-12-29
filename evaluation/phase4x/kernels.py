"""Static fit-only calibration, ORT fusion and thread/padding controls."""

from collections import Counter
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)
from backend.services.inference import PairScorer
from evaluation.phase2 import timed, peak
from evaluation.phase3 import metrics
from . import ROOT, stats, publish
from .tournament import average, sample

SOURCE = Path(".phase1/phase2/L2")


class Calibration(CalibrationDataReader):
    def __init__(self):
        self.inputs = []
        encoder = PairScorer("L2-int8")

        def collect(values):
            self.inputs.append(values)
            return np.zeros(len(values["input_ids"]))

        encoder.run = collect
        for r, _, _, _, f, _ in sample("fit", 12):
            encoder.predict([(r["question"], t) for _, _, t in f[:4]])
        self.it = iter(self.inputs)

    def get_next(self):
        return next(self.it, None)


def build():
    path = ROOT / "static.onnx"
    if not path.exists():
        tmp = ROOT / "static.pending.onnx"
        quantize_static(
            str(SOURCE / "fp32.onnx"),
            str(tmp),
            Calibration(),
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            quant_format=QuantFormat.QDQ,
            op_types_to_quantize=["MatMul"],
            per_channel=True,
            extra_options={"MatMulConstBOnly": True},
        )
        onnx.checker.check_model(str(tmp))
        tmp.replace(path)
    return path


def main():
    data = sample("validation", 12)
    static = build()
    result = {}
    reference = []
    for tag, path, batch, threads, spin, level in [
        ("fp32", SOURCE / "fp32.onnx", 4, 4, 0, "ALL"),
        ("static", static, 4, 4, 0, "ALL"),
        ("int8", SOURCE / "int8.onnx", 4, 4, 0, "ALL"),
        ("basic", SOURCE / "int8.onnx", 4, 4, 0, "BASIC"),
        ("spin", SOURCE / "int8.onnx", 4, 4, 1, "ALL"),
        ("batch8", SOURCE / "int8.onnx", 8, 4, 0, "ALL"),
        ("threads6", SOURCE / "int8.onnx", 4, 6, 0, "ALL"),
    ]:
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = threads
        opt.inter_op_num_threads = 1
        opt.graph_optimization_level = getattr(
            ort.GraphOptimizationLevel, "ORT_ENABLE_" + level
        )
        opt.add_session_config_entry("session.intra_op.allow_spinning", str(spin))
        opt.optimized_model_filepath = str(ROOT / (tag + "-optimized.onnx"))
        scorer = PairScorer("L2-int8")
        scorer.batch = batch
        scorer.session = ort.InferenceSession(
            str(path), opt, providers=["CPUExecutionProvider"]
        )
        operators = Counter(
            n.op_type for n in onnx.load(opt.optimized_model_filepath).graph.node
        )
        scores = []
        times = []
        overlaps = []
        deltas = []
        for i, (r, _, _, _, f, _) in enumerate(data):
            pairs = [(r["question"], t) for _, _, t in f[:20]]
            if not i:
                scorer.predict(pairs[:2])
            raw, ms = timed(lambda: scorer.predict(pairs))
            if tag == "fp32":
                reference.append(raw)
            order = np.argsort(-raw, kind="stable")
            deltas.extend(abs(raw - reference[i]))
            overlaps.append(
                len(set(order[:10]) & set(np.argsort(-reference[i])[:10])) / 10
            )
            scores.append(metrics([f[j][0]["chunk_id"] for j in order], r))
            times.append(ms)
        result[tag] = dict(
            threads=threads,
            batch=batch,
            spin=spin,
            level=level,
            quality=average(scores),
            ms=stats(times),
            mean_abs=float(np.mean(deltas)),
            max_abs=float(max(deltas)),
            overlap10=float(np.mean(overlaps)),
            operators=dict(operators),
            model_bytes=path.stat().st_size,
            peak_bytes=peak(),
        )
        print(
            tag,
            stats(times)["p95"],
            result[tag]["overlap10"],
            result[tag]["quality"]["ndcg@10"],
            flush=True,
        )
    publish("kernels", result)


if __name__ == "__main__":
    main()
