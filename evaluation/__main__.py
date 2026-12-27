"""Local evaluation entry point. No hosted inference."""

import argparse
import json
from evaluation.repro import read_rows, digest, save
from evaluation.runners import score


def main():
    parser = argparse.ArgumentParser()
    cmds = parser.add_subparsers(required=True, dest="cmd")
    cmd = cmds.add_parser("score")
    cmd.add_argument("input")
    cmd.add_argument("--track", action="store_true")
    cmd.add_argument("--out")
    prep = cmds.add_parser("prepare")
    prep.add_argument("input")
    prep.add_argument("folder")
    prep.add_argument("--version", required=True)
    bench = cmds.add_parser("benchmark")
    bench.add_argument("variant", choices=["B0", "B1", "B2"])
    bench.add_argument("--root", required=True)
    bench.add_argument(
        "--profile", choices=["light", "standard", "full"], default="light"
    )
    bench.add_argument("--dataset", choices=["scifact", "nfcorpus"], default="scifact")
    bench.add_argument("--archive", required=True)
    bench.add_argument("--out", required=True)
    scale = cmds.add_parser("scale")
    scale.add_argument("size", type=int, choices=(1000, 10000, 50000, 100000))
    scale.add_argument("--out", required=True)
    report = cmds.add_parser("report")
    report.add_argument("source")
    report.add_argument("destination")
    args = parser.parse_args()
    if args.cmd == "report":
        from evaluation.reports import consolidate

        consolidate(args.source, args.destination)
    if args.cmd == "scale":
        from evaluation.benchmarks.scale import scale

        scale(args.size, args.out)
    if args.cmd == "benchmark":
        from evaluation.benchmarks import run

        run(args)
    if args.cmd == "prepare":
        from evaluation.datasets import prepare

        report = prepare(read_rows(args.input), args.folder, args.version)
        print(report["sha256"], report["counts"])
    if args.cmd == "score":
        rows = read_rows(args.input)
        result = score(rows)
        result["sha256"] = digest(rows)
        if args.track:
            from evaluation.experiments import track

            track(result, result["sha256"])
        if args.out:
            save(args.out, result)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
