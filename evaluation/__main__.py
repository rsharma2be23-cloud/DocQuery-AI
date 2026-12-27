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
    args = parser.parse_args()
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
