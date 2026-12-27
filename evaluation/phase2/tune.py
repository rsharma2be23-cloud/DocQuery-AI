"""Persistent development search, Pareto selection and paired ablations."""

import argparse
import json
import os
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean
from uuid import uuid4

import optuna
import psutil

from backend.services import bm25, dense_build, vector_store
from backend.services.hnsw import configuration
from backend.services.retrieval import hybrid_search_with_diagnostics, retrieval_warning
from backend.services.scope import generation
from backend.services.search_options import SearchOptions
from backend.services.windows import count
from evaluation.benchmarks import workload, stats
from evaluation.metrics import aggregate, retrieval
from evaluation.repro import digest, save

from . import REPORT, ROOT, report, timed
from .ann import inputs


def setup(ids, texts, rows):
    model = vector_store.get_embedding_model()
    fingerprint = digest(
        [
            ids,
            rows,
            texts,
            model.name,
            configuration(),
            os.getenv("RAG_LEXICAL", "bm25s"),
        ]
    )
    manifest = ROOT / f"tune-index-{fingerprint[:12]}.json"
    if manifest.exists():
        return Path(
            json.loads(manifest.read_text(encoding="utf8"))["directory"]
        ), fingerprint
    directory = ROOT / f"tune-index-{uuid4().hex}"
    metadata = [{"chunk_id": key} for key in ids]
    vectors, _, _ = inputs("standard", ids, texts, rows)
    with generation(directory):
        dense_build.build(texts, metadata, texts, precomputed=vectors)
        bm25.build_bm25_index(texts, metadata)
    save(manifest, {"directory": str(directory)})
    return directory, fingerprint


def evaluate(rows, options, *, trial=None):
    samples = []
    scored = []
    rss = []
    tokens = []
    process = psutil.Process()
    for i, row in enumerate(rows):
        (docs, diagnostics), elapsed = timed(
            lambda: hybrid_search_with_diagnostics(
                row["question"], k=10, options=options
            )
        )
        if retrieval_warning(diagnostics):
            raise RuntimeError(retrieval_warning(diagnostics))
        quality = retrieval([doc.metadata["chunk_id"] for doc in docs], row["gold"])
        budget = sum(count(doc.page_content) for doc in docs[:5])
        scored.append(
            {"id": row["id"], "metrics": quality, "ms": elapsed, "tokens": budget}
        )
        samples.append(elapsed)
        tokens.append(budget)
        rss.append(process.memory_info().rss)
        if trial is not None and (i + 1) % 4 == 0:
            trial.report(mean(r["metrics"]["ndcg@10"] for r in scored), i)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return {
        "quality": aggregate([r["metrics"] for r in scored]),
        "perf": stats(samples),
        "throughput_qps": 1000 / mean(samples),
        "rss_bytes_max": max(rss),
        "mean_context_tokens": mean(tokens),
        "per_query": scored,
    }


def suggest(trial):
    mode = trial.suggest_categorical("fusion", ["rrf", "weighted", "score", "adaptive"])
    return SearchOptions(
        dense_k=trial.suggest_categorical("dense_k", [10, 15, 25]),
        sparse_k=trial.suggest_categorical("sparse_k", [10, 15, 25]),
        candidates=trial.suggest_categorical("candidates", [0, 5, 10, 20]),
        fusion=mode,
        damping=trial.suggest_categorical("damping", [10, 30, 60]),
        weight=trial.suggest_float("weight", 0.25, 0.75, step=0.25),
        diversity=trial.suggest_categorical("diversity", [0.75, 1.0]),
    )


def values(result):
    quality = result["quality"]
    return (
        quality["recall@5"],
        quality["ndcg@10"],
        quality["mrr@10"],
        result["perf"]["p95"],
        result["rss_bytes_max"],
        result["mean_context_tokens"],
    )


def choose(frontier, baseline):
    def quality(t):
        return (t.values[0], t.values[1], t.values[2], -t.values[3])

    eligible = [
        t
        for t in frontier
        if t.values[0] >= baseline[0] and t.values[1] >= baseline[1] - 0.01
    ]
    return {
        "maximum_quality": max(frontier, key=quality),
        "balanced": min(eligible, key=lambda t: t.values[3])
        if eligible
        else max(frontier, key=quality),
        "low_latency": min(frontier, key=lambda t: (t.values[3], -t.values[1])),
        "low_memory": min(frontier, key=lambda t: (t.values[4], -t.values[1])),
    }


def main(total, screen_count):
    os.environ["RAG_CACHE"] = "off"
    ids, texts, rows, _ = workload(".phase1/scifact.zip", "scifact", "standard")
    directory, fingerprint = setup(ids, texts, rows)
    tuning = rows[:16]
    tuning_evidence = {key for row in tuning for key in row["gold"]}
    holdout = [
        row for row in rows[16:] if not tuning_evidence.intersection(row["gold"])
    ]
    signature = digest(
        [fingerprint, tuning, holdout, os.getenv("RAG_RANKER", "auto"), "v1"]
    )
    key = f"optuna-{signature[:12]}-{total}"
    if (REPORT / f"{key}.json").exists():
        print(f"Already complete: {REPORT / (key + '.json')}")
        return
    storage = optuna.storages.RDBStorage(
        "sqlite:///" + (ROOT / "optuna-v1.sqlite").resolve().as_posix(),
        heartbeat_interval=10,
        grace_period=60,
        heartbeat_stale_trial_callback=optuna.storages.RetryHeartbeatStaleTrialCallback(
            max_retry=1
        ),
    )
    default = SearchOptions()
    with generation(directory):
        hybrid_search_with_diagnostics(tuning[0]["question"])
        baseline_path = ROOT / f"tune-baseline-{signature[:12]}.json"
        if baseline_path.exists():
            baseline = json.loads(baseline_path.read_text(encoding="utf8"))
        else:
            baseline = evaluate(tuning, default)
            save(baseline_path, baseline)
        screen = optuna.create_study(
            storage=storage,
            study_name=f"screen-{signature}",
            load_if_exists=True,
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=421 + screen_count),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=2, n_warmup_steps=4),
        )
        remaining = max(0, screen_count - len(screen.trials))
        screen.optimize(
            lambda trial: evaluate(tuning, suggest(trial), trial=trial)["quality"][
                "ndcg@10"
            ],
            n_trials=remaining,
        )

        study = optuna.create_study(
            storage=storage,
            study_name=f"pareto-{signature}",
            load_if_exists=True,
            directions=["maximize"] * 3 + ["minimize"] * 3,
            sampler=optuna.samplers.NSGAIISampler(seed=421 + total, population_size=8),
        )
        if not study.trials:
            completed = [
                t for t in screen.trials if t.state == optuna.trial.TrialState.COMPLETE
            ]
            for candidate in sorted(completed, key=lambda t: -t.value)[:3]:
                study.enqueue_trial(candidate.params)

        def objective(trial):
            options = suggest(trial)
            result = evaluate(tuning, options)
            trial.set_user_attr("configuration", asdict(options))
            trial.set_user_attr("result", result)
            return values(result)

        done = sum(t.state.is_finished() for t in study.trials)
        study.optimize(objective, n_trials=max(0, total - done))
        frontier = study.best_trials
        selections = choose(frontier, values(baseline))
        balanced = SearchOptions(**selections["balanced"].user_attrs["configuration"])
        settings = {
            "default": default,
            "dense_only": replace(balanced, sparse_k=0, candidates=0),
            "lexical_only": replace(balanced, dense_k=0, candidates=0),
            "no_rerank": replace(balanced, candidates=0),
            "equal_rrf": replace(balanced, fusion="rrf", damping=60),
            "weighted_rrf": replace(
                balanced, fusion="weighted", damping=60, weight=0.75
            ),
            "score_fusion": replace(balanced, fusion="score", weight=0.5),
            "query_dependent_fusion": replace(
                balanced, fusion="adaptive", damping=60, weight=0.75
            ),
            "no_mmr": replace(balanced, diversity=1.0),
        } | {
            name: SearchOptions(**trial.user_attrs["configuration"])
            for name, trial in selections.items()
        }
        checked = {}
        for name, options in settings.items():
            ablation_key = f"ablation-{signature[:12]}-{total}-{name}"
            target = REPORT / f"{ablation_key}.json"
            if target.exists():
                checked[name] = json.loads(target.read_text(encoding="utf8"))
            else:
                checked[name] = {
                    "configuration": asdict(options),
                    "result": evaluate(holdout, options),
                }
                report(ablation_key, checked[name])
        if not (REPORT / f"{key}.json").exists():
            report(
                key,
                {
                    "workload": fingerprint,
                    "tuning_ids": [r["id"] for r in tuning],
                    "held_development_ids": [r["id"] for r in holdout],
                    "objectives": [
                        "recall@5",
                        "ndcg@10",
                        "mrr@10",
                        "p95_ms",
                        "rss_bytes",
                        "mean_tokens",
                    ],
                    "baseline": baseline,
                    "frontier": [
                        {
                            "trial": t.number,
                            "values": t.values,
                            "configuration": t.user_attrs["configuration"],
                        }
                        for t in frontier
                    ],
                    "selections": {
                        name: trial.number for name, trial in selections.items()
                    },
                    "trials": [
                        {
                            "trial": t.number,
                            "state": t.state.name,
                            "values": t.values,
                            "params": t.params,
                        }
                        for t in study.trials
                    ],
                    "screening": [
                        {
                            "trial": t.number,
                            "state": t.state.name,
                            "value": t.value,
                            "params": t.params,
                        }
                        for t in screen.trials
                    ],
                    "held_development": checked,
                },
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--screen", type=int, default=4)
    args = parser.parse_args()
    if args.trials < 1 or args.screen < 0:
        parser.error("Use at least one Pareto trial and a nonnegative screening count")
    main(args.trials, args.screen)
