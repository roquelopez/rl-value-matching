"""The experiments of the report: every one changes a single thing from the baseline.

    python -m selector.sweep --list                     # what would run
    python -m selector.sweep --workers 8                # everything, in parallel
    python -m selector.sweep --exp reward_form entropy  # some experiments
    python -m selector.sweep --shard 3 --num-shards 16  # one slice (SLURM array)

Every variant is trained on each (fold, seed) pair. A run that already has a
`metrics.json` is skipped, so an interrupted sweep can simply be started again.
Results land in `results/<experiment>/<variant>__fold<f>_seed<s>/`;
run `python -m selector.aggregate` afterwards.
"""

import argparse
import time
from multiprocessing import get_context

from selector.train import Config, run_dir, train

# The baseline agent is `Config()` with no overrides (see selector/train.py).
EXPERIMENTS = {
    # Task 1: the reference agent.
    "baseline": [{}],
    # Task 2: how the cost enters the reward.
    "reward_form": (
        [{"reward": "accuracy"}]
        + [{"reward": "linear_cost", "cost_weight": w} for w in (0.1, 0.25, 0.5, 1.0, 2.0, 4.0)]
        + [{"reward": "cost_regret", "cost_weight": w} for w in (0.1, 0.25, 0.5, 1.0, 2.0, 4.0)]
    ),
    "wrong_penalty": [{"wrong_penalty": p} for p in (0.0, -0.5, -1.0, -2.0, -4.0, -8.0)],
    "step_penalty": [{"step_penalty": p} for p in (0.0, 0.1, 0.2, 0.4)],
    # Task 3: exploration, variance reduction, architecture, training strategy.
    "entropy": [{"ent_coef": c} for c in (0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3)],
    "gae_lambda": [{"gae_lambda": l} for l in (0.0, 0.5, 0.8, 0.9, 0.95, 0.99, 1.0)],
    "architecture": [
        {"hidden": ()},  # linear policy and value
        {"hidden": (16,)},
        {"hidden": (64,)},
        {"hidden": (64, 64)},
        {"hidden": (256, 256)},
        {"hidden": (64, 64, 64)},
        {"hidden": (64, 64), "shared_trunk": True},
        {"hidden": (64, 64), "activation": "relu"},
    ],
    "learning_rate": [{"lr": lr} for lr in (1e-4, 3e-4, 1e-3, 3e-3)],
    "sampling": [{"balanced_sampling": True}, {"balanced_sampling": False}],
    # Extension: a user who rejects wrong answers (selector/env.py).
    # How many rejections the user is willing to give ...
    "feedback_rounds": [{"feedback_rounds": r} for r in (0, 1, 2, 3)],
    # ... and what one rejection costs the agent (one round allowed).
    "feedback_cost": [
        {"feedback_rounds": 1, "feedback_cost": c} for c in (0.0, 0.1, 0.2, 0.5, 1.0, 2.0)
    ],
}


def variant_label(overrides):
    """Name of a variant from the settings it overrides, e.g.
    `"cost_weight=0.5"`; `"baseline"` when it overrides nothing.
    """
    if not overrides:
        return "baseline"
    parts = []
    for key, value in overrides.items():
        if isinstance(value, tuple):
            value = "x".join(str(v) for v in value) or "linear"
        parts.append(f"{key}={value}")
    return ",".join(parts)


def build_jobs(experiments, folds, seeds, total_steps=None, dataset=None):
    """One `Config` per variant, fold and seed of the given experiments."""
    jobs = []
    for experiment in experiments:
        for overrides in EXPERIMENTS[experiment]:
            label = variant_label(overrides)
            for fold in folds:
                for seed in seeds:
                    extra = {} if total_steps is None else {"total_steps": total_steps}
                    if dataset is not None:
                        extra["dataset"] = dataset
                    jobs.append(
                        Config(
                            **overrides,
                            **extra,
                            fold=fold,
                            seed=seed,
                            experiment=experiment,
                            variant=label,
                            run_name=f"{label}__fold{fold}_seed{seed}",
                        )
                    )
    return jobs


def _run(config):
    """Train one run, unless it already has a `metrics.json` (returns None)."""
    out_dir = run_dir(config)
    if (out_dir / "metrics.json").exists():
        return None
    metrics = train(config, out_dir=out_dir, verbose=False)
    return config.experiment, config.run_name, metrics["test"], metrics["train_seconds"]


def main():
    """Run (or list) the selected experiments, in parallel processes."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--exp", nargs="+", default=list(EXPERIMENTS),
                        choices=list(EXPERIMENTS), help="experiments to run (default: all)")
    parser.add_argument("--dataset", default=None,
                        help="benchmark or pool to train on (default: general)")
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--total-steps", type=int, default=None,
                        help="override the training budget (quick tests)")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--list", action="store_true", help="print the runs and exit")
    args = parser.parse_args()

    jobs = build_jobs(args.exp, args.folds, args.seeds, args.total_steps, args.dataset)
    jobs = jobs[args.shard :: args.num_shards]
    if args.list:
        for config in jobs:
            print(f"{config.experiment}/{config.run_name}")
        print(f"{len(jobs)} runs")
        return

    start, done = time.time(), 0
    with get_context("spawn").Pool(args.workers) as pool:
        for result in pool.imap_unordered(_run, jobs):
            done += 1
            if result is None:
                continue
            experiment, name, test, seconds = result
            print(
                f"[{done}/{len(jobs)} {time.time() - start:5.0f}s] {experiment}/{name}: "
                f"acc {test['accuracy']:.4f} cost {test['avg_cost']:.4f} ({seconds}s)",
                flush=True,
            )
    print(f"finished {len(jobs)} runs in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
