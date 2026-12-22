"""Collect every finished run into one table.

    python -m selector.aggregate [--dataset general]

Reads `results/<experiment>/<run>/metrics.json` and writes
`results/summary.csv` (one row per run: its configuration and its
metrics, overall and per benchmark), then prints the mean and standard
deviation per variant over folds and seeds.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from selector.data import results_dir

REPORTED = ("accuracy", "avg_cost", "llm_rate", "avg_probes", "reward", "avg_feedback")


def collect(directory=None):
    """One row per finished run under `directory` (default: the results folder
    of the report): its configuration, the checkpoint that was selected and its
    metrics on the train, validation and test tables.
    """
    rows = []
    directory = Path(directory or results_dir())
    for path in sorted(directory.glob("*/*/metrics.json")):  # experiment/run
        with open(path) as f:
            metrics = json.load(f)
        config = metrics["config"]
        row = {key: value for key, value in config.items() if key != "transfer"}
        row["hidden"] = "x".join(str(h) for h in config["hidden"]) or "linear"
        for key in ("selected_steps", "n_parameters", "train_seconds", "final_entropy"):
            row[key] = metrics[key]
        for split in ("train", "val", "test"):
            for key, value in metrics[split].items():
                row[f"{split}_{key}"] = value
        for name, by_benchmark in metrics.get("test_by_benchmark", {}).items():
            for key in ("accuracy", "avg_cost", "llm_rate", "avg_feedback"):
                row[f"test_{name}_{key}"] = by_benchmark[key]
        for other, other_metrics in metrics.get("transfer", {}).items():
            for key in REPORTED:
                row[f"{other}_{key}"] = other_metrics.get(key)
        rows.append(row)
    return rows


def main():
    """Write `summary.csv` and print the mean and std of every variant."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", default="general")
    args = parser.parse_args()
    args.results_dir = results_dir(args.dataset)

    rows = collect(args.results_dir)
    if not rows:
        print("no finished runs found")
        return
    out = Path(args.results_dir) / "summary.csv"
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    groups = defaultdict(list)
    for row in rows:
        groups[(row["experiment"], row["variant"])].append(row)
    print(f"{'experiment':<14} {'variant':<36} {'runs':>4} {'test acc':>15} "
          f"{'test cost':>15} {'LLM rate':>9} {'train acc':>9}")
    for (experiment, variant), runs in groups.items():
        accuracy = [r["test_accuracy"] for r in runs]
        cost = [r["test_avg_cost"] for r in runs]
        print(
            f"{experiment:<14} {variant:<36} {len(runs):>4} "
            f"{np.mean(accuracy):7.4f} ±{np.std(accuracy):6.4f} "
            f"{np.mean(cost):7.4f} ±{np.std(cost):6.4f} "
            f"{np.mean([r['test_llm_rate'] for r in runs]):9.4f} "
            f"{np.mean([r['train_accuracy'] for r in runs]):9.4f}"
        )
    print(f"{len(rows)} runs written to {out}")


if __name__ == "__main__":
    main()
