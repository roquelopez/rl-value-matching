"""Non-learned methods the agent is compared against.

    python -m selector.baselines --dataset gdc

All of them run through the same environment and scorer as the agent
(`selector/evaluate.py`), on the same test studies of every fold.

    single:<p>        always run primitive p and accept its answer
    random            uniformly random legal actions
    cascade(t)        fixed order, cheapest first; accept the first candidate
                      whose confidence is at least t, else fall through to the
                      LLM. Swept over t, this traces the cost/accuracy curve a
                      hand-written rule can reach.
    cascade_tuned     the same rule with one threshold per primitive, chosen by
                      grid search on the training studies (the strongest
                      non-learned competitor: it sees the same labels as PPO)
    oracle            the cheapest primitive that is actually right, picked with
                      the gold value. Not deployable; an upper bound.

Writes `results/baselines/<dataset>.csv` (one row per method and fold).
"""

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np

from selector.data import load_table, split_indices
from selector.env import make_reward
from selector.evaluate import evaluate
from selector.primitives import PRIMITIVE_COSTS, PRIMITIVE_NAMES

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
NEVER = 2.0  # a threshold no confidence reaches: "never accept this primitive"
THRESHOLD_GRID = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0, NEVER]


def single_policy(primitive):
    """Run `primitive` (after a forced identity check, if any), then accept."""

    def policy(env, obs, mask):
        can_accept = mask[:, env.accept_action]
        done_with_it = env.used[:, primitive] | ~mask[:, primitive]
        first_legal = mask.argmax(axis=1)
        action = np.where(mask[:, primitive], primitive, first_legal)
        return np.where(done_with_it & can_accept, env.accept_action, action)

    return policy


def random_policy(seed=0):
    rng = np.random.default_rng(seed)

    def policy(env, obs, mask):
        scores = rng.random(mask.shape) * mask
        return scores.argmax(axis=1)

    return policy


def cascade_policy(thresholds):
    """Cheapest-first cascade with one accept threshold per primitive."""
    thresholds = np.asarray(thresholds, dtype=np.float32)

    def policy(env, obs, mask):
        held = env.held_by >= 0
        confident = held & (env.held_conf >= thresholds[np.maximum(env.held_by, 0)])
        can_accept = mask[:, env.accept_action]
        primitive_mask = mask[:, : env.n_prim]
        next_primitive = primitive_mask.argmax(axis=1)  # cheapest untried
        nothing_left = ~primitive_mask.any(axis=1)
        accept = can_accept & (confident | nothing_left)
        return np.where(accept, env.accept_action, next_primitive)

    return policy


def uniform_cascade(threshold):
    """One threshold for the cheap primitives; the LLM is always accepted."""
    return cascade_policy([0.0, threshold, threshold, threshold, 0.0])


def tune_cascade(table, items, reward):
    """Per-primitive thresholds maximising the reward on `items` (grid search)."""
    best_reward, best_thresholds = -np.inf, None
    for lexical, structural, semantic in itertools.product(THRESHOLD_GRID, repeat=3):
        thresholds = [0.0, lexical, structural, semantic, 0.0]
        value = evaluate(table, items, cascade_policy(thresholds), reward)["reward"]
        if value > best_reward:
            best_reward, best_thresholds = value, thresholds
    return best_thresholds


def oracle_metrics(table, items, costs=PRIMITIVE_COSTS):
    """Upper bound: the cheapest correct primitive, chosen with the gold."""
    label, min_cost = table.cheapest_solver(costs)
    solved = label[items] < table.n_primitives
    return {
        "n_items": int(len(items)),
        "accuracy": float(solved.mean()),
        "avg_cost": float(min_cost[items].mean()),
        "llm_rate": float((label[items] == table.n_primitives - 1).mean()),
        "avg_probes": float(solved.mean()),
        "reward": float("nan"),
    }


def run_baselines(dataset="gdc", folds=(0, 1, 2, 3, 4), n_folds=5):
    """All baselines on the test split of every fold; returns a list of rows."""
    table = load_table(dataset)
    reward = make_reward("cost_regret")  # the reference reward, for tuning only
    rows = []
    for fold in folds:
        split = split_indices(table, fold, n_folds)
        test = split["test"]
        methods = {}
        for p, name in enumerate(PRIMITIVE_NAMES):
            if name == "identity":
                continue  # not a matcher on its own: it only answers exact copies
            methods[f"single:{name}"] = single_policy(p)
        methods["random"] = random_policy(fold)
        for threshold in THRESHOLD_GRID:
            label = "never" if threshold == NEVER else f"{threshold:.2f}"
            methods[f"cascade:{label}"] = uniform_cascade(threshold)
        tuned = tune_cascade(table, np.concatenate([split["train"], split["val"]]), reward)
        methods["cascade_tuned"] = cascade_policy(tuned)

        for method, policy in methods.items():
            metrics = evaluate(table, test, policy, reward)
            rows.append({"dataset": dataset, "fold": fold, "method": method, **metrics})
        rows.append({"dataset": dataset, "fold": fold, "method": "oracle",
                     **oracle_metrics(table, test)})
        rows[-2]["thresholds"] = " ".join(f"{t:g}" for t in tuned)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", default="gdc")
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    rows = run_baselines(args.dataset, args.folds)
    out = RESULTS_DIR / "baselines" / f"{args.dataset}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'method':<16} {'accuracy':>9} {'avg cost':>9} {'LLM rate':>9}   (mean over folds)")
    for method in dict.fromkeys(row["method"] for row in rows):
        selected = [row for row in rows if row["method"] == method]
        print(
            f"{method:<16} {np.mean([r['accuracy'] for r in selected]):9.4f} "
            f"{np.mean([r['avg_cost'] for r in selected]):9.4f} "
            f"{np.mean([r['llm_rate'] for r in selected]):9.4f}"
        )
    print(f"written to {out}")


if __name__ == "__main__":
    main()
