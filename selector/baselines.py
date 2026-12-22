"""Non-learned methods the agent is compared against.

    python -m selector.baselines [--dataset general] [--feedback-rounds 1]

All of them run through the same environment and scorer as the agent
(`selector/evaluate.py`), on the same test tables of every fold.

    single:<p>        always run primitive p and accept its answer
    random            uniformly random legal actions
    cascade(t)        fixed order, cheapest first; accept the first candidate
                      whose confidence is at least t, else fall through to the
                      LLM. Swept over t, this traces the cost/accuracy curve a
                      hand-written rule can reach.
    cascade_tuned     the same rule with one threshold per primitive, chosen by
                      grid search on the training tables (the strongest
                      non-learned competitor: it sees the same labels as PPO)
    oracle            the cheapest primitive that is actually right, picked with
                      the gold value. Not deployable; an upper bound.

Writes `results/baselines.csv` (one row per method, fold and
benchmark; benchmark "all" is the whole test split).
"""

import argparse
import csv
import itertools

import numpy as np

from selector.data import load_table, results_dir, split_indices
from selector.env import make_reward
from selector.evaluate import evaluate
from selector.primitives import PRIMITIVE_COSTS, PRIMITIVE_NAMES

NEVER = 2.0  # a threshold no confidence reaches: "never accept this primitive"
THRESHOLD_GRID = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0, NEVER]


def single_policy(primitive):
    """Run `primitive` (after a forced identity check, if any), then accept."""

    def policy(env, obs, mask):
        """Run the primitive, then accept (identity first where it is forced)."""
        can_accept = mask[:, env.accept_action]
        done_with_it = env.used[:, primitive] | ~mask[:, primitive]
        first_legal = mask.argmax(axis=1)
        action = np.where(mask[:, primitive], primitive, first_legal)
        return np.where(done_with_it & can_accept, env.accept_action, action)

    return policy


def random_policy(seed=0):
    """Pick uniformly among the legal actions at every step."""
    rng = np.random.default_rng(seed)

    def policy(env, obs, mask):
        """One uniformly random legal action per episode."""
        scores = rng.random(mask.shape) * mask
        return scores.argmax(axis=1)

    return policy


def cascade_policy(thresholds):
    """Cheapest-first cascade with one accept threshold per primitive."""
    thresholds = np.asarray(thresholds, dtype=np.float32)

    def policy(env, obs, mask):
        """Accept a candidate that reaches its threshold, or the last one left;
        otherwise run the cheapest primitive not tried yet.
        """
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
        "avg_feedback": 0.0,
    }


def run_baselines(dataset="general", folds=(0, 1, 2, 3, 4), n_folds=5, feedback_rounds=0,
                  feedback_cost=0.2):
    """All baselines on the test split of every fold; returns a list of rows.

    With `feedback_rounds > 0` the user rejects wrong answers (selector/env.py);
    every rule then simply carries on with the next primitive it would try.
    """
    table = load_table(dataset)
    # The reference reward: used to tune the cascade, and as the feedback setting.
    reward = make_reward("cost_regret", feedback_rounds=feedback_rounds,
                         feedback_cost=feedback_cost)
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

        # Scored on the whole test split and on each benchmark inside it.
        subsets = {"all": test}
        if len(table.benchmark_names) > 1:
            for b, name in enumerate(table.benchmark_names):
                subsets[name] = test[table.benchmark[test] == b]
        for benchmark, items in subsets.items():
            key = {"dataset": dataset, "fold": fold, "benchmark": benchmark}
            for method, policy in methods.items():
                rows.append({**key, "method": method,
                             **evaluate(table, items, policy, reward)})
            rows[-1]["thresholds"] = " ".join(f"{t:g}" for t in tuned)
            rows.append({**key, "method": "oracle", **oracle_metrics(table, items)})
    return rows


def main():
    """Score every baseline on the test tables and write `baselines.csv`
    (`baselines_feedback<R>.csv` with user feedback).
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", default="general")
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--feedback-rounds", type=int, default=0)
    parser.add_argument("--feedback-cost", type=float, default=0.2)
    args = parser.parse_args()

    rows = run_baselines(args.dataset, args.folds, feedback_rounds=args.feedback_rounds,
                         feedback_cost=args.feedback_cost)
    suffix = f"_feedback{args.feedback_rounds}" if args.feedback_rounds else ""
    out = results_dir(args.dataset) / f"baselines{suffix}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'method':<16} {'accuracy':>9} {'avg cost':>9} {'LLM rate':>9} {'feedback':>9}"
          "   (mean over folds)")
    for method in dict.fromkeys(row["method"] for row in rows):
        selected = [r for r in rows if r["method"] == method and r["benchmark"] == "all"]
        print(
            f"{method:<16} {np.mean([r['accuracy'] for r in selected]):9.4f} "
            f"{np.mean([r['avg_cost'] for r in selected]):9.4f} "
            f"{np.mean([r['llm_rate'] for r in selected]):9.4f} "
            f"{np.mean([r.get('avg_feedback', 0.0) for r in selected]):9.4f}"
        )
    print(f"written to {out}")


if __name__ == "__main__":
    main()
