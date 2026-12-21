"""Supervised routers: is reinforcement learning needed, or would a classifier do?

    python -m selector.classifier [--dataset general]

Both classifiers use the same MLP as the agent's policy (2 x 64, tanh), the
same table-level folds and seeds, and the same labels the reward is built
from (which primitive is the cheapest one that solves a value).

    one_shot    sees only what the agent sees *before* acting (the 15 features),
                picks ONE primitive and accepts its answer. It cannot react to
                a low confidence: no second try.

    probe_all   runs every cheap primitive on every value (paying for all
                three), sees their confidences, then picks whose answer to
                trust or calls the LLM. It gets the agent's information, but
                not the agent's choice of what to pay for.

As in the agent's environment, a value that is literally in the vocabulary is
answered by the free identity primitive.

Writes `results/<dataset>/classifier.csv` (one row per method, fold, seed and
benchmark; benchmark "all" is the whole test split).
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from selector.data import load_table, split_indices
from selector.primitives import PRIMITIVE_COSTS

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
CHEAP = [1, 2, 3]  # lexical, structural, semantic
LLM = 4
WRONG_PENALTY = -2.0


def inputs_and_cost(table, method):
    """Classifier inputs and the cost of answering with each primitive."""
    costs = np.asarray(PRIMITIVE_COSTS, dtype=np.float32)
    if method == "one_shot":
        x = table.features
        answer_cost = costs.copy()  # only the chosen primitive runs
    else:
        x = np.concatenate([table.features, table.conf[:, CHEAP]], axis=1)
        answer_cost = np.full(len(costs), costs[CHEAP].sum(), dtype=np.float32)
        answer_cost[LLM] += costs[LLM]  # the cheap ones always run
    return x.astype(np.float32), answer_cost


def score(table, items, choice, answer_cost):
    """Accuracy, cost and reward of answering `items` with primitive `choice`."""
    in_vocabulary = table.features[items, 0] == 1.0
    choice = np.where(in_vocabulary, 0, choice)
    cost = np.where(in_vocabulary, 0.0, answer_cost[choice])
    correct = table.correct[items, choice]
    _, min_cost = table.cheapest_solver(PRIMITIVE_COSTS)
    reward = np.where(correct, 1.0 + min_cost[items], WRONG_PENALTY) - cost
    return {
        "accuracy": float(correct.mean()),
        "avg_cost": float(cost.mean()),
        "llm_rate": float((choice == LLM).mean()),
        "reward": float(reward.mean()),
    }


def train_classifier(table, method, fold, seed, epochs=300, lr=3e-3):
    torch.manual_seed(seed)
    split = split_indices(table, fold)
    x, answer_cost = inputs_and_cost(table, method)
    # Label: the cheapest primitive that solves the value; the LLM if none does.
    label, _ = table.cheapest_solver(PRIMITIVE_COSTS)
    label = np.where(label >= table.n_primitives, LLM, label)
    # Values in the vocabulary are handled by identity and are not trained on.
    train = split["train"][table.features[split["train"], 0] != 1.0]

    model = nn.Sequential(
        nn.Linear(x.shape[1], 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(),
        nn.Linear(64, table.n_primitives),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    x_t, y_t = torch.from_numpy(x), torch.from_numpy(label).long()
    legal = torch.zeros(table.n_primitives, dtype=torch.bool)
    legal[CHEAP + [LLM]] = True

    def predict(items):
        with torch.no_grad():
            logits = model(x_t[items]).masked_fill(~legal, -1e9)
        return logits.argmax(dim=1).numpy()

    best_reward, best_state = -np.inf, None
    for epoch in range(1, epochs + 1):
        loss = nn.functional.cross_entropy(model(x_t[train]), y_t[train])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if epoch % 10 == 0:  # same model selection as the agent: validation reward
            reward = score(table, split["val"], predict(split["val"]), answer_cost)["reward"]
            if reward > best_reward:
                best_reward = reward
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    test = split["test"]
    results = {"all": score(table, test, predict(test), answer_cost)}
    if len(table.benchmark_names) > 1:
        for b, name in enumerate(table.benchmark_names):
            items = test[table.benchmark[test] == b]
            results[name] = score(table, items, predict(items), answer_cost)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", default="general")
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    args = parser.parse_args()
    torch.set_num_threads(1)

    table = load_table(args.dataset)
    rows = []
    for method in ("one_shot", "probe_all"):
        for fold in args.folds:
            for seed in args.seeds:
                for benchmark, metrics in train_classifier(table, method, fold, seed).items():
                    rows.append({"dataset": args.dataset, "method": method, "fold": fold,
                                 "seed": seed, "benchmark": benchmark, **metrics})
        selected = [r for r in rows if r["method"] == method and r["benchmark"] == "all"]
        print(f"{method:<10} accuracy {np.mean([r['accuracy'] for r in selected]):.4f} "
              f"±{np.std([r['accuracy'] for r in selected]):.4f}  "
              f"cost {np.mean([r['avg_cost'] for r in selected]):.4f}  "
              f"LLM rate {np.mean([r['llm_rate'] for r in selected]):.4f}")

    out = RESULTS_DIR / args.dataset / "classifier.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"written to {out}")


if __name__ == "__main__":
    main()
