"""A supervised baseline: a classifier that picks one primitive per value.

    python -m selector.classifier [--dataset general]

The classifier is the same MLP as the agent's policy (2 x 64, tanh), trained
with cross-entropy on the same table-level folds and seeds. Its label is the
quantity the agent's reward is built from: which primitive is the cheapest one
that solves a value. It sees the features the agent sees before acting, picks
one primitive and accepts its answer.

As in the agent's environment, a value that is literally in the vocabulary is
answered by the free identity primitive.

Writes `results/classifier.csv` (one row per fold, seed and
benchmark; benchmark "all" is the whole test split).
"""

import argparse
import csv

import numpy as np
import torch
import torch.nn as nn

from selector.data import load_table, results_dir, split_indices
from selector.primitives import PRIMITIVE_COSTS

CHEAP = [1, 2, 3]  # lexical, structural, semantic
LLM = 4
WRONG_PENALTY = -2.0


def score(table, items, choice):
    """Accuracy, cost and reward of answering `items` with primitive `choice`."""
    answer_cost = np.asarray(PRIMITIVE_COSTS, dtype=np.float32)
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


def train_classifier(table, fold, seed, epochs=300, lr=3e-3):
    """Train the classifier on the training tables of `fold` and score it on
    the test tables.

    The checkpoint with the best validation reward is kept, as for the agent.
    Returns `{benchmark: metrics}`, with "all" for the whole test split.
    """
    torch.manual_seed(seed)
    split = split_indices(table, fold)
    x = table.features.astype(np.float32)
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
        """The primitive chosen for each of `items` (never identity)."""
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
            reward = score(table, split["val"], predict(split["val"]))["reward"]
            if reward > best_reward:
                best_reward = reward
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    test = split["test"]
    results = {"all": score(table, test, predict(test))}
    if len(table.benchmark_names) > 1:
        for b, name in enumerate(table.benchmark_names):
            items = test[table.benchmark[test] == b]
            results[name] = score(table, items, predict(items))
    return results


def main():
    """Train one classifier per fold and seed and write `classifier.csv`."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", default="general")
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    args = parser.parse_args()
    torch.set_num_threads(1)

    table = load_table(args.dataset)
    rows = []
    for fold in args.folds:
        for seed in args.seeds:
            for benchmark, metrics in train_classifier(table, fold, seed).items():
                rows.append({"dataset": args.dataset, "method": "classifier", "fold": fold,
                             "seed": seed, "benchmark": benchmark, **metrics})
    selected = [r for r in rows if r["benchmark"] == "all"]
    print(f"classifier accuracy {np.mean([r['accuracy'] for r in selected]):.4f} "
          f"±{np.std([r['accuracy'] for r in selected]):.4f}  "
          f"cost {np.mean([r['avg_cost'] for r in selected]):.4f}  "
          f"LLM rate {np.mean([r['llm_rate'] for r in selected]):.4f}")

    out = results_dir(args.dataset) / "classifier.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"written to {out}")


if __name__ == "__main__":
    main()
