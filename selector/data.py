"""Outcome tables (see `selector/precompute.py`) and the data split.

The split is by *group* (a GDC study, or a table in the other benchmarks):
the groups are dealt into `n_folds` folds, one fold is the test set, the next
one the validation set and the rest the training set. The agent is therefore
always evaluated on studies it never saw a value of.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

OUTCOME_DIR = Path(__file__).resolve().parents[1] / "data" / "outcomes"


@dataclass
class OutcomeTable:
    name: str
    features: np.ndarray  # [n, F] float32
    conf: np.ndarray  # [n, P] float32, -1 = abstain
    has_cand: np.ndarray  # [n, P] bool
    correct: np.ndarray  # [n, P] bool
    column: np.ndarray  # [n] int
    group: np.ndarray  # [n] int

    @property
    def n_items(self):
        return self.features.shape[0]

    @property
    def n_primitives(self):
        return self.conf.shape[1]

    @property
    def feature_dim(self):
        return self.features.shape[1]

    def cheapest_solver(self, costs):
        """Per item: index of the cheapest primitive that is correct, and its cost.

        Items no primitive solves get label `n_primitives` and cost 0. Ties go
        to the earlier (cheaper) primitive.
        """
        costs = np.asarray(costs, dtype=np.float32)
        masked = np.where(self.correct, costs[None, :], np.inf)
        label = masked.argmin(axis=1)
        solvable = self.correct.any(axis=1)
        label = np.where(solvable, label, self.n_primitives)
        min_cost = np.where(solvable, masked.min(axis=1), 0.0).astype(np.float32)
        return label, min_cost


def load_table(name, outcome_dir=OUTCOME_DIR):
    arrays = np.load(Path(outcome_dir) / f"{name}.npz")
    return OutcomeTable(name=name, **{key: arrays[key] for key in arrays.files})


def load_items(name, outcome_dir=OUTCOME_DIR):
    """Readable records of a table (strings, predictions) for error analysis."""
    with open(Path(outcome_dir) / f"{name}_items.json") as f:
        return json.load(f)


def group_folds(table, n_folds=5):
    """Fold of every group, balanced by number of items and deterministic.

    Groups are taken from the largest to the smallest and each goes to the
    fold that currently holds the fewest items.
    """
    groups, counts = np.unique(table.group, return_counts=True)
    order = sorted(zip(-counts, groups))
    fold_sizes = [0] * n_folds
    fold_of_group = {}
    for negative_count, group in order:
        fold = int(np.argmin(fold_sizes))
        fold_of_group[int(group)] = fold
        fold_sizes[fold] -= negative_count
    return fold_of_group


def split_indices(table, fold=0, n_folds=5):
    """Item indices of the train / val / test splits for one fold."""
    fold_of_group = group_folds(table, n_folds)
    item_fold = np.array([fold_of_group[int(g)] for g in table.group])
    test_fold = fold % n_folds
    val_fold = (fold + 1) % n_folds
    return {
        "train": np.flatnonzero((item_fold != test_fold) & (item_fold != val_fold)),
        "val": np.flatnonzero(item_fold == val_fold),
        "test": np.flatnonzero(item_fold == test_fold),
    }
