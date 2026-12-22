"""Outcome tables (see `selector/precompute.py`) and the data split.

The split is by *group* (a table of a benchmark): the groups are dealt
into `n_folds` folds, one fold is the test set, the next one the validation
set and the rest the training set. The agent is therefore always evaluated on
tables it never saw a value of.

Several benchmarks can be pooled into one table (`load_table("general")` or
`load_table("wt+ss")`); the folds are then built inside every benchmark, so
each fold holds a share of each of them.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTCOME_DIR = ROOT / "data" / "outcomes"

# Named pools of benchmarks. "general" is the dataset of the report: four
# public value-matching benchmarks from different domains.
POOLS = {"general": ["wt", "ss", "autofj", "kbwt"]}
DEFAULT_DATASET = "general"


def results_dir(dataset=DEFAULT_DATASET):
    """Where the results of `dataset` live: `results/` for the dataset of the
    report, `results/<dataset>/` for any other benchmark or pool."""
    root = ROOT / "results"
    return root if dataset == DEFAULT_DATASET else root / dataset


def figures_dir(dataset=DEFAULT_DATASET):
    """`figures/` for the dataset of the report, `figures/<dataset>/` otherwise."""
    root = ROOT / "figures"
    return root if dataset == DEFAULT_DATASET else root / dataset


@dataclass
class OutcomeTable:
    """What every primitive answered on every source value (the "items").

    One row per item, one column per primitive in `PRIMITIVE_NAMES` order. The
    environment replays these arrays; no primitive runs during training.
    """

    name: str
    features: np.ndarray  # [n, F] float32
    conf: np.ndarray  # [n, P] float32, -1 = abstain
    has_cand: np.ndarray  # [n, P] bool
    correct: np.ndarray  # [n, P] bool
    cand_id: np.ndarray  # [n, P] int, equal ids = same candidate string, -1 = none
    column: np.ndarray  # [n] int
    group: np.ndarray  # [n] int
    benchmark: np.ndarray = None  # [n] int, index into `benchmark_names`
    benchmark_names: tuple = ()

    @property
    def n_items(self):
        """Number of source values."""
        return self.features.shape[0]

    @property
    def n_primitives(self):
        """Number of primitives."""
        return self.conf.shape[1]

    @property
    def feature_dim(self):
        """Number of features per source value."""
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
    """One benchmark, a pool from `POOLS`, or several joined with "+"."""
    names = POOLS.get(name, name.split("+"))
    parts = [np.load(Path(outcome_dir) / f"{part}.npz") for part in names]
    arrays, column_offset, group_offset = {}, 0, 0
    keys = parts[0].files
    columns, groups = [], []
    for part in parts:  # column and group ids must stay unique across benchmarks
        columns.append(part["column"] + column_offset)
        groups.append(part["group"] + group_offset)
        column_offset += int(part["column"].max()) + 1
        group_offset += int(part["group"].max()) + 1
    for key in keys:
        arrays[key] = np.concatenate([part[key] for part in parts])
    arrays["column"], arrays["group"] = np.concatenate(columns), np.concatenate(groups)
    benchmark = np.concatenate(
        [np.full(len(part["column"]), i, dtype=np.int32) for i, part in enumerate(parts)]
    )
    return OutcomeTable(name=name, benchmark=benchmark, benchmark_names=tuple(names),
                        **arrays)


def load_items(name, outcome_dir=OUTCOME_DIR):
    """Readable records of a table (strings, predictions) for error analysis."""
    with open(Path(outcome_dir) / f"{name}_items.json") as f:
        return json.load(f)


def group_folds(table, n_folds=5):
    """Fold of every group, balanced by number of items and deterministic.

    Inside every benchmark, groups are taken from the largest to the smallest
    and each goes to the fold that currently holds the fewest items.
    """
    fold_of_group = {}
    for b in np.unique(table.benchmark):
        groups, counts = np.unique(table.group[table.benchmark == b], return_counts=True)
        fold_sizes = [0] * n_folds
        for negative_count, group in sorted(zip(-counts, groups)):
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
