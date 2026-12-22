"""What the drivers of the third-party matchers share.

Every method is run on the same column pairs as the agent
(`data/datasets/<benchmark>.json`) and makes one decision per item, where an
item is a unique source value of a column pair that has a gold match (the
items of `selector/precompute.py`). A method that returns no target for a
value (an abstention) is counted as wrong.

    materialize   one folder per column pair, written by each driver
    predictions   other_matchers/predictions/<method>/<benchmark>.csv, one row
                  per item (kept in git, so the scores can be recomputed
                  without running the method again)
    scores        results/other_matchers.csv, one row per method,
                  fold and benchmark, on the test tables of the same folds as
                  the agent (benchmark "all" is the whole test split)

The third-party methods are not trained on our data, so the folds are used
only to score them on exactly the values the agent is tested on.
"""

import csv
import json
import re
from pathlib import Path

import numpy as np

from selector.data import POOLS, load_items, load_table, results_dir, split_indices

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "data" / "datasets"
WORK_DIR = ROOT / "other_matchers" / "_work"  # inputs and raw outputs, not in git
PREDICTION_DIR = ROOT / "other_matchers" / "predictions"

PREDICTION_HEADER = ["column", "table", "source_value", "predicted_value", "correct",
                     "llm_requests"]
SCORE_HEADER = ["dataset", "fold", "benchmark", "method", "n_items", "accuracy",
                "coverage", "precision_answered", "llm_requests_per_value"]


def load_columns(benchmark):
    """The column pairs of a benchmark, as stored in `data/datasets/`."""
    with open(DATASET_DIR / f"{benchmark}.json", encoding="utf-8") as f:
        return json.load(f)


def unique(values):
    """The values as strings, in order, without duplicates."""
    seen, out = set(), []
    for value in values:
        text = str(value)
        if text not in seen:
            seen.add(text)
            out.append(text)
    return out


def table_id(index, column):
    """Folder name of a column pair: its index and a file-safe table name."""
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(column.get("table", ""))).strip("._")
    return f"{index:03d}_{name or 'table'}"


def gold_by_source(column):
    """{source value: [valid gold values]}, in the order of the gold mappings."""
    golds = {}
    for mapping in column["gold_mappings"]:
        golds.setdefault(str(mapping["source_value"]), []).append(str(mapping["gold_value"]))
    return golds


def write_csv(path, header, rows):
    """Write `rows` under `header` to `path`, creating its folder."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def column_predictions(index, column, predicted, llm_requests=0.0):
    """Prediction rows of one column pair.

    `predicted` maps a source value to the target the method returned ("" or
    missing = abstained). `llm_requests` is the number of LLM requests the
    method spent on this column pair; it is shared equally among its items.
    """
    golds = gold_by_source(column)
    per_item = llm_requests / len(golds) if golds else 0.0
    rows = []
    for source, valid in golds.items():
        prediction = predicted.get(source, "") or ""
        rows.append({
            "column": index,
            "table": column.get("table", str(index)),
            "source_value": source,
            "predicted_value": prediction,
            "correct": int(prediction != "" and prediction in valid),
            "llm_requests": round(per_item, 4),
        })
    return rows


def write_predictions(method, benchmark, rows):
    """Write the predictions of `method` on `benchmark` and return the path."""
    path = PREDICTION_DIR / method / f"{benchmark}.csv"
    write_csv(path, PREDICTION_HEADER, [[row[key] for key in PREDICTION_HEADER] for row in rows])
    return path


def read_predictions(method, benchmark):
    """The saved predictions of `method` on `benchmark` (a list of dict rows),
    or None if it has not been run.
    """
    path = PREDICTION_DIR / method / f"{benchmark}.csv"
    if not path.is_file():
        return None
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _aligned(method, benchmark):
    """Per item of `benchmark`, in the order of the outcome table: whether the
    method was right, whether it answered, and its LLM requests."""
    rows = read_predictions(method, benchmark)
    if rows is None:
        return None
    by_item = {(int(row["column"]), row["source_value"]): row for row in rows}
    items = load_items(benchmark)["items"]
    correct = np.zeros(len(items), dtype=bool)
    answered = np.zeros(len(items), dtype=bool)
    requests = np.zeros(len(items), dtype=np.float64)
    missing = 0
    for i, item in enumerate(items):
        row = by_item.get((int(item["column"]), str(item["source"])))
        if row is None:  # the column pair was not run (partial run or failure)
            missing += 1
            continue
        correct[i] = row["correct"] == "1"
        answered[i] = row["predicted_value"] != ""
        requests[i] = float(row["llm_requests"])
    return correct, answered, requests, missing


def _metrics(correct, answered, requests):
    """Accuracy over all values, coverage (share answered), precision on the
    answered values and LLM requests per value.
    """
    n = len(correct)
    return {
        "n_items": n,
        "accuracy": float(correct.mean()) if n else 0.0,
        "coverage": float(answered.mean()) if n else 0.0,
        "precision_answered": float(correct[answered].mean()) if answered.any() else 0.0,
        "llm_requests_per_value": float(requests.mean()) if n else 0.0,
    }


def score(method, dataset="general", n_folds=5):
    """Score `method` on the test tables of every fold and update
    `results/other_matchers.csv` (its earlier rows are replaced).

    Benchmarks without predictions are skipped; the pooled row ("all") is
    written only when every benchmark of the dataset has been run in full.
    """
    names = POOLS.get(dataset, dataset.split("+"))
    table = load_table(dataset)
    correct = np.zeros(table.n_items, dtype=bool)
    answered = np.zeros(table.n_items, dtype=bool)
    requests = np.zeros(table.n_items, dtype=np.float64)
    complete = []
    for b, name in enumerate(names):
        aligned = _aligned(method, name)
        if aligned is None:
            print(f"  {method}: no predictions for {name}, skipped")
            continue
        where = np.flatnonzero(table.benchmark == b)
        correct[where], answered[where], requests[where], missing = aligned
        if missing:
            print(f"  {method}: {missing} items of {name} have no prediction "
                  f"(counted as wrong); the pooled row is not written")
        else:
            complete.append(b)

    rows = []
    for fold in range(n_folds):
        test = split_indices(table, fold, n_folds)["test"]
        subsets = {names[b]: test[table.benchmark[test] == b] for b in complete}
        if len(complete) == len(names):
            subsets = {"all": test, **subsets}
        for benchmark, items in subsets.items():
            metrics = _metrics(correct[items], answered[items], requests[items])
            rows.append({"dataset": dataset, "fold": fold, "benchmark": benchmark,
                         "method": method, **metrics})

    path = results_dir(dataset) / "other_matchers.csv"
    kept = []
    if path.is_file():
        with open(path, newline="", encoding="utf-8") as f:
            kept = [row for row in csv.DictReader(f) if row["method"] != method]
    write_csv(path, SCORE_HEADER,
              [[row[key] for key in SCORE_HEADER] for row in kept + rows])

    for benchmark in dict.fromkeys(row["benchmark"] for row in rows):
        selected = [row for row in rows if row["benchmark"] == benchmark]
        print(f"  {method:<22} {benchmark:<7} "
              f"accuracy {np.mean([r['accuracy'] for r in selected]):.4f} "
              f"±{np.std([r['accuracy'] for r in selected]):.4f}  "
              f"coverage {np.mean([r['coverage'] for r in selected]):.4f}  "
              f"LLM requests/value {np.mean([r['llm_requests_per_value'] for r in selected]):.2f}")
    print(f"  written to {path}")
    return rows
