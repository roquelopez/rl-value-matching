"""Run AutoFJ on one materialized table (left.csv / right.csv / gt.csv).

Executed by other_matchers/autofj/driver.py as a subprocess in the `autofj` conda env
(AUTOFJ_PYTHON), one process per column pair, so that AutoFJ's pins
stay separate from this
repository's. It imports the unmodified AutoFJ from the fork's src/ and only
reads its inputs and writes its outputs:

    <out-dir>/joins.csv             id_l,value_l,id_r,value_r (AutoFJ's result)
    <out-dir>/selected_config.json  AutoFJ's selected column weights / join configs
    <out-dir>/metrics.json          status, sizes, pair-level P/R/F1 vs gt.csv, runtime

The tables are read as strings (no NaN, no numeric inference) so the values
AutoFJ sees are exactly the dataset's values.
"""

import argparse
import json
import os
import sys
import time
import traceback

import pandas as pd

AUTOFJ_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "repo", "src")


def read_table(path):
    """Read a CSV with every cell as a string (no NaN conversion)."""
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")


def pair_metrics(joins, gt):
    """Precision, recall and F1 of the joined (left id, right id) pairs
    against the gold pairs.
    """
    pred = set(zip(joins["id_l"].astype(str), joins["id_r"].astype(str)))
    gold = set(zip(gt["id_l"].astype(str), gt["id_r"].astype(str)))
    tp = len(pred & gold)
    precision = tp / len(pred) if pred else 0.0
    recall = tp / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "predicted_pairs": len(pred),
        "gold_pairs": len(gold),
        "true_positives": tp,
        "pair_precision": round(precision, 4),
        "pair_recall": round(recall, 4),
        "pair_f1": round(f1, 4),
    }


def main():
    """Join the two tables of `--table-dir` with Auto-FuzzyJoin and write
    `joins.csv` and `metrics.json` to `--out-dir`.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--table-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--precision-target", type=float, default=0.9)
    parser.add_argument("--join-function-space", default="autofj_sm")
    parser.add_argument("--distance-threshold-space", type=int, default=50)
    parser.add_argument("--column-weight-space", type=int, default=10)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    sys.path.insert(0, AUTOFJ_SRC)
    from autofj import AutoFJ  # noqa: E402

    left = read_table(os.path.join(args.table_dir, "left.csv"))
    right = read_table(os.path.join(args.table_dir, "right.csv"))
    gt = read_table(os.path.join(args.table_dir, "gt.csv"))
    print(f"left={len(left)} right={len(right)} gold_pairs={len(gt)}")

    metrics = {
        "status": "failed",
        "n_left": len(left),
        "n_right": len(right),
        "precision_target": args.precision_target,
        "join_function_space": args.join_function_space,
        "distance_threshold_space": args.distance_threshold_space,
        "column_weight_space": args.column_weight_space,
    }
    start = time.perf_counter()
    try:
        autofj = AutoFJ(
            precision_target=args.precision_target,
            join_function_space=args.join_function_space,
            distance_threshold_space=args.distance_threshold_space,
            column_weight_space=args.column_weight_space,
            n_jobs=args.n_jobs,
            verbose=True,
        )
        result = autofj.join(left, right, id_column="id")
        joins = result[["id_l", "value_l", "id_r", "value_r"]].drop_duplicates().reset_index(drop=True)
        joins.to_csv(os.path.join(args.out_dir, "joins.csv"), index=False, encoding="utf-8")
        with open(os.path.join(args.out_dir, "selected_config.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "selected_column_weights": getattr(autofj, "selected_column_weights", None),
                    "selected_join_configs": [list(c) for c in (getattr(autofj, "selected_join_configs", None) or [])],
                },
                f,
                indent=2,
                ensure_ascii=False,
                default=str,
            )
        metrics.update(pair_metrics(joins, gt))
        metrics["n_joins"] = len(joins)
        metrics["status"] = "ok"
    except Exception as exc:  # recorded, the driver reports it
        metrics["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    metrics["runtime_seconds"] = round(time.perf_counter() - start, 3)
    with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"status={metrics['status']} time={metrics['runtime_seconds']}s")
    return 0 if metrics["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
