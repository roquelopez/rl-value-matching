"""Auto-FuzzyJoin (Li et al., SIGMOD 2021) on the benchmarks of the report.

    python -m other_matchers.autofj.driver                      # all four benchmarks
    python -m other_matchers.autofj.driver --datasets wt --limit 3   # smoke test
    python -m other_matchers.autofj.driver --resume             # continue a run
    python -m other_matchers.autofj.driver --score-only         # only recompute the scores

AutoFJ is unsupervised: it uses no labels and no LLM. Per benchmark:

  1. every column pair is written to `other_matchers/_work/autofj/data/` as
     AutoFJ's two tables. AutoFJ joins many-to-one (every right record joins
     at most one left record, and the left table is the reference), so the
     target vocabulary is the LEFT table and the unique source values are the
     RIGHT table;
  2. `runner.py` runs the unmodified AutoFJ of `repo/` once per column pair,
     in the `autofj` conda env, with the defaults of its paper (precision
     target 0.9, the `autofj_sm` join-function space, 50 distance thresholds);
  3. the joins become one prediction per source value ("" when AutoFJ joined
     none: it abstains to meet its precision target, and an abstention counts
     as wrong), saved to `other_matchers/predictions/autofj/<benchmark>.csv`.

The predictions are then scored on the test tables of the agent's folds
(`other_matchers/common.py`) into `results/other_matchers.csv`.
"""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from other_matchers import common

HERE = Path(__file__).resolve().parent
RUNNER = HERE / "runner.py"
REPO = HERE / "repo"
PYTHON = os.getenv("AUTOFJ_PYTHON", "/opt/miniconda3/envs/autofj/bin/python")
METHOD = "autofj"
WORK = common.WORK_DIR / METHOD


def materialize(benchmark, index, column):
    """left.csv (targets), right.csv (sources), gt.csv (gold pairs)."""
    left = common.unique(column["target_values"])
    right = common.unique(column["source_values"])
    golds = common.gold_by_source(column)
    for source, valid in golds.items():  # gold values are always joinable
        if source not in right:
            right.append(source)
        left.extend(value for value in valid if value not in left)
    left_id = {value: f"L{k}" for k, value in enumerate(left)}
    right_id = {value: f"R{k}" for k, value in enumerate(right)}

    folder = WORK / "data" / benchmark / common.table_id(index, column)
    common.write_csv(folder / "left.csv", ["id", "value"], [[left_id[v], v] for v in left])
    common.write_csv(folder / "right.csv", ["id", "value"], [[right_id[v], v] for v in right])
    common.write_csv(folder / "gt.csv", ["id_l", "id_r"],
                     [[left_id[g], right_id[s]] for s, valid in golds.items() for g in valid])
    return folder


def is_done(out_dir):
    """True if the runner finished this column pair and wrote its joins."""
    metrics = out_dir / "metrics.json"
    if not metrics.is_file() or not (out_dir / "joins.csv").is_file():
        return False
    with open(metrics, encoding="utf-8") as f:
        return json.load(f).get("status") == "ok"


def run_table(data_dir, out_dir, args):
    """Run Auto-FuzzyJoin on one column pair in its own conda environment;
    the output goes to `out_dir`. Returns whether it succeeded.
    """
    if out_dir.is_dir():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    command = [
        PYTHON, str(RUNNER), "--table-dir", str(data_dir), "--out-dir", str(out_dir),
        "--precision-target", str(args.precision_target),
        "--join-function-space", args.join_function_space,
        "--distance-threshold-space", str(args.distance_threshold_space),
        "--n-jobs", str(args.n_jobs),
    ]
    with open(out_dir / "run.log", "w", encoding="utf-8") as log:
        subprocess.run(command, cwd=common.ROOT, stdout=log, stderr=subprocess.STDOUT,
                       env=dict(os.environ, PYTHONUNBUFFERED="1"))
    return is_done(out_dir)


def read_joins(out_dir):
    """{source value: the target AutoFJ joined it to}."""
    joined = {}
    with open(out_dir / "joins.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            joined.setdefault(row["value_r"], row["value_l"])
    return joined


def run_benchmark(benchmark, args):
    """Run every column pair of `benchmark` (the first `args.limit`, if set)
    and write its predictions. The values of a pair that fails are counted as wrong.
    """
    columns = common.load_columns(benchmark)
    selected = list(enumerate(columns))[: args.limit]
    rows, failed, start = [], [], time.time()
    for n, (index, column) in enumerate(selected, 1):
        data_dir = materialize(benchmark, index, column)
        out_dir = WORK / "outputs" / benchmark / data_dir.name
        if args.resume and is_done(out_dir):
            status = "done (resume)"
        else:
            status = "ok" if run_table(data_dir, out_dir, args) else "FAILED"
        print(f"[{benchmark} {n}/{len(selected)} {time.time() - start:5.0f}s] "
              f"{data_dir.name}: {status}", flush=True)
        if status == "FAILED":
            failed.append(data_dir.name)  # its values are counted as wrong
        joined = read_joins(out_dir) if is_done(out_dir) else {}
        rows.extend(common.column_predictions(index, column, joined))
    path = common.write_predictions(METHOD, benchmark, rows)
    print(f"{benchmark}: {len(rows)} predictions written to {path}"
          + (f"; {len(failed)} column pairs failed: {failed}" if failed else ""))


def main():
    """Run the requested benchmarks, then score the method on the test tables."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--datasets", nargs="+", default=common.POOLS["general"])
    parser.add_argument("--precision-target", type=float, default=0.9)
    parser.add_argument("--join-function-space", default="autofj_sm",
                        choices=("autofj_sm", "autofj_md", "autofj_lg"))
    parser.add_argument("--distance-threshold-space", type=int, default=50)
    parser.add_argument("--n-jobs", type=int, default=-1, help="CPU cores for AutoFJ")
    parser.add_argument("--limit", type=int, default=None, help="only the first N column pairs")
    parser.add_argument("--resume", action="store_true", help="keep finished column pairs")
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    if not args.score_only:
        if not Path(PYTHON).is_file():
            sys.exit(f"AutoFJ python not found: {PYTHON} (see other_matchers/README.md "
                     f"or set AUTOFJ_PYTHON)")
        if not (REPO / "src" / "autofj").is_dir():
            sys.exit("AutoFJ sources not found: run `git submodule update --init`")
        for benchmark in args.datasets:
            run_benchmark(benchmark, args)
    common.score(METHOD)


if __name__ == "__main__":
    main()
