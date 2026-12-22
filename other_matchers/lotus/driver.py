"""LOTUS semantic operators (Patel et al., 2024) on the benchmarks of the report.

    python -m other_matchers.lotus.driver --datasets wt --limit 3    # smoke test
    python -m other_matchers.lotus.driver                            # all four benchmarks
    python -m other_matchers.lotus.driver --method sem_sim_join      # embeddings only, no LLM
    python -m other_matchers.lotus.driver --resume                   # continue a run
    python -m other_matchers.lotus.driver --score-only               # only recompute the scores

LOTUS is the LLM-based baseline: every value is decided by an LLM. It is
zero-shot (no labels are used). Per benchmark:

  1. every column pair is written to `other_matchers/_work/lotus/data/` as
     source.csv (the unique source values) and target.csv (the vocabulary);
  2. `runner.py` runs LOTUS (the fork in `repo/`, installed in the `lotus`
     conda env) once per column pair with one of its methods:
       topk_verify   (default) LOTUS retrieves the --top-k nearest targets of a
                     source value by embedding similarity and its `sem_filter`
                     asks the LLM about each pair; the best-ranked pair the LLM
                     accepts is the answer;
       sem_join      LOTUS's semantic join with its cascade (--no-cascade: the
                     LLM judges every source x target pair);
       sem_sim_join  embedding retrieval only, no LLM;
  3. the answers become one prediction per source value ("" when the LLM
     accepted no candidate; counted as wrong), saved with the number of LLM
     requests to `other_matchers/predictions/<label>/<benchmark>.csv`.

The predictions are then scored on the test tables of the agent's folds
(`other_matchers/common.py`) into `results/other_matchers.csv`.

THE LLM METHODS CALL A PAID API. `topk_verify` with k = 5 sends up to five
requests per source value: about 170,000 requests for the four benchmarks.
The model is set with --lm-model (any litellm model string; the provider's
API key must be in the environment, see `runner.py`). The default is the model
that answered the `llm` primitive, so that the two are comparable.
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
PYTHON = os.getenv("LOTUS_PYTHON", "/opt/miniconda3/envs/lotus/bin/python")
WORK = common.WORK_DIR / "lotus"


def method_label(args):
    """Name of the run in the predictions folder and in the score table."""
    if args.method == "sem_sim_join":
        label = "lotus_sem_sim_join"
    elif args.method == "topk_verify":
        label = f"lotus_top{args.top_k}_verify"
    else:
        label = "lotus_sem_join_full" if args.no_cascade else "lotus_sem_join"
    return f"{label}_{args.tag}" if args.tag else label


def materialize(benchmark, index, column):
    """source.csv and target.csv, both with the columns id,value."""
    sources = common.unique(column["source_values"])
    targets = common.unique(column["target_values"])
    for source, valid in common.gold_by_source(column).items():
        if source not in sources:
            sources.append(source)
        targets.extend(value for value in valid if value not in targets)
    folder = WORK / "data" / benchmark / common.table_id(index, column)
    common.write_csv(folder / "source.csv", ["id", "value"],
                     [[f"S{k}", v] for k, v in enumerate(sources)])
    common.write_csv(folder / "target.csv", ["id", "value"],
                     [[f"T{k}", v] for k, v in enumerate(targets)])
    return folder


def read_metrics(out_dir):
    """The `metrics.json` of one column pair, or `{}` if it has none."""
    path = out_dir / "metrics.json"
    if not path.is_file():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def is_done(out_dir):
    """True if the runner finished this column pair and wrote its predictions."""
    return read_metrics(out_dir).get("status") == "ok" and (out_dir / "predictions.csv").is_file()


def run_table(data_dir, out_dir, column, args):
    """Run LOTUS on one column pair in its own conda environment; the output
    goes to `out_dir`. Returns whether it succeeded.
    """
    if out_dir.is_dir():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    command = [
        PYTHON, str(RUNNER), "--table-dir", str(data_dir), "--out-dir", str(out_dir),
        "--method", args.method, "--top-k", str(args.top_k),
        "--source-column", str(column.get("source_column", "source")),
        "--target-column", str(column.get("target_column", "target")),
        "--lm-model", args.lm_model, "--lm-temperature", args.lm_temperature,
        "--llm-batch-size", str(args.llm_batch_size),
        "--embedding-model", args.embedding_model, "--seed", str(args.seed),
    ]
    if args.no_cascade:
        command.append("--no-cascade")
    if args.max_pairs:
        command += ["--max-pairs", str(args.max_pairs)]
    with open(out_dir / "run.log", "w", encoding="utf-8") as log:
        subprocess.run(command, cwd=common.ROOT, stdout=log, stderr=subprocess.STDOUT,
                       env=dict(os.environ, PYTHONUNBUFFERED="1",
                                TOKENIZERS_PARALLELISM="false"))
    return is_done(out_dir)


def read_answers(out_dir):
    """{source value: the target LOTUS picked}."""
    answers = {}
    with open(out_dir / "predictions.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            answers.setdefault(row["source_value"], row["predicted_value"])
    return answers


def run_benchmark(benchmark, label, args):
    """Run every column pair of `benchmark` (the first `args.limit`, if set)
    and write its predictions under `label`. The values of a pair that
    fails are counted as wrong.
    """
    columns = common.load_columns(benchmark)
    selected = list(enumerate(columns))[: args.limit]
    rows, failed, requests, start = [], [], 0, time.time()
    for n, (index, column) in enumerate(selected, 1):
        data_dir = materialize(benchmark, index, column)
        out_dir = WORK / "outputs" / label / benchmark / data_dir.name
        if args.resume and is_done(out_dir):
            status = "done (resume)"
        else:
            status = "ok" if run_table(data_dir, out_dir, column, args) else "FAILED"
        metrics = read_metrics(out_dir)
        column_requests = int(metrics.get("lm_requests") or 0)
        requests += column_requests
        print(f"[{benchmark} {n}/{len(selected)} {time.time() - start:5.0f}s] "
              f"{data_dir.name}: {status}, {column_requests} LLM requests", flush=True)
        if status == "FAILED":
            failed.append(data_dir.name)  # its values are counted as wrong
        answers = read_answers(out_dir) if is_done(out_dir) else {}
        rows.extend(common.column_predictions(index, column, answers, column_requests))
    path = common.write_predictions(label, benchmark, rows)
    print(f"{benchmark}: {len(rows)} predictions, {requests} LLM requests, written to {path}"
          + (f"; {len(failed)} column pairs failed: {failed}" if failed else ""))


def main():
    """Run the requested benchmarks, then score the method on the test tables."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--datasets", nargs="+", default=common.POOLS["general"])
    parser.add_argument("--method", default="topk_verify",
                        choices=("topk_verify", "sem_join", "sem_sim_join"))
    parser.add_argument("--top-k", type=int, default=5, help="topk_verify: candidates per value")
    parser.add_argument("--no-cascade", action="store_true",
                        help="sem_join: the LLM judges every pair")
    parser.add_argument("--max-pairs", type=int, default=None,
                        help="sem_join: skip column pairs with more source x target pairs")
    parser.add_argument("--lm-model", default="openai/@vertexai/anthropic.claude-sonnet-5-5",
                        help="litellm model string")
    parser.add_argument("--lm-temperature", default="auto")
    parser.add_argument("--llm-batch-size", type=int, default=8, help="concurrent LLM requests")
    parser.add_argument("--embedding-model", default="intfloat/e5-base-v2")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--tag", default=None, help="suffix of the method label")
    parser.add_argument("--limit", type=int, default=None, help="only the first N column pairs")
    parser.add_argument("--resume", action="store_true", help="keep finished column pairs")
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    label = method_label(args)

    if not args.score_only:
        if not Path(PYTHON).is_file():
            sys.exit(f"LOTUS python not found: {PYTHON} (see other_matchers/README.md "
                     f"or set LOTUS_PYTHON)")
        for benchmark in args.datasets:
            run_benchmark(benchmark, label, args)
    common.score(label)


if __name__ == "__main__":
    main()
