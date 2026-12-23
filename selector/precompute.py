"""Run every primitive once on every value and store the outcomes.

Training an RL agent needs millions of environment steps, and a step that
really ran a matcher (or an LLM) would make that impossible. The outcome of a
primitive on a value never changes, though, so it is computed once here and
the environment (`selector/env.py`) only replays it.

    python -m selector.precompute --datasets wt ss autofj kbwt

The LLM primitive answers from its cache (`data/llm_answers/`), which covers
the shipped benchmarks. For a new dataset, `--live-llm` asks the LLM about the
values the cache does not cover and adds the answers to the cache.

Writes, per dataset, to `data/outcomes/`:

    <name>.npz         arrays, one row per item (= unique source value of a column)
        features  [n, F]  gold-free features (selector/features.py)
        conf      [n, P]  confidence each primitive reported (-1 = abstain)
        has_cand  [n, P]  whether the primitive returned a candidate
        correct   [n, P]  whether that candidate is a gold match (reward only)
        cand_id   [n, P]  id of the candidate within the item (-1 = none); two
                          primitives that return the same string share an id
        column    [n]     column-pair index
        group     [n]     table index, the unit of the data split
    <name>_items.json  the same items as readable records (strings, predictions)
"""

import argparse
import json
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from selector.features import FEATURE_NAMES, compute_features
from selector.primitives import PRIMITIVE_NAMES, LLMPrimitive, build_primitives

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "data" / "datasets"
LLM_DIR = ROOT / "data" / "llm_answers"
OUTCOME_DIR = ROOT / "data" / "outcomes"

_llm_answers = None
_live_llm = False


def _init_worker(llm_path, live_llm):
    """Worker set-up: one torch thread, and the cached LLM answers loaded once."""
    global _llm_answers, _live_llm
    import torch

    torch.set_num_threads(1)
    _llm_answers = LLMPrimitive.load_answers(llm_path) if llm_path.exists() else {}
    _live_llm = live_llm


def _process_column(job):
    """All items of one column pair (features and every primitive's outcome),
    and the LLM answers that were not in the cache (empty unless `--live-llm`).
    """
    column_index, column = job
    source_values = column["source_values"]
    target_values = column["target_values"]

    # One item per unique source value. A source may have several valid golds
    # (one-to-many mappings); any of them counts as a correct match.
    golds = {}
    for mapping in column["gold_mappings"]:
        golds.setdefault(mapping["source_value"], []).append(mapping["gold_value"])

    primitives = build_primitives(
        source_values,
        target_values,
        _llm_answers,
        column.get("source_column", "source"),
        column.get("target_column", "target"),
        live_llm=_live_llm,
    )
    records = []
    for source, valid_golds in golds.items():
        predictions, confidences = [], []
        for primitive in primitives:
            candidate, confidence = primitive.match(source)
            predictions.append(candidate)
            confidences.append(confidence)
        records.append(
            {
                "column": column_index,
                "table": column.get("table", str(column_index)),
                "source_column": column.get("source_column", ""),
                "target_column": column.get("target_column", ""),
                "n_targets": len(target_values),
                "source": source,
                "golds": valid_golds,
                "predictions": predictions,
                "confidences": confidences,
                "features": compute_features(
                    source, target_values, column.get("llm_features")
                ),
            }
        )
    return records, primitives[-1].new_answers


def precompute(name, workers, live_llm=False):
    """Run every primitive on every source value of benchmark `name` and write
    the outcome table (`<name>.npz`) and its item list (`<name>_items.json`) to
    `data/outcomes/`. With `live_llm`, values the LLM cache does not cover are
    sent to the LLM and the cache file is updated.
    """
    with open(DATASET_DIR / f"{name}.json") as f:
        columns = json.load(f)
    llm_path = LLM_DIR / f"{name}.json"

    start = time.time()
    jobs = list(enumerate(columns))
    records, new_answers = [], {}
    with get_context("spawn").Pool(
        workers, initializer=_init_worker, initargs=(llm_path, live_llm)
    ) as pool:
        for done, (column_records, column_answers) in enumerate(
            pool.imap(_process_column, jobs), 1
        ):
            records.extend(column_records)
            new_answers.update(column_answers)
            if done % 20 == 0 or done == len(jobs):
                print(f"  {name}: {done}/{len(jobs)} columns, {len(records)} items")

    if new_answers:
        answers = LLMPrimitive.load_answers(llm_path) if llm_path.exists() else {}
        answers.update(new_answers)
        LLM_DIR.mkdir(parents=True, exist_ok=True)
        LLMPrimitive.save_answers(answers, llm_path)
        print(f"  {name}: {len(new_answers)} new LLM answers -> {llm_path}")

    tables = sorted({r["table"] for r in records})
    n, n_prim = len(records), len(PRIMITIVE_NAMES)
    conf = np.array([r["confidences"] for r in records], dtype=np.float32)
    has_cand = np.array(
        [[p is not None for p in r["predictions"]] for r in records], dtype=bool
    )
    correct = np.array(
        [[p is not None and p in set(r["golds"]) for p in r["predictions"]] for r in records],
        dtype=bool,
    )
    cand_id = np.full((n, n_prim), -1, dtype=np.int32)
    for i, r in enumerate(records):
        ids = {}
        for p, prediction in enumerate(r["predictions"]):
            if prediction is not None:
                cand_id[i, p] = ids.setdefault(str(prediction), len(ids))
    assert conf.shape == (n, n_prim)

    OUTCOME_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUTCOME_DIR / f"{name}.npz",
        features=np.array([r["features"] for r in records], dtype=np.float32),
        conf=conf,
        has_cand=has_cand,
        correct=correct,
        cand_id=cand_id,
        column=np.array([r["column"] for r in records], dtype=np.int32),
        group=np.array([tables.index(r["table"]) for r in records], dtype=np.int32),
    )
    for r in records:
        del r["features"]
    with open(OUTCOME_DIR / f"{name}_items.json", "w") as f:
        json.dump(
            {
                "primitive_names": PRIMITIVE_NAMES,
                "feature_names": FEATURE_NAMES,
                "group_names": tables,
                "items": records,
            },
            f,
        )

    print(f"{name}: {n} items, {len(columns)} columns, {len(tables)} groups "
          f"({time.time() - start:.0f}s)")
    for i, primitive in enumerate(PRIMITIVE_NAMES):
        print(f"  {primitive:<11} accuracy alone = {correct[:, i].mean():.4f}")
    print(f"  any primitive correct (oracle) = {correct.any(axis=1).mean():.4f}")


def main():
    """Precompute the outcome tables of the requested benchmarks."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--datasets", nargs="+", default=["wt", "ss", "autofj", "kbwt"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--live-llm",
        action="store_true",
        help="call the LLM for values data/llm_answers/ does not cover (needs an "
        "API key; without it those values count as an abstain)",
    )
    args = parser.parse_args()
    for name in args.datasets:
        precompute(name, args.workers, args.live_llm)


if __name__ == "__main__":
    main()
