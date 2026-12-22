"""One-off provenance script: slice the LLM answer cache of the parent project.

The `llm_knowledge_base` primitive was run once in the parent research project
(Claude Sonnet 5.5, batched per column, answers cached per value). This script
copies only the answers that belong to the datasets shipped here into
`data/llm_answers/<dataset>.json`, so that this repository reproduces every
result without an API key or a network call.

It is NOT needed to reproduce the experiments (its outputs are committed); it
only documents where `data/llm_answers/` came from.

    python -m tools.export_llm_answers --cache /path/to/llm_knowledge_base__claude-sonnet-5-5.json
"""

import argparse
import json
from pathlib import Path

from selector.primitives import llm_cache_key

ROOT = Path(__file__).resolve().parents[1]


def read_entry(entry):
    """(target, score) from a cache entry of any historical format."""
    if entry is None:
        return None, 0.0
    if isinstance(entry, dict):
        if "target" in entry:
            value = entry["target"]
            return value, (0.0 if value is None else float(entry.get("score", 1.0)))
        if "term" in entry:
            return entry["term"], float(entry.get("score", 1.0))
    return entry, 1.0


def main():
    """Copy the answers of the shipped datasets from the parent project's cache."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, help="parent project's LLM cache file")
    parser.add_argument("--datasets", nargs="+", default=["wt", "ss", "autofj", "kbwt"])
    args = parser.parse_args()

    with open(args.cache) as f:
        cache = json.load(f)

    for name in args.datasets:
        with open(ROOT / "data" / "datasets" / f"{name}.json") as f:
            columns = json.load(f)
        answers, missing = {}, 0
        for column in columns:
            sources = {m["source_value"] for m in column["gold_mappings"]}
            for source in sources:
                key = llm_cache_key(source, column["target_values"])
                if key not in cache:
                    missing += 1
                    continue
                target, score = read_entry(cache[key])
                answers[key] = {"target": target, "score": score}
        out = ROOT / "data" / "llm_answers" / f"{name}.json"
        with open(out, "w") as f:
            json.dump(answers, f)
        print(f"{name}: {len(answers)} answers written, {missing} missing -> {out}")


if __name__ == "__main__":
    main()
