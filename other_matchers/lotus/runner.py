"""Run LOTUS on one materialized column pair (source.csv / target.csv).

Executed by other_matchers/lotus/driver.py as a subprocess in the `lotus` conda env
(LOTUS_PYTHON; other_matchers/lotus/environment.yml), one process per column pair,
so LOTUS's pins (numpy < 2, sentence-transformers < 4) stay separate from this
repository's. It uses the unmodified LOTUS semantic operators from the fork under
other_matchers/lotus/repo (installed editable) and only reads its inputs and
writes its outputs:

    <out-dir>/predictions.csv   one row per source value: the target LOTUS
                                picked ("" when it picked none), its score,
                                rank among the candidates, candidate counts
    <out-dir>/candidates.csv    every (source, target) pair LOTUS looked at,
                                with the retrieval score and, for the LLM
                                methods, the LLM verdict and raw answer
    <out-dir>/metrics.json      status, sizes, config, LM usage (real spend
                                from LOTUS's LM stats: requests, prompt /
                                completion tokens), runtime split

Methods (--method), all LOTUS-native, one decision per source value:

  sem_sim_join   embedding retrieval only (sem_index + sem_sim_join, K=1):
                 the nearest target is the answer. No LLM.
  topk_verify    sem_sim_join with K=--top-k candidates per source, then
                 LOTUS's sem_filter asks the LLM, per candidate pair, whether
                 the join instruction holds; the answer is the best-ranked
                 candidate the LLM accepted, "" when it accepted none
                 (parse failures count as rejections, default=False). With
                 --top-k 1 this is the Top-1 retrieval + LLM verification
                 protocol of the fork's scripts/run_top1_llm_verify.py
                 (sem_filter verification mode).
  sem_join       LOTUS's semantic join operator: the LLM evaluates the join
                 instruction over source x target. By default with LOTUS's
                 join cascade (CascadeArgs: embedding-proxy scores,
                 importance-sampled LLM calibration, recall / precision
                 targets); --no-cascade is the exact join over every pair.
                 A source joined to several targets takes the one with the
                 highest embedding similarity. --max-pairs skips a column
                 whose source x target exceeds it (status "skipped").

The LLM goes through litellm, as LOTUS's LM always does. The model string
picks the provider: a gateway id
containing "@" (e.g. openai/@vertexai/anthropic.claude-sonnet-5-5, the
default, the same model that answered the `llm` primitive) or LOTUS_LLM_API_BASE routes through
the NYU Portkey gateway (PORTKEY_API_KEY required, model must start with
"openai/"); anything else is called directly with that provider's key
(OPENAI_API_KEY for "gpt-4o", ...). Embeddings are local
(SentenceTransformersRM; LOTUS's default model intfloat/e5-base-v2) and the
vector store is LOTUS's FaissVS.

The tables are read as strings (no NaN, no numeric inference) so the values
LOTUS sees are exactly the dataset's values.
"""

import argparse
import json
import os
import sys
import time
import traceback

# faiss-cpu and torch ship their own OpenMP runtimes; on macOS the FAISS
# search after a torch encode segfaults (exit 139) unless OpenMP is kept
# single-threaded. Must be set before either library is imported.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PORTKEY_API_BASE = (
    os.getenv("PORTKEY_API_BASE", "https://ai-gateway.apps.cloud.rt.nyu.edu/v1").strip()
    or "https://ai-gateway.apps.cloud.rt.nyu.edu/v1"
)

# The model that answered the `llm` primitive, through the gateway.
DEFAULT_LM_MODEL = "openai/@vertexai/anthropic.claude-sonnet-5-5"
# LOTUS's own default retrieval model (lotus.models.SentenceTransformersRM).
DEFAULT_EMBEDDING_MODEL = "intfloat/e5-base-v2"

# {source_column} / {target_column} are filled with the real column names;
# {source_value} / {target_value} are LOTUS's column placeholders (the
# context shows the pair as "[Source_value]: «...»" / "[Target_value]: «...»").
DEFAULT_JOIN_INSTRUCTION = (
    "{source_value} (a value of the column '{source_column}') and "
    "{target_value} (a value of the column '{target_column}') refer to the "
    "same real-world entity or value, allowing for a different format, "
    "spelling, abbreviation, language or unit."
)

SOURCE_COL = "source_value"
TARGET_COL = "target_value"


# --------------------------------------------------------------------------- #
#  configuration                                                                #
# --------------------------------------------------------------------------- #

def uses_gateway(model, api_base):
    """True if the model is reached through the Portkey gateway (its name
    contains "@") or through a custom API base.
    """
    return "@" in model or bool(api_base)


def resolve_temperature(arg, model, gateway):
    """`auto` omits the parameter for Anthropic models behind the gateway
    (Vertex rejects `temperature` for Claude Sonnet 5.5) and sends 0.0
    otherwise; `none` always omits it."""
    if arg == "auto":
        return None if (gateway and "anthropic" in model.lower()) else 0.0
    if arg == "none":
        return None
    return float(arg)


def build_lm(args):
    """The LOTUS language model for `--lm-model`, through the gateway or the
    provider API. Raises ValueError if the gateway key is missing.
    """
    from lotus.models import LM

    model = args.lm_model
    api_base = os.getenv("LOTUS_LLM_API_BASE", "").strip() or None
    gateway = uses_gateway(model, api_base)
    extra = {}
    if gateway:
        if not model.startswith("openai/"):
            raise ValueError(
                f"{model!r} goes through the gateway and must start with 'openai/' "
                "(litellm's OpenAI-compatible client; the gateway routes on the rest)"
            )
        key = os.getenv("PORTKEY_API_KEY", "").strip()
        if not key:
            raise ValueError("PORTKEY_API_KEY is not set (needed for the gateway model)")
        extra["api_base"] = api_base or PORTKEY_API_BASE
        extra["extra_headers"] = {"x-portkey-api-key": key, "x-portkey-provider": "openai"}

    temperature = resolve_temperature(args.lm_temperature, model, gateway)
    lm = LM(
        model=model,
        temperature=0.0 if temperature is None else temperature,
        max_tokens=args.lm_max_tokens,
        max_batch_size=args.llm_batch_size,
        max_retries=args.max_retries,
        retry_backoff_seconds=args.retry_backoff_seconds,
        **extra,
    )
    if temperature is None:
        lm.kwargs.pop("temperature", None)
    if gateway:
        # The gateway expects the classic `max_tokens`; LOTUS sends
        # `max_completion_tokens` by default.
        budget = lm.kwargs.pop("max_completion_tokens", None)
        if budget is not None:
            lm.kwargs["max_tokens"] = budget
    config = {
        "lm_model": model,
        "lm_api_base": extra.get("api_base"),
        "lm_temperature": temperature,
        "lm_max_tokens": lm.max_tokens,
        "llm_batch_size": lm.max_batch_size,
        "max_retries": args.max_retries,
    }
    return lm, config


def build_rm(args):
    """The local sentence-transformers retriever, with optional query and
    passage prefixes.
    """
    from lotus.models import SentenceTransformersRM

    class PrefixedRM(SentenceTransformersRM):
        """Optional asymmetric query / passage prefixes (e5: "query: " /
        "passage: ", bge: "Represent this sentence: " / ""). LOTUS embeds the
        indexed (target) side through __call__ and the query (source) side
        through convert_query_to_query_vector."""

        def __init__(self, *a, query_prefix="", passage_prefix="", **kw):
            """Same arguments as the parent class, plus the two prefixes."""
            super().__init__(*a, **kw)
            self.query_prefix = query_prefix
            self.passage_prefix = passage_prefix

        def __call__(self, docs):
            """Embed the indexed (target) values, with the passage prefix."""
            if self.passage_prefix:
                docs = [self.passage_prefix + str(d) for d in docs]
            return super().__call__(docs)

        def convert_query_to_query_vector(self, queries):
            """Embed the query (source) values, with the query prefix."""
            if self.query_prefix and not isinstance(queries, np.ndarray):
                if isinstance(queries, pd.Series):
                    queries = queries.tolist()
                elif isinstance(queries, str):
                    queries = [queries]
                queries = [self.query_prefix + str(q) for q in queries]
            return super().convert_query_to_query_vector(queries)

    rm = PrefixedRM(
        model=args.embedding_model,
        max_batch_size=args.embedding_batch_size,
        normalize_embeddings=True,
        device=args.embedding_device or None,
        query_prefix=args.query_prefix,
        passage_prefix=args.passage_prefix,
    )
    config = {
        "embedding_model": args.embedding_model,
        "embedding_query_prefix": args.query_prefix,
        "embedding_passage_prefix": args.passage_prefix,
    }
    return rm, config


def lm_usage(lm):
    """Request, token, cache, retry and cost counters of `lm` (zeros if None)."""
    if lm is None:
        return {
            "lm_requests": 0, "lm_prompt_tokens": 0, "lm_completion_tokens": 0,
            "lm_virtual_prompt_tokens": 0, "lm_virtual_completion_tokens": 0,
            "lm_cache_hits": 0, "lm_retry_attempts": 0, "lm_retryable_failures": 0,
            "lm_fatal_failures": 0, "lm_total_cost": 0.0,
        }
    s = lm.stats
    return {
        "lm_requests": int(s.physical_requests),
        "lm_prompt_tokens": int(s.physical_usage.prompt_tokens),
        "lm_completion_tokens": int(s.physical_usage.completion_tokens),
        "lm_virtual_prompt_tokens": int(s.virtual_usage.prompt_tokens),
        "lm_virtual_completion_tokens": int(s.virtual_usage.completion_tokens),
        "lm_cache_hits": int(s.cache_hits),
        "lm_retry_attempts": int(s.retry_attempts),
        "lm_retryable_failures": int(s.retryable_failures),
        "lm_fatal_failures": int(s.fatal_failures),
        "lm_total_cost": float(s.physical_usage.total_cost),
    }


# --------------------------------------------------------------------------- #
#  methods                                                                      #
# --------------------------------------------------------------------------- #

def read_table(path):
    """Read a CSV with every cell as a string (no NaN conversion)."""
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")


def retrieve(source, target, k, index_dir, timings):
    """sem_index on the target values, sem_sim_join from the sources; returns
    the candidate frame (source_id, source_value, target_id, target_value,
    score, rank) ordered by source then rank."""
    target_df = pd.DataFrame({"target_id": target["id"].tolist(), TARGET_COL: target["value"].tolist()})
    source_df = pd.DataFrame({"source_id": source["id"].tolist(), SOURCE_COL: source["value"].tolist()})
    t0 = time.perf_counter()
    indexed = target_df.sem_index(TARGET_COL, index_dir)
    timings["index_seconds"] = round(time.perf_counter() - t0, 3)
    t0 = time.perf_counter()
    joined = source_df.sem_sim_join(indexed, left_on=SOURCE_COL, right_on=TARGET_COL, K=min(k, len(target_df)))
    timings["retrieve_seconds"] = round(time.perf_counter() - t0, 3)
    cands = joined[["source_id", SOURCE_COL, "target_id", TARGET_COL, "_scores"]].rename(columns={"_scores": "score"})
    cands["score"] = cands["score"].astype(float)
    order = {sid: i for i, sid in enumerate(source_df["source_id"])}
    cands["_order"] = cands["source_id"].map(order)
    cands = cands.sort_values(["_order", "score"], ascending=[True, False], kind="stable").drop(columns="_order")
    cands["rank"] = cands.groupby("source_id").cumcount()
    return cands.reset_index(drop=True)


def method_sem_sim_join(source, target, args, index_dir, timings):
    """Embeddings only: the nearest target of every source, always accepted."""
    cands = retrieve(source, target, 1, index_dir, timings)
    cands["verified"] = True
    cands["raw_output"] = ""
    return cands, {}


def method_topk_verify(source, target, args, lm, instruction, index_dir, timings):
    """Retrieve the `top_k` nearest targets of every source and let the LLM
    accept or reject each (source, target) pair.
    """
    from lotus.sem_ops.sem_filter import sem_filter
    from lotus.templates import task_instructions

    cands = retrieve(source, target, args.top_k, index_dir, timings)
    docs = task_instructions.df2multimodal_info(cands[[SOURCE_COL, TARGET_COL]], [SOURCE_COL, TARGET_COL])
    t0 = time.perf_counter()
    out = sem_filter(docs, lm, instruction, default=False, show_progress_bar=True,
                     progress_bar_desc=f"Verifying top-{args.top_k} candidates")
    timings["llm_seconds"] = round(time.perf_counter() - t0, 3)
    if len(out.outputs) != len(cands):
        raise RuntimeError(f"sem_filter returned {len(out.outputs)} outputs for {len(cands)} candidates")
    cands["verified"] = [bool(v) for v in out.outputs]
    cands["raw_output"] = [str(r) for r in out.raw_outputs]
    return cands, {"n_llm_pairs": len(cands), "n_llm_sources": int(cands["source_id"].nunique())}


def method_sem_join(source, target, args, lm, rm, instruction, timings):
    """LOTUS `sem_join` over the full cross product, with its cascade unless
    `--no-cascade`; several accepted targets are ranked by embedding similarity.
    """
    from lotus.types import CascadeArgs

    left = pd.DataFrame({"source_id": source["id"].tolist(), SOURCE_COL: source["value"].tolist()})
    right = pd.DataFrame({"target_id": target["id"].tolist(), TARGET_COL: target["value"].tolist()})
    cascade = None
    if not args.no_cascade:
        cascade = CascadeArgs(
            recall_target=args.recall_target,
            precision_target=args.precision_target,
            sampling_percentage=args.sampling_percentage,
            failure_probability=args.failure_probability,
            cascade_IS_random_seed=args.seed,
            min_join_cascade_size=args.min_join_cascade_size,
        )
    t0 = time.perf_counter()
    result = left.sem_join(right, instruction, cascade_args=cascade, default=False, return_stats=True)
    timings["llm_seconds"] = round(time.perf_counter() - t0, 3)
    joined, stats = (result if isinstance(result, tuple) else (result, None))

    cands = joined[["source_id", SOURCE_COL, "target_id", TARGET_COL]].copy()
    # Tie-break among several joined targets with the embedding similarity
    # (the same model the cascade uses as its proxy).
    if len(cands):
        src_vals = left[SOURCE_COL].tolist()
        tgt_vals = right[TARGET_COL].tolist()
        src_emb = np.asarray(rm.convert_query_to_query_vector(src_vals), dtype=float)
        tgt_emb = np.asarray(rm(tgt_vals), dtype=float)
        src_pos = {sid: i for i, sid in enumerate(left["source_id"])}
        tgt_pos = {tid: i for i, tid in enumerate(right["target_id"])}
        cands["score"] = [
            float(src_emb[src_pos[s]] @ tgt_emb[tgt_pos[t]]) for s, t in zip(cands["source_id"], cands["target_id"])
        ]
    else:
        cands["score"] = pd.Series(dtype=float)
    order = {sid: i for i, sid in enumerate(left["source_id"])}
    cands["_order"] = cands["source_id"].map(order)
    cands = cands.sort_values(["_order", "score"], ascending=[True, False], kind="stable").drop(columns="_order")
    cands["rank"] = cands.groupby("source_id").cumcount()
    cands["verified"] = True
    cands["raw_output"] = ""
    extra = {"n_llm_pairs": None, "n_llm_sources": len(left), "cascade": None}
    if stats:
        extra["cascade"] = {k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v))
                            for k, v in stats.items() if k != "cascade_args"}
    return cands.reset_index(drop=True), extra


def predictions_from_candidates(source, cands):
    """One row per source: the best-ranked accepted candidate ("" if none)."""
    rows = []
    by_source = {sid: g for sid, g in cands.groupby("source_id", sort=False)} if len(cands) else {}
    for sid, sval in zip(source["id"], source["value"]):
        g = by_source.get(sid)
        n_cand = 0 if g is None else len(g)
        if g is None:
            accepted = None
            n_ok = 0
        else:
            ok = g[g["verified"].astype(bool)]
            n_ok = int(len(ok))
            accepted = ok.iloc[0] if len(ok) else None
        rows.append(
            {
                "source_id": sid,
                "source_value": sval,
                "predicted_value": "" if accepted is None else accepted[TARGET_COL],
                "predicted_target_id": "" if accepted is None else accepted["target_id"],
                "score": "" if accepted is None else round(float(accepted["score"]), 6),
                "rank": "" if accepted is None else int(accepted["rank"]),
                "n_candidates": n_cand,
                "n_verified": n_ok,
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
#  main                                                                         #
# --------------------------------------------------------------------------- #

def main():
    """Match the two tables of `--table-dir` with the chosen method and write
    the predictions and `metrics.json` to `--out-dir`.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--table-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--method", choices=("sem_sim_join", "topk_verify", "sem_join"), default="topk_verify")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--source-column", default="source")
    parser.add_argument("--target-column", default="target")
    parser.add_argument("--join-instruction", default=DEFAULT_JOIN_INSTRUCTION)
    parser.add_argument("--lm-model", default=DEFAULT_LM_MODEL)
    parser.add_argument("--lm-temperature", default="auto", help='float, "none" (omit) or "auto"')
    parser.add_argument("--lm-max-tokens", type=int, default=512,
                        help="completion budget; LOTUS's standard 512 (it would pick 8192 for any model litellm "
                             "flags as reasoning-capable, Claude included, which the True/False answers never need)")
    parser.add_argument("--llm-batch-size", type=int, default=8, help="concurrent LLM requests")
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--retry-backoff-seconds", type=float, default=2.0)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--embedding-batch-size", type=int, default=64)
    parser.add_argument("--embedding-device", default=None)
    parser.add_argument("--query-prefix", default="")
    parser.add_argument("--passage-prefix", default="")
    parser.add_argument("--no-cascade", action="store_true", help="sem_join: exact join over every pair")
    parser.add_argument("--recall-target", type=float, default=0.8)
    parser.add_argument("--precision-target", type=float, default=0.8)
    parser.add_argument("--sampling-percentage", type=float, default=0.1)
    parser.add_argument("--failure-probability", type=float, default=0.2)
    parser.add_argument("--min-join-cascade-size", type=int, default=100)
    parser.add_argument("--max-pairs", type=int, default=None, help="sem_join: skip larger columns")
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args()

    args.table_dir = os.path.abspath(args.table_dir)
    args.out_dir = os.path.abspath(args.out_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    os.chdir(args.out_dir)  # LOTUS's cascade writes its helper index into the cwd
    source = read_table(os.path.join(args.table_dir, "source.csv"))
    target = read_table(os.path.join(args.table_dir, "target.csv"))
    print(f"method={args.method} sources={len(source)} targets={len(target)}")

    instruction = args.join_instruction.format(
        source_value=f"{{{SOURCE_COL}}}", target_value=f"{{{TARGET_COL}}}",
        source_column=args.source_column.replace("{", "(").replace("}", ")"),
        target_column=args.target_column.replace("{", "(").replace("}", ")"),
    )
    if args.method == "sem_join":
        instruction = instruction.replace(f"{{{SOURCE_COL}}}", f"{{{SOURCE_COL}:left}}").replace(
            f"{{{TARGET_COL}}}", f"{{{TARGET_COL}:right}}"
        )

    metrics = {
        "status": "failed",
        "method": args.method,
        "n_sources": len(source),
        "n_targets": len(target),
        "n_pairs": len(source) * len(target),
        "top_k": args.top_k if args.method == "topk_verify" else None,
        "join_instruction": instruction if args.method != "sem_sim_join" else None,
        "cascade": None if (args.method != "sem_join" or args.no_cascade) else {
            "recall_target": args.recall_target, "precision_target": args.precision_target,
            "sampling_percentage": args.sampling_percentage, "failure_probability": args.failure_probability,
            "min_join_cascade_size": args.min_join_cascade_size, "seed": args.seed,
        },
        "seed": args.seed,
    }
    if args.method == "sem_join" and args.max_pairs and metrics["n_pairs"] > args.max_pairs:
        metrics["status"] = "skipped"
        metrics["error"] = f"{metrics['n_pairs']} pairs > --max-pairs {args.max_pairs}"
        with open("metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"status=skipped ({metrics['error']})")
        return 2

    timings = {}
    lm = None
    start = time.perf_counter()
    try:
        import lotus
        from lotus.vector_store import FaissVS

        rm, rm_config = build_rm(args)
        metrics.update(rm_config)
        if args.method != "sem_sim_join":
            lm, lm_config = build_lm(args)
            metrics.update(lm_config)
        # LOTUS's operator cache dereferences settings.lm, so it is only
        # enabled when there is an LM (it dedupes identical prompts in-process).
        lotus.settings.configure(lm=lm, rm=rm, vs=FaissVS(), enable_cache=lm is not None)

        index_dir = os.path.join(args.out_dir, "index")
        if args.method == "sem_sim_join":
            cands, extra = method_sem_sim_join(source, target, args, index_dir, timings)
        elif args.method == "topk_verify":
            cands, extra = method_topk_verify(source, target, args, lm, instruction, index_dir, timings)
        else:
            cands, extra = method_sem_join(source, target, args, lm, rm, instruction, timings)
        metrics.update(extra)

        preds = predictions_from_candidates(source, cands)
        preds.to_csv("predictions.csv", index=False, encoding="utf-8")
        cands.to_csv("candidates.csv", index=False, encoding="utf-8")
        metrics["n_candidates"] = int(len(cands))
        metrics["n_predicted"] = int((preds["predicted_value"] != "").sum())
        metrics["status"] = "ok"
    except Exception as exc:  # recorded, the driver reports it
        metrics["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    metrics.update(lm_usage(lm))
    metrics.update(timings)
    metrics["runtime_seconds"] = round(time.perf_counter() - start, 3)
    with open("metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(
        f"status={metrics['status']} time={metrics['runtime_seconds']}s "
        f"requests={metrics['lm_requests']} tokens={metrics['lm_prompt_tokens']}+{metrics['lm_completion_tokens']}"
    )
    return 0 if metrics["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
