"""Value-matching primitives: the actions the RL agent chooses between.

Each primitive maps one source value to its best candidate in a column's
target vocabulary and reports a confidence in [0, 1]:

    candidate, confidence = primitive.match(source_value)

`(None, -1.0)` means the primitive could not produce a candidate at all (an
abstain). No primitive applies an accept threshold: whether a candidate is
trusted is the agent's decision.

The identity, lexical and structural primitives are adapted from the authors'
research project ("matchmaker"). The semantic primitive is the same model
(all-MiniLM-L6-v2, cosine top-1) without the FAISS index. The LLM primitive
is that project's batched prompt; it reads its answers from a cache
(`data/llm_answers/`, exported by `tools/export_llm_answers.py`) and only
calls the LLM for a value that is not cached, and only if asked to (`live`).

Primitives are only run once, by `selector/precompute.py`; training replays
their recorded outcomes.
"""

import hashlib
import json
import os
import re
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from rapidfuzz import process

# Name, cost. The costs are the ordinal resource tiers of the parent project:
# the cheap primitives are nearly free next to one LLM call, so the decision
# the agent really faces is "cheap primitive or LLM".
PRIMITIVE_NAMES = ["identity", "lexical", "structural", "semantic", "llm"]
PRIMITIVE_COSTS = [0.0, 0.02, 0.05, 0.08, 0.80]

EMBEDDING_MODEL = "all-MiniLM-L6-v2"


class IdentityPrimitive:
    """Exact string membership in the target vocabulary."""

    def __init__(self, source_values, target_values):
        """Index the target vocabulary; `source_values` is unused."""
        self.targets = set(target_values)

    def match(self, source_value):
        """The source value itself with confidence 1 if it is a target value,
        otherwise no candidate (confidence 0).
        """
        if source_value in self.targets:
            return source_value, 1.0
        return None, 0.0


class LexicalPrimitive:
    """Best fuzzy string match (rapidfuzz WRatio); the score is the confidence."""

    def __init__(self, source_values, target_values):
        """Keep the target vocabulary; `source_values` is unused."""
        self.target_values = target_values
        self.target_strs = [str(t) for t in target_values]

    def match(self, source_value):
        """The target with the highest WRatio score, and that score in [0, 1]."""
        result = process.extractOne(str(source_value), self.target_strs)
        if result is None:
            return None, -1.0
        _, score, index = result
        return self.target_values[index], score / 100.0


class StructuralPrimitive:
    """Token / substring / initials overlap, ignoring column boilerplate.

    Scores every target with a weighted sum of: longest shared substring,
    shared tokens, character Jaccard, an initials (acronym) match and a prefix
    match. Tokens that appear in most rows of the source column are treated as
    boilerplate and ignored.
    """

    def __init__(self, source_values, target_values, boilerplate_threshold=0.7):
        """Keep the target vocabulary and find the boilerplate tokens of the
        source column (those in at least `boilerplate_threshold` of its values).
        """
        self.target_values = target_values
        self.boilerplate = self._discover_boilerplate(
            source_values, boilerplate_threshold
        )

    @staticmethod
    def _discover_boilerplate(column, threshold):
        """Tokens that occur in at least `threshold` of the values of `column`."""
        token_counts = Counter()
        if len(column) == 0:
            return set()
        for value in column:
            tokens = set(re.split(r"[^a-zA-Z0-9\-_]", str(value).lower().strip()))
            for token in tokens:
                if len(token) > 1:
                    token_counts[token] += 1
        return {
            token
            for token, count in token_counts.items()
            if (count / len(column)) >= threshold
        }

    def match(self, source_value):
        """The best-scoring target and a confidence in [0, 1]; abstains if the
        vocabulary has no non-empty value.
        """
        src = str(source_value).lower().strip()
        src_tokens = {
            t
            for t in re.findall(r"[a-z0-9]+", src)
            if t not in self.boilerplate and len(t) > 1
        }
        src_chars = Counter(src)
        src_initials = "".join(
            w[0] for w in re.findall(r"[a-z0-9]+", src) if w not in self.boilerplate
        )

        best_target, best_score, best_normalized = None, -999.0, 0.0
        for target in self.target_values:
            tgt = str(target).lower().strip()
            if not tgt:
                continue
            tgt_tokens = {
                t
                for t in re.findall(r"[a-z0-9]+", tgt)
                if t not in self.boilerplate and len(t) > 1
            }

            # Longest substring of the target that occurs in the source.
            max_sub_len = 0
            for length in range(min(len(tgt), len(src)), 0, -1):
                for start in range(len(tgt) - length + 1):
                    sub = tgt[start : start + length]
                    if sub in src and sub not in self.boilerplate:
                        max_sub_len = length
                        break
                if max_sub_len > 0:
                    break

            token_intersection = len(src_tokens & tgt_tokens)

            tgt_chars = Counter(tgt)
            union_chars = sum((src_chars | tgt_chars).values())
            char_jaccard = (
                sum((src_chars & tgt_chars).values()) / union_chars
                if union_chars > 0
                else 0.0
            )

            tgt_letters = "".join(re.findall(r"[a-z]+", tgt))
            is_initials = (
                1.0
                if tgt_letters
                and (tgt_letters in src_initials or src_initials in tgt_letters)
                else 0.0
            )
            is_prefix = 1.0 if (src.startswith(tgt) or tgt.startswith(src)) else 0.0

            # Ranking score (unbounded) picks the target ...
            score = (
                max_sub_len * 2.0
                + token_intersection * 4.0
                + char_jaccard * 5.0
                + is_initials * 6.0
                + is_prefix * 1.5
                - abs(len(src) - len(tgt)) * 0.01
            )
            # ... and the same terms, each divided by its ceiling, give a
            # confidence in [0, 1] that is comparable across pairs.
            sub_ratio = max_sub_len / max(1, min(len(src), len(tgt)))
            token_ratio = token_intersection / max(
                1, min(len(src_tokens), len(tgt_tokens))
            )
            normalized = (
                sub_ratio * 2.0
                + token_ratio * 4.0
                + char_jaccard * 5.0
                + is_initials * 6.0
                + is_prefix * 1.5
            ) / 18.5

            if score > best_score:
                best_target, best_score, best_normalized = target, score, normalized

        if best_target is None:
            return None, -1.0
        return best_target, max(0.0, min(1.0, best_normalized))


_embedder = None


def _get_embedder():
    """Load the sentence encoder lazily (only precompute needs it)."""
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer

        # CPU on purpose: the model is tiny and the MPS backend is unreliable.
        _embedder = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    return _embedder


class SemanticPrimitive:
    """Top-1 cosine similarity between sentence embeddings."""

    def __init__(self, source_values, target_values):
        """Embed the target vocabulary and the whole source column, and record
        the nearest target of every source value.
        """
        self.target_values = target_values
        model = _get_embedder()
        self.target_emb = model.encode(
            [str(t) for t in target_values], normalize_embeddings=True, batch_size=64
        ).astype(np.float32)
        # Embed the whole source column once; match() is then a lookup.
        unique_sources = list(dict.fromkeys(str(s) for s in source_values))
        self._answers = {}
        if unique_sources and len(target_values) > 0:
            source_emb = model.encode(
                unique_sources, normalize_embeddings=True, batch_size=64
            ).astype(np.float32)
            sims = source_emb @ self.target_emb.T
            best = sims.argmax(axis=1)
            for i, source in enumerate(unique_sources):
                self._answers[source] = (int(best[i]), float(sims[i, best[i]]))

    def match(self, source_value):
        """The nearest target by cosine similarity, and that similarity clipped
        to [0, 1]. Values outside the source column are embedded on demand.
        """
        key = str(source_value)
        if key not in self._answers:
            if len(self.target_values) == 0:
                return None, -1.0
            emb = _get_embedder().encode([key], normalize_embeddings=True)
            sims = emb.astype(np.float32) @ self.target_emb.T
            self._answers[key] = (int(sims.argmax()), float(sims.max()))
        index, similarity = self._answers[key]
        return self.target_values[index], max(0.0, min(1.0, similarity))


# The LLM primitive. The model string is a litellm one; a name containing "@"
# is routed through the NYU Portkey gateway (PORTKEY_API_KEY required), any
# other name goes straight to its provider (ANTHROPIC_API_KEY, OPENAI_API_KEY...).
LLM_MODEL = "openai/@vertexai/anthropic.claude-sonnet-5-5"
PORTKEY_API_BASE = "https://ai-gateway.apps.cloud.rt.nyu.edu/v1"
# Source values per request. The full target vocabulary is re-sent with every
# chunk, and the chunk size is bounded by the response (~45 tokens per source).
LLM_BATCH_SIZE = 200
LLM_MAX_OUTPUT_TOKENS = 32000
# A request that failed (error, empty, unparseable or truncated response) is
# re-sent this many times. An answer that came back is final.
LLM_REQUEST_RETRIES = 1

_LLM_GUIDANCE = (
    "Both columns describe the same real-world attribute; a source value and "
    "its target may differ in spelling, casing, abbreviation, synonyms, "
    "language, encoding (codes vs. labels), units or format. You are the "
    "oracle of last resort, so you MUST commit to an answer for every source "
    "value: never skip a value and never answer null or empty. When no target "
    "is an obvious match, work out the mapping rather than giving up: for "
    "numeric values, use the whole set to infer the transformation between "
    "the two columns (unit conversion such as years to days or cm to mm, "
    "scaling, rounding, offsets) and return the target that corresponds to "
    "the source under that transformation, not the numerically closest one; "
    "for categorical values, pick the semantically equivalent or closest "
    "category (including catch-all targets such as 'Other', 'Unknown' or "
    "'Not Reported' when nothing specific fits). Express doubt only through "
    "a lower score, never by omitting the answer. Every chosen target must "
    "be copied verbatim from the target list."
)


def llm_cache_key(source_value, target_values):
    """Key of one (source value, target vocabulary) LLM question."""
    targets = "|".join(sorted(str(t) for t in target_values))
    return hashlib.sha256(f"{source_value}|{targets}".encode("utf-8")).hexdigest()


class LLMPrimitive:
    """An LLM picks, for each source value, one value of the target vocabulary.

    The LLM is shown the source values of a column (in chunks of `batch_size`)
    together with the full target vocabulary and returns, per source value,
    one vocabulary term and a self-reported similarity score, which is the
    confidence here.

    Answers are cached per (source value, target vocabulary) in `answers`
    (`data/llm_answers/<dataset>.json`), and a cached answer is never asked
    again. What happens on a cache miss depends on `live`:

    * `live=False` (default): the primitive abstains. The shipped cache covers
      every value of the benchmarks, so the experiments run without an API key.
    * `live=True`: the first miss sends every not-yet-cached source value of
      the column to the LLM and adds the answers to `answers` (and to
      `new_answers`, so that the caller can write them back to disk).
    """

    def __init__(
        self,
        source_values,
        target_values,
        answers,
        source_column="source",
        target_column="target",
        live=False,
        model=LLM_MODEL,
        batch_size=LLM_BATCH_SIZE,
    ):
        """`answers` maps `llm_cache_key(...)` to a cached answer
        (`{"target": ..., "score": ...}`); the column names only go into the
        prompt.
        """
        self.source_values = source_values
        self.target_values = target_values
        self.answers = answers
        self.source_column = source_column
        self.target_column = target_column
        self.live = live
        self.model = model
        self.batch_size = batch_size
        self.new_answers = {}
        self.n_calls = 0

    @staticmethod
    def load_answers(path):
        """Read the cached answers of one benchmark from a JSON file."""
        with open(Path(path)) as f:
            return json.load(f)

    @staticmethod
    def save_answers(answers, path):
        """Write the cached answers of one benchmark to a JSON file."""
        with open(Path(path), "w") as f:
            json.dump(answers, f)

    def match(self, source_value):
        """The LLM's answer and its score in [0, 1]. No candidate (0) if the
        LLM returned nothing usable; abstains (-1) if the value is not in the
        cache and live calls are off.
        """
        key = llm_cache_key(source_value, self.target_values)
        if key not in self.answers and self.live and len(self.target_values) > 0:
            # Ask about the whole column at once: one request per chunk instead
            # of one per value, and the LLM sees the values together.
            self._ask([source_value, *self.source_values])
        entry = self.answers.get(key)
        if entry is None:
            # Never asked: there is no answer for this value.
            return None, -1.0
        if entry["target"] is None:
            # Asked, but the LLM returned nothing usable.
            return None, 0.0
        return entry["target"], max(0.0, min(1.0, float(entry["score"])))

    def _ask(self, source_values):
        """Send the source values that have no cached answer to the LLM, in
        chunks, and cache one answer per value (no candidate if it got none).
        """
        pending = []
        for source in dict.fromkeys(str(s) for s in source_values):
            if llm_cache_key(source, self.target_values) not in self.answers:
                pending.append(source)
        lookup = {str(t): t for t in self.target_values}
        for start in range(0, len(pending), self.batch_size):
            chunk = pending[start : start + self.batch_size]
            resolved = None
            for _ in range(LLM_REQUEST_RETRIES + 1):
                resolved = self._ask_chunk(chunk, lookup)
                if resolved is not None:
                    break
            for source in chunk:
                target, score = (resolved or {}).get(source, (None, 0.0))
                entry = {"target": target, "score": score}
                key = llm_cache_key(source, self.target_values)
                self.answers[key] = self.new_answers[key] = entry

    def _ask_chunk(self, chunk, lookup):
        """One request for `chunk`: `{source: (target, score)}` for the values
        the LLM mapped to a real target value, or None if the request failed
        (the caller may re-send it). A value the answer skips, or maps to a
        term outside the vocabulary, is left out: that is the LLM's answer.
        """
        import json_repair

        system_prompt, user_prompt = self._prompts(chunk, list(lookup))
        try:
            content, finish_reason = self._complete(system_prompt, user_prompt)
        except Exception as error:
            warnings.warn(f"LLM request failed: {error}")
            return None
        if finish_reason == "length" or not content or not str(content).strip():
            warnings.warn("LLM response is empty or truncated")
            return None
        rows = json_repair.loads(content)
        if isinstance(rows, dict):
            # Tolerate {"results": [...]} and {"<source>": {...}} shapes.
            rows = rows.get("results", rows)
            if isinstance(rows, dict):
                rows = [
                    {"source": s, **(v if isinstance(v, dict) else {"term": v})}
                    for s, v in rows.items()
                ]
        if not isinstance(rows, list):
            warnings.warn(f"LLM response is not a list: {content!r}")
            return None

        resolved = {}
        for i, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            source = str(row.get("source", chunk[i] if i < len(chunk) else ""))
            term = row.get("term")
            if source not in chunk or source in resolved or str(term) not in lookup:
                continue
            try:
                score = max(0.0, min(1.0, float(row.get("score", 0.0))))
            except (TypeError, ValueError):
                score = 0.0
            resolved[source] = (lookup[str(term)], score)
        return resolved

    def _prompts(self, chunk, target_strs):
        """System and user prompt asking for one target per source in `chunk`."""
        system_prompt = (
            "You are an intelligent system that aligns the values of a source "
            "column to the values of a target column. For every source value "
            "you must choose the single best-matching value from the target "
            "list. " + _LLM_GUIDANCE
        )
        user_prompt = (
            f"Source column '{self.source_column}' values:\n"
            f"{json.dumps(chunk, ensure_ascii=False)}\n\n"
            f"Target column '{self.target_column}' values:\n"
            f"{json.dumps(target_strs, ensure_ascii=False)}\n\n"
            "For EACH source value return the best matching target value and "
            "a similarity score between 0 and 1 (1 = certain). Every source "
            "value must appear exactly once with a non-empty term taken "
            "verbatim from the target list. Answer with a JSON list with "
            "exactly one object per source value, in the same order, and "
            "nothing else:\n"
            '[{"source": "<source value>", "term": "<target value>", "score": 0.8}, ...]'
        )
        return system_prompt, user_prompt

    def _complete(self, system_prompt, user_prompt):
        """One chat completion through litellm: (content, finish reason)."""
        from litellm import completion

        kwargs = {"max_tokens": LLM_MAX_OUTPUT_TOKENS}
        if "@" in self.model:
            key = os.getenv("PORTKEY_API_KEY", "").strip()
            if not key:
                raise ValueError("PORTKEY_API_KEY is not set (needed for the gateway model)")
            kwargs["api_base"] = os.getenv("PORTKEY_API_BASE", PORTKEY_API_BASE)
            kwargs["extra_headers"] = {
                "x-portkey-api-key": key,
                "x-portkey-provider": "openai",
            }
        response = completion(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            **kwargs,
        )
        self.n_calls += 1
        choice = response.choices[0]
        return choice.message.content, getattr(choice, "finish_reason", None)


def build_primitives(
    source_values,
    target_values,
    llm_answers,
    source_column="source",
    target_column="target",
    live_llm=False,
):
    """One instance of every primitive for a column, in `PRIMITIVE_NAMES` order.

    The column names and `live_llm` only concern the LLM primitive.
    """
    return [
        IdentityPrimitive(source_values, target_values),
        LexicalPrimitive(source_values, target_values),
        StructuralPrimitive(source_values, target_values),
        SemanticPrimitive(source_values, target_values),
        LLMPrimitive(
            source_values,
            target_values,
            llm_answers,
            source_column,
            target_column,
            live=live_llm,
        ),
    ]
