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
here only *replays* answers recorded in that project (see
`tools/export_llm_answers.py`), so nothing in this repository calls an LLM.

Primitives are only run once, by `selector/precompute.py`; training replays
their recorded outcomes.
"""

import hashlib
import json
import re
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


def llm_cache_key(source_value, target_values):
    """Key of one (source value, target vocabulary) LLM question."""
    targets = "|".join(sorted(str(t) for t in target_values))
    return hashlib.sha256(f"{source_value}|{targets}".encode("utf-8")).hexdigest()


class RecordedLLMPrimitive:
    """Replays the answers an LLM gave in the parent project.

    The LLM was shown the source values of a column together with the full
    target vocabulary and returned, per source value, one vocabulary term and
    a self-reported similarity score, which is the confidence here.
    """

    def __init__(self, source_values, target_values, answers):
        """`answers` maps `llm_cache_key(...)` to the recorded answer
        (`{"target": ..., "score": ...}`); `source_values` is unused.
        """
        self.target_values = target_values
        self.answers = answers

    @staticmethod
    def load_answers(path):
        """Read the recorded answers of one benchmark from a JSON file."""
        with open(Path(path)) as f:
            return json.load(f)

    def match(self, source_value):
        """The recorded answer and its score in [0, 1]. Abstains (-1) if the
        value was never asked; no candidate (0) if the LLM returned nothing usable.
        """
        entry = self.answers.get(llm_cache_key(source_value, self.target_values))
        if entry is None:
            # Never asked: the recording has no answer for this value.
            return None, -1.0
        if entry["target"] is None:
            # Asked, but the LLM returned nothing usable.
            return None, 0.0
        return entry["target"], max(0.0, min(1.0, float(entry["score"])))


def build_primitives(source_values, target_values, llm_answers):
    """One instance of every primitive for a column, in `PRIMITIVE_NAMES` order."""
    return [
        IdentityPrimitive(source_values, target_values),
        LexicalPrimitive(source_values, target_values),
        StructuralPrimitive(source_values, target_values),
        SemanticPrimitive(source_values, target_values),
        RecordedLLMPrimitive(source_values, target_values, llm_answers),
    ]
