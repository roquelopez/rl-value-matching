"""Gold-free features describing one (source value, target vocabulary) pair.

These are what the agent sees before it has tried anything. Adapted from the
parent project's feature extractor. Each string similarity is reported as a
maximum over the vocabulary (how good the best candidate looks) and as the
margin between the best and the second best (whether a decoy competes for
it), which is what decides if an argmax primitive picks the right target.
"""

import numpy as np
from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Column-level categorical features that an LLM assigned to each column pair
# in the parent project (one call per column pair, stored with the dataset).
_LLM_ENCODINGS = {
    "column_relation": ["none", "different_concept", "related_concept", "same_concept"],
    "transformation_family": ["none", "lexical", "structural", "numeric", "semantic"],
    "pattern_similarity": ["none", "very_different", "slightly_different", "same_pattern"],
    "mapping_complexity": ["none", "simple", "moderate", "complex"],
    "source_entity": [
        "Date", "Event", "Facility", "Geopolitical_Entity", "Language", "Location",
        "Monetary_Value", "Nationalities_Religious_Political_Groups", "Number",
        "Organization", "Person", "Product", "Quantity_with_Units", "Text", "Time",
    ],
}
_LLM_ENCODINGS["target_entity"] = _LLM_ENCODINGS["source_entity"]

VALUE_FEATURE_NAMES = [
    "is_identical",
    "lev_max",
    "lev_margin",
    "tfidf_max",
    "tfidf_margin",
    "coverage_max",
    "coverage_margin",
    "length_ratio",
    "token_ratio",
]
COLUMN_FEATURE_NAMES = list(_LLM_ENCODINGS.keys())
FEATURE_NAMES = VALUE_FEATURE_NAMES + COLUMN_FEATURE_NAMES
FEATURE_DIM = len(FEATURE_NAMES)

# Ratios are unbounded above; they are clipped here and rescaled to [0, 1].
_RATIO_CLIP = 5.0


def encode_llm_features(llm_features):
    """Ordinal encoding of the column-level features, each scaled to [0, 1]."""
    encoded = []
    for key, levels in _LLM_ENCODINGS.items():
        raw = (llm_features or {}).get(key, "none")
        value = levels.index(raw) if raw in levels else 0
        encoded.append(value / (len(levels) - 1))
    return encoded


def _max_and_margin(scores):
    """(best, best - runner-up). A lone candidate has no rival: margin = best."""
    if len(scores) == 0:
        return 0.0, 0.0
    # Clipped: cosine similarities can exceed 1 by a rounding error.
    ordered = np.clip(np.sort(np.asarray(scores, dtype=float))[::-1], 0.0, 1.0)
    runner_up = float(ordered[1]) if ordered.size > 1 else 0.0
    return float(ordered[0]), float(ordered[0]) - runner_up


def compute_features(source_value, target_values, llm_features=None):
    """Feature vector of length `FEATURE_DIM` for one source value."""
    source = str(source_value).strip()
    targets = [str(t).strip() for t in target_values]

    is_identical = 1.0 if source_value in set(target_values) else 0.0

    # Fuzzy (edit-distance based) similarity to every target.
    lev_max, lev_margin = _max_and_margin(
        [fuzz.WRatio(source, t) / 100.0 for t in targets]
    )

    # Character n-gram TF-IDF cosine similarity to every target.
    try:
        matrix = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform(
            [source] + targets
        )
        tfidf_max, tfidf_margin = _max_and_margin(
            cosine_similarity(matrix[0], matrix[1:]).ravel()
        )
    except ValueError:  # empty vocabulary (e.g. only punctuation)
        tfidf_max, tfidf_margin = 0.0, 0.0

    # How much of a target is covered by the source, tolerant to reordering.
    source_cf = source.lower()
    coverage_max, coverage_margin = _max_and_margin(
        [fuzz.partial_token_sort_ratio(source_cf, t.lower()) / 100.0 for t in targets if t]
    )

    mean_len = np.mean([len(t) for t in targets]) if targets else 0.0
    mean_tokens = np.mean([len(t.split()) for t in targets]) if targets else 0.0
    length_ratio = min(len(source) / (mean_len + 1e-6), _RATIO_CLIP) / _RATIO_CLIP
    token_ratio = (
        min(len(source.split()) / (mean_tokens + 1e-6), _RATIO_CLIP) / _RATIO_CLIP
    )

    return [
        is_identical,
        lev_max,
        lev_margin,
        tfidf_max,
        tfidf_margin,
        coverage_max,
        coverage_margin,
        length_ratio,
        token_ratio,
    ] + encode_llm_features(llm_features)
