"""Primitives, features, the data split, baselines and one short real run."""

import json

import numpy as np
import pytest

from selector.baselines import cascade_policy, oracle_metrics, single_policy, uniform_cascade
from selector.data import OUTCOME_DIR, group_folds, load_table, split_indices
from selector.env import make_reward
from selector.evaluate import evaluate
from selector.features import FEATURE_DIM, compute_features
from selector.primitives import (
    IdentityPrimitive,
    LexicalPrimitive,
    LLMPrimitive,
    StructuralPrimitive,
    llm_cache_key,
)

needs_data = pytest.mark.skipif(
    not (OUTCOME_DIR / "kbwt.npz").exists(),
    reason="run `python -m selector.precompute` first",
)

TARGETS = ["Not Reported", "Stage IIA", "Stage IIB", "Adenocarcinoma, NOS"]


def test_cheap_primitives():
    assert IdentityPrimitive([], TARGETS).match("Stage IIA") == ("Stage IIA", 1.0)
    assert IdentityPrimitive([], TARGETS).match("stage 2a") == (None, 0.0)
    candidate, confidence = LexicalPrimitive([], TARGETS).match("Stage IIa")
    assert candidate == "Stage IIA" and 0.8 < confidence <= 1.0
    candidate, confidence = StructuralPrimitive(["adenocarcinoma"], TARGETS).match("adenocarcinoma")
    assert candidate == "Adenocarcinoma, NOS" and 0.0 < confidence <= 1.0
    assert LexicalPrimitive([], []).match("x") == (None, -1.0)


def test_llm_answers_from_cache():
    answers = {
        llm_cache_key("IIA", TARGETS): {"target": "Stage IIA", "score": 0.9},
        llm_cache_key("???", TARGETS): {"target": None, "score": 0.0},
    }
    llm = LLMPrimitive([], TARGETS, answers)
    assert llm.match("IIA") == ("Stage IIA", 0.9)
    assert llm.match("???") == (None, 0.0)  # asked, no usable answer
    assert llm.match("never asked") == (None, -1.0)
    # the key does not depend on the order of the vocabulary
    assert llm_cache_key("IIA", TARGETS) == llm_cache_key("IIA", TARGETS[::-1])


def test_llm_asks_only_about_uncached_values(monkeypatch):
    answers = {llm_cache_key("IIA", TARGETS): {"target": "Stage IIA", "score": 0.9}}
    llm = LLMPrimitive(["IIA", "IIB", "adeno", "???"], TARGETS, answers, live=True)
    prompts = []

    def fake_complete(system_prompt, user_prompt):
        prompts.append(user_prompt)
        reply = [
            {"source": "IIB", "term": "Stage IIB", "score": 0.95},
            {"source": "adeno", "term": "Adenocarcinoma, NOS", "score": 1.7},
            {"source": "???", "term": "not a target", "score": 0.4},
        ]
        return json.dumps(reply), "stop"

    monkeypatch.setattr(llm, "_complete", fake_complete)
    assert llm.match("IIA") == ("Stage IIA", 0.9) and not prompts  # cache hit
    assert llm.match("IIB") == ("Stage IIB", 0.95)
    assert llm.match("adeno") == ("Adenocarcinoma, NOS", 1.0)  # score clipped
    assert llm.match("???") == (None, 0.0)  # answer outside the vocabulary
    # one request for the whole column, without the cached value
    assert len(prompts) == 1 and '["IIB", "adeno", "???"]' in prompts[0]
    assert set(llm.new_answers) == {llm_cache_key(s, TARGETS) for s in ["IIB", "adeno", "???"]}
    assert LLMPrimitive([], TARGETS, answers).match("IIB") == ("Stage IIB", 0.95)


def test_llm_failed_request_is_retried_then_gives_no_candidate(monkeypatch):
    llm = LLMPrimitive(["IIA"], TARGETS, {}, live=True)
    calls = []

    def failing_complete(system_prompt, user_prompt):
        calls.append(1)
        raise RuntimeError("gateway down")

    monkeypatch.setattr(llm, "_complete", failing_complete)
    with pytest.warns(UserWarning):
        assert llm.match("IIA") == (None, 0.0)
    assert len(calls) == 2


def test_features_are_bounded_and_flag_exact_copies():
    llm_features = {"column_relation": "same_concept", "source_entity": "Text"}
    features = compute_features("Stage IIA", TARGETS, llm_features)
    assert len(features) == FEATURE_DIM
    assert features[0] == 1.0 and all(0.0 <= f <= 1.0 for f in features)
    assert compute_features("stage two a", TARGETS, llm_features)[0] == 0.0
    assert len(compute_features("x", TARGETS, None)) == FEATURE_DIM


def test_baseline_policies(toy_table):
    reward = make_reward("cost_regret")
    items = np.arange(toy_table.n_items)
    llm = evaluate(toy_table, items, single_policy(4), reward)
    assert llm["accuracy"] == pytest.approx(0.75) and llm["llm_rate"] == 1.0
    # threshold 0.9: accepts identity (item 0) and lexical 0.95 (item 1),
    # falls through to the LLM on items 2 and 3
    cascade = evaluate(toy_table, items, uniform_cascade(0.9), reward)
    assert cascade["accuracy"] == pytest.approx(0.75)
    assert cascade["llm_rate"] == pytest.approx(0.5)
    # a threshold of 0 accepts the first candidate: never reaches the LLM
    eager = evaluate(toy_table, items, cascade_policy([0, 0, 0, 0, 0]), reward)
    assert eager["llm_rate"] == 0.0 and eager["accuracy"] == pytest.approx(0.5)
    oracle = oracle_metrics(toy_table, items)
    assert oracle["accuracy"] >= max(llm["accuracy"], cascade["accuracy"])
    assert oracle["avg_cost"] == pytest.approx((0.0 + 0.02 + 0.80 + 0.0) / 4)


@needs_data
def test_split_never_shares_a_table():
    table = load_table("general")
    assert table.benchmark_names == ("wt", "ss", "autofj", "kbwt")
    assert len(set(group_folds(table).values())) == 5
    seen_as_test = []
    for fold in range(5):
        split = split_indices(table, fold)
        groups = {name: set(table.group[idx]) for name, idx in split.items()}
        assert not groups["train"] & groups["test"]
        assert not groups["train"] & groups["val"]
        assert not groups["val"] & groups["test"]
        assert sum(len(idx) for idx in split.values()) == table.n_items
        # every benchmark is present in every split
        for idx in split.values():
            assert set(table.benchmark[idx]) == {0, 1, 2, 3}
        seen_as_test.extend(split["test"])
    # every item is a test item in exactly one fold
    assert sorted(seen_as_test) == list(range(table.n_items))


@needs_data
def test_pooled_table_keeps_benchmarks_apart():
    pooled, wt, ss = load_table("wt+ss"), load_table("wt"), load_table("ss")
    assert pooled.n_items == wt.n_items + ss.n_items
    assert np.array_equal(pooled.correct[: wt.n_items], wt.correct)
    # tables of different benchmarks never share a group or column id
    assert not set(pooled.group[pooled.benchmark == 0]) & set(pooled.group[pooled.benchmark == 1])
    assert len(np.unique(pooled.column)) == len(np.unique(wt.column)) + len(np.unique(ss.column))


@needs_data
def test_outcome_table_is_consistent():
    table = load_table("general")
    assert table.features.shape == (table.n_items, FEATURE_DIM)
    assert not (table.correct & ~table.has_cand).any()  # correct implies a candidate
    assert ((table.conf >= -1) & (table.conf <= 1)).all()
    # identity answers exactly the values that are in the vocabulary
    assert np.array_equal(table.has_cand[:, 0], table.features[:, 0] == 1.0)
    # primitives that are both right propose the same string
    both = table.correct[:, 3] & table.correct[:, 4]
    assert (table.cand_id[both, 3] == table.cand_id[both, 4]).mean() > 0.95


@needs_data
def test_short_training_run_beats_cheap_primitives(tmp_path):
    from selector.train import Config, train

    config = Config(seed=0, fold=0)  # the baseline agent, full budget (a few seconds)
    metrics = train(config, out_dir=tmp_path, verbose=False)
    table = load_table("general")
    test = split_indices(table, 0)["test"]
    best_cheap = max(table.correct[test, p].mean() for p in (1, 2, 3))
    assert metrics["test"]["accuracy"] > best_cheap + 0.05
    assert metrics["test"]["avg_cost"] < 0.8  # cheaper than always calling the LLM
    assert set(metrics["test_by_benchmark"]) == {"wt", "ss", "autofj", "kbwt"}
    for name in ("config.json", "curve.csv", "metrics.json", "episodes.csv", "model.pt"):
        assert (tmp_path / name).exists()

    # same seed, same result
    again = train(config, out_dir=None, verbose=False)
    assert again["test"] == metrics["test"]
