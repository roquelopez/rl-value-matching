"""The environment: legal actions, observations and every reward formulation."""

import numpy as np
import pytest

from selector.env import MatchingEnv, balanced_sample_weights, make_reward
from selector.evaluate import evaluate
from selector.primitives import PRIMITIVE_COSTS

ID, LEX, STRUCT, SEM, LLM, ACCEPT = range(6)
ITEMS = np.arange(4)


def play(table, item, actions, reward):
    """Play one episode on one item; returns (rewards, finished-info)."""
    env = MatchingEnv(table, [item], reward)
    rewards = []
    for action in actions:
        _, mask = env.observe()
        assert mask[0, action], f"action {action} is illegal here"
        step_reward, _, finished = env.step(np.array([action]))
        rewards.append(float(step_reward[0]))
    assert env.all_done
    return rewards, finished


def test_mask_forces_identity_on_exact_copies(toy_table):
    env = MatchingEnv(toy_table, ITEMS, make_reward("cost_regret"))
    _, mask = env.observe()
    assert mask[0].tolist() == [True, False, False, False, False, False]


def test_mask_removes_identity_and_accept_at_start(toy_table):
    env = MatchingEnv(toy_table, ITEMS, make_reward("cost_regret"))
    _, mask = env.observe()
    # not in the vocabulary: identity is pointless, nothing held yet
    assert mask[1].tolist() == [False, True, True, True, True, False]


def test_primitive_cannot_be_repeated_and_accept_opens(toy_table):
    env = MatchingEnv(toy_table, ITEMS, make_reward("cost_regret"))
    env.step(np.array([ID, LEX, LEX, LEX]))
    _, mask = env.observe()
    assert not mask[1, LEX] and mask[1, ACCEPT]
    assert mask[0, ACCEPT] and mask[0, LEX]  # identity done: free to continue


def test_abstain_keeps_previous_candidate(toy_table):
    env = MatchingEnv(toy_table, [3], make_reward("cost_regret"))
    env.step(np.array([LEX]))
    env.step(np.array([STRUCT]))  # structural abstains on item 3
    obs, mask = env.observe()
    assert env.held_by[0] == LEX
    assert env.signal[0, STRUCT] == -1.0
    assert mask[0, ACCEPT]


def test_observation_is_gold_free(toy_table):
    """Two items that differ only in which answers are correct look identical."""
    from tests.conftest import make_table

    confidences = [0.0, 0.8, 0.5, 0.6, 0.9]
    table = make_table([(0, confidences, [0, 1, 0, 0, 1]), (0, confidences, [0, 0, 0, 0, 0])])
    env = MatchingEnv(table, [0, 1], make_reward("cost_regret"))
    for action in (LEX, LLM):
        env.step(np.array([action, action]))
        obs, mask = env.observe()
        assert np.array_equal(obs[0], obs[1]) and np.array_equal(mask[0], mask[1])


def test_reward_cost_regret(toy_table):
    reward = make_reward("cost_regret", cost_weight=1.0, step_penalty=0.2, wrong_penalty=-2.0)
    # cheapest solver first try: probe cost is refunded, total = 1
    rewards, _ = play(toy_table, 1, [LEX, ACCEPT], reward)
    assert rewards == pytest.approx([-0.02, 1.02])
    # overspending: the LLM where lexical was enough costs the difference
    rewards, _ = play(toy_table, 1, [LLM, ACCEPT], reward)
    assert sum(rewards) == pytest.approx(1 - (0.80 - 0.02))
    # a necessary LLM call is not punished ...
    rewards, _ = play(toy_table, 2, [LLM, ACCEPT], reward)
    assert sum(rewards) == pytest.approx(1.0)
    # ... but the extra probe before it is: its cost plus the step penalty
    rewards, _ = play(toy_table, 2, [LEX, LLM, ACCEPT], reward)
    assert sum(rewards) == pytest.approx(1.0 - 0.02 - 0.2)
    # wrong answer
    rewards, finished = play(toy_table, 2, [LEX, ACCEPT], reward)
    assert sum(rewards) == pytest.approx(-0.02 - 2.0)
    assert not finished["correct"][0]


def test_reward_linear_cost_and_accuracy(toy_table):
    linear = make_reward("linear_cost", cost_weight=0.5, wrong_penalty=-1.0)
    rewards, _ = play(toy_table, 2, [LEX, LLM, ACCEPT], linear)
    assert sum(rewards) == pytest.approx(1.0 - 0.5 * (0.02 + 0.80))
    accuracy = make_reward("accuracy", wrong_penalty=-1.0)
    rewards, _ = play(toy_table, 2, [LEX, SEM, LLM, ACCEPT], accuracy)
    assert rewards == pytest.approx([0, 0, 0, 1.0])
    rewards, _ = play(toy_table, 3, [LLM, ACCEPT], accuracy)
    assert sum(rewards) == pytest.approx(-1.0)


def test_finished_info_reports_cost_and_probes(toy_table):
    _, finished = play(toy_table, 2, [LEX, LLM, ACCEPT], make_reward("accuracy"))
    assert finished["cost"][0] == pytest.approx(0.82)
    assert finished["n_probes"][0] == 2
    assert finished["held_by"][0] == LLM and finished["correct"][0]


def test_training_env_resets_finished_episodes(toy_table):
    env = MatchingEnv(toy_table, ITEMS, make_reward("cost_regret"), num_envs=8, seed=0)
    rng = np.random.default_rng(0)
    episodes = 0
    for _ in range(50):
        _, mask = env.observe()
        actions = (rng.random(mask.shape) * mask).argmax(axis=1)
        _, done, finished = env.step(actions)
        episodes += len(finished["env"])
        # a finished env starts a fresh episode at once
        assert (env.n_probes[done] == 0).all() and (env.held_by[done] == -1).all()
    assert episodes > 50


def test_cheapest_solver_and_balanced_weights(toy_table):
    label, min_cost = toy_table.cheapest_solver(PRIMITIVE_COSTS)
    assert label.tolist() == [ID, LEX, LLM, 5]  # 5 = unsolved
    assert min_cost.tolist() == pytest.approx([0.0, 0.02, 0.80, 0.0])
    weights = balanced_sample_weights(toy_table, ITEMS)
    assert weights == pytest.approx([0.25] * 4)


def test_evaluate_scores_a_fixed_policy(toy_table):
    def always_llm(env, obs, mask):
        can_accept = mask[:, ACCEPT] & (env.used[:, LLM])
        action = np.where(mask[:, LLM], LLM, mask.argmax(axis=1))
        return np.where(can_accept, ACCEPT, action)

    metrics, episodes = evaluate(
        toy_table, ITEMS, always_llm, make_reward("accuracy"), return_episodes=True
    )
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["llm_rate"] == pytest.approx(1.0)
    assert metrics["avg_cost"] == pytest.approx(0.80)
    assert episodes["chain"][0] == "identity>llm"


# ------------------------------------------------------------ user feedback
def test_feedback_rejects_a_wrong_answer_and_the_episode_goes_on(toy_table):
    reward = make_reward("cost_regret", feedback_rounds=1, feedback_cost=0.3)
    env = MatchingEnv(toy_table, [2], reward)  # item 2: only the LLM is right
    assert env.obs_dim == MatchingEnv(toy_table, [2], make_reward("cost_regret")).obs_dim + 5
    env.step(np.array([LEX]))
    step_reward, done, finished = env.step(np.array([ACCEPT]))
    assert step_reward[0] == pytest.approx(-0.3) and not done[0] and len(finished["env"]) == 0
    obs, mask = env.observe()
    assert env.held_by[0] == -1 and not mask[0, ACCEPT]  # nothing on the table
    assert not mask[0, LEX] and mask[0, LLM]
    assert obs[0, -5:].tolist() == [0, 1, 0, 0, 0]  # lexical's candidate was rejected
    env.step(np.array([LLM]))
    step_reward, done, finished = env.step(np.array([ACCEPT]))
    assert done[0] and finished["correct"][0] and finished["n_rejections"][0] == 1
    # two probes: the usual success reward with one step penalty
    assert step_reward[0] == pytest.approx(1.0 - 0.2 + 0.80)


def test_feedback_is_limited_to_the_allowed_rounds(toy_table):
    reward = make_reward("cost_regret", feedback_rounds=1, feedback_cost=0.3)
    env = MatchingEnv(toy_table, [3], reward)  # item 3: nothing is right
    env.step(np.array([LEX]))
    env.step(np.array([ACCEPT]))  # rejected
    env.step(np.array([SEM]))
    step_reward, done, finished = env.step(np.array([ACCEPT]))  # no rejection left
    assert done[0] and not finished["correct"][0]
    assert step_reward[0] == pytest.approx(-2.0)


def test_rejected_candidate_is_not_offered_again():
    from tests.conftest import make_table

    table = make_table([(0, [0.0, 0.8, 0.7, 0.6, 0.9], [0, 0, 0, 0, 1])])
    table.cand_id[0] = [-1, 5, 5, 6, 0]  # lexical and structural propose the same string
    env = MatchingEnv(table, [0], make_reward("cost_regret", feedback_rounds=2))
    env.step(np.array([LEX]))
    env.step(np.array([ACCEPT]))  # the user rejects that string
    env.step(np.array([STRUCT]))  # ... which structural proposes again
    obs, mask = env.observe()
    assert env.held_by[0] == -1 and not mask[0, ACCEPT]
    assert obs[0, -5:].tolist() == [0, 1, 1, 0, 0]
    env.step(np.array([SEM]))  # a different string: back on the table
    _, mask = env.observe()
    assert env.held_by[0] == SEM and mask[0, ACCEPT]


def test_no_feedback_leaves_the_environment_unchanged(toy_table):
    reward = make_reward("cost_regret")
    assert reward.feedback_rounds == 0
    rewards, finished = play(toy_table, 2, [LEX, ACCEPT], reward)
    assert sum(rewards) == pytest.approx(-0.02 - 2.0) and finished["n_rejections"][0] == 0


def test_evaluate_reports_feedback(toy_table):
    from selector.baselines import cascade_policy

    reward = make_reward("cost_regret", feedback_rounds=3)
    eager = cascade_policy([0, 0, 0, 0, 0])  # accepts the first candidate it sees
    metrics, episodes = evaluate(toy_table, ITEMS, eager, reward, return_episodes=True)
    # items 0 and 1 are right at once; item 2 needs 3 rejections; item 3 never
    assert metrics["first_accuracy"] == pytest.approx(0.5)
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert episodes["chain"][2] == "lexical>REJECTED>structural>REJECTED>semantic>REJECTED>llm"
    assert metrics["avg_feedback"] == pytest.approx((0 + 0 + 3 + 3) / 4)
