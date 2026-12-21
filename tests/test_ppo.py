"""PPO building blocks, and an end-to-end check that the agent learns."""

import numpy as np
import pytest
import torch

from selector.env import MatchingEnv, make_reward
from selector.evaluate import evaluate, greedy_policy
from selector.ppo import ActorCritic, compute_gae, ppo_update
from tests.conftest import make_table


def test_gae_matches_hand_computation():
    # one env, three steps, the episode ends at step 1
    rewards = torch.tensor([[1.0], [2.0], [3.0]])
    values = torch.tensor([[0.5], [0.4], [0.3]])
    dones = torch.tensor([[0.0], [1.0], [0.0]])
    last_value = torch.tensor([0.2])
    gamma, lam = 0.9, 0.8
    advantages, returns = compute_gae(rewards, values, dones, last_value, gamma, lam)

    delta2 = 3.0 + gamma * 0.2 - 0.3
    delta1 = 2.0 - 0.4  # terminal: no bootstrap
    delta0 = 1.0 + gamma * 0.4 - 0.5
    expected = [delta0 + gamma * lam * delta1, delta1, delta2]
    assert advantages.squeeze(1).tolist() == pytest.approx(expected)
    assert returns.squeeze(1).tolist() == pytest.approx(
        [e + v for e, v in zip(expected, [0.5, 0.4, 0.3])]
    )


def test_gae_limits():
    torch.manual_seed(0)
    rewards, values = torch.rand(6, 3), torch.rand(6, 3)
    dones = torch.zeros(6, 3)
    dones[-1] = 1.0
    last_value = torch.rand(3)
    gamma = 0.97
    # lambda = 0: one-step TD error
    advantages, _ = compute_gae(rewards, values, dones, last_value, gamma, 0.0)
    next_values = torch.cat([values[1:], last_value[None]]) * (1 - dones)
    assert torch.allclose(advantages, rewards + gamma * next_values - values, atol=1e-6)
    # lambda = 1: discounted Monte-Carlo return minus the value
    _, returns = compute_gae(rewards, values, dones, last_value, gamma, 1.0)
    discounted = torch.zeros(3)
    for t in reversed(range(6)):
        discounted = rewards[t] + gamma * discounted
        assert torch.allclose(returns[t], discounted, atol=1e-5)


def test_masked_actions_are_never_sampled():
    torch.manual_seed(0)
    model = ActorCritic(obs_dim=7, n_actions=6)
    obs = torch.randn(500, 7)
    mask = torch.rand(500, 6) > 0.5
    mask[:, 0] |= ~mask.any(dim=1)  # at least one legal action per row
    for greedy in (False, True):
        action, _, _ = model.act(obs, mask, greedy=greedy)
        assert mask[torch.arange(500), action].all()
    dist, _ = model(obs, mask)
    assert torch.isfinite(dist.entropy()).all()


@pytest.mark.parametrize(
    "hidden, shared, expected",
    [((), False, 7 * 6 + 6 + 7 + 1), ((8,), True, 7 * 8 + 8 + 8 * 6 + 6 + 8 + 1)],
)
def test_architecture_variants(hidden, shared, expected):
    model = ActorCritic(7, 6, hidden=hidden, shared_trunk=shared)
    assert model.n_parameters() == expected
    dist, value = model(torch.randn(3, 7), torch.ones(3, 6, dtype=torch.bool))
    assert dist.probs.shape == (3, 6) and value.shape == (3,)


def test_ppo_update_improves_the_surrogate():
    """One update makes actions with positive advantage more likely."""
    torch.manual_seed(0)
    model = ActorCritic(4, 3, hidden=(16,))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    obs = torch.randn(256, 4)
    mask = torch.ones(256, 3, dtype=torch.bool)
    actions = torch.randint(0, 3, (256,))
    with torch.no_grad():
        dist, _ = model(obs, mask)
        log_probs = dist.log_prob(actions)
    batch = {
        "obs": obs, "mask": mask, "actions": actions, "log_probs": log_probs,
        "advantages": (actions == 2).float() * 2 - 1,  # action 2 is good
        "returns": torch.zeros(256),
    }
    before = dist.probs[:, 2].mean().item()
    stats = ppo_update(model, optimizer, batch, clip_coef=0.2, vf_coef=0.5,
                       ent_coef=0.0, epochs=4, minibatches=4, max_grad_norm=0.5)
    after = model(obs, mask)[0].probs[:, 2].mean().item()
    assert after > before
    assert set(stats) == {"policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction"}


def test_agent_learns_when_to_call_the_llm():
    """Toy task with a clear rule: lexical is right iff its confidence is high.

    The best policy tries lexical, accepts a confident answer and escalates to
    the LLM otherwise: accuracy 1 while calling the LLM on half of the items.
    """
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(200):
        easy = rng.random() < 0.5
        lexical = rng.uniform(0.8, 1.0) if easy else rng.uniform(0.2, 0.6)
        rows.append((0, [0.0, lexical, -1.0, -1.0, 0.9], [0, easy, 0, 0, 1]))
    table = make_table(rows)
    items = np.arange(table.n_items)
    reward = make_reward("cost_regret")

    torch.manual_seed(0)
    env = MatchingEnv(table, items, reward, num_envs=32, seed=0)
    model = ActorCritic(env.obs_dim, env.n_actions, hidden=(32, 32))
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    steps, n_envs = 16, 32
    obs, mask = env.observe()
    for _ in range(60):
        buf = {k: [] for k in ("obs", "mask", "actions", "log_probs", "rewards", "dones", "values")}
        for _ in range(steps):
            obs_t, mask_t = torch.from_numpy(obs), torch.from_numpy(mask)
            action, log_prob, value = model.act(obs_t, mask_t)
            step_reward, done, _ = env.step(action.numpy())
            for key, item in zip(buf, (obs_t, mask_t, action, log_prob,
                                       torch.from_numpy(step_reward),
                                       torch.from_numpy(done.astype(np.float32)), value)):
                buf[key].append(item)
            obs, mask = env.observe()
        with torch.no_grad():
            _, last_value = model(torch.from_numpy(obs), torch.from_numpy(mask))
        advantages, returns = compute_gae(
            torch.stack(buf["rewards"]), torch.stack(buf["values"]),
            torch.stack(buf["dones"]), last_value, 0.99, 0.95,
        )
        batch = {
            "obs": torch.cat(buf["obs"]), "mask": torch.cat(buf["mask"]),
            "actions": torch.cat(buf["actions"]), "log_probs": torch.cat(buf["log_probs"]),
            "advantages": advantages.reshape(-1), "returns": returns.reshape(-1),
        }
        ppo_update(model, optimizer, batch, clip_coef=0.2, vf_coef=0.5, ent_coef=0.01,
                   epochs=4, minibatches=4, max_grad_norm=0.5)

    metrics = evaluate(table, items, greedy_policy(model), reward)
    assert metrics["accuracy"] > 0.97
    assert 0.4 < metrics["llm_rate"] < 0.6
