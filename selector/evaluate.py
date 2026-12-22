"""Run a policy over a set of items and measure it.

Every method in the report (the PPO agent and the non-learned baselines) is
scored by `evaluate`, through the same environment, so they all follow the
same protocol and are charged the same costs.

A policy is a function `policy(env, obs, mask) -> actions`.
"""

import numpy as np
import torch

from selector.env import MatchingEnv
from selector.primitives import PRIMITIVE_COSTS, PRIMITIVE_NAMES


def greedy_policy(model):
    """The trained agent at test time: the most probable legal action."""

    def policy(env, obs, mask):
        """The most probable legal action of the model for each episode."""
        action, _, _ = model.act(
            torch.from_numpy(obs), torch.from_numpy(mask), greedy=True
        )
        return action.numpy()

    return policy


def evaluate(table, items, policy, reward, costs=PRIMITIVE_COSTS, return_episodes=False):
    """Metrics of `policy` on `items` (one episode per item).

    accuracy      share of items whose accepted answer is a gold match
    avg_cost      mean primitive cost spent per item (unweighted tiers)
    llm_rate      share of items on which the LLM primitive was called
    avg_probes    mean number of primitives run per item
    reward        mean episode return under `reward`
    avg_feedback  mean number of answers the user rejected per item
    first_accuracy  share of items whose *first* accepted answer was right
    solved_<p>    share of items answered correctly with primitive p's candidate
    probed_<p>    share of items on which primitive p was run
    """
    env = MatchingEnv(table, items, reward, costs)
    n, n_prim = len(items), table.n_primitives
    correct = np.zeros(n, dtype=bool)
    held_by = np.full(n, -1, dtype=np.int64)
    n_probes = np.zeros(n, dtype=np.int64)
    n_rejections = np.zeros(n, dtype=np.int64)
    cost = np.zeros(n, dtype=np.float32)
    used = np.zeros((n, n_prim), dtype=bool)
    returns = np.zeros(n, dtype=np.float32)
    chains = [[] for _ in range(n)]

    while not env.all_done:
        obs, mask = env.observe()
        active = env.active.copy()
        actions = np.asarray(policy(env, obs, mask))
        if not mask[active, actions[active]].all():
            raise ValueError("policy chose an illegal action")
        for i in np.flatnonzero(active & (actions != env.accept_action)):
            chains[i].append(PRIMITIVE_NAMES[int(actions[i])])
        _, done, finished = env.step(actions)
        for i in np.flatnonzero(active & (actions == env.accept_action) & ~done):
            chains[i].append("REJECTED")
        idx = finished["env"]
        n_rejections[idx] = finished["n_rejections"]
        correct[idx] = finished["correct"]
        held_by[idx] = finished["held_by"]
        n_probes[idx] = finished["n_probes"]
        cost[idx] = finished["cost"]
        used[idx] = finished["used"]
        returns[idx] = finished["return"]

    metrics = {
        "n_items": int(n),
        "accuracy": float(correct.mean()),
        "avg_cost": float(cost.mean()),
        "llm_rate": float(used[:, -1].mean()),
        "avg_probes": float(n_probes.mean()),
        "reward": float(returns.mean()),
        "avg_feedback": float(n_rejections.mean()),
        "first_accuracy": float((correct & (n_rejections == 0)).mean()),
    }
    for p, name in enumerate(PRIMITIVE_NAMES[:n_prim]):
        metrics[f"solved_{name}"] = float((correct & (held_by == p)).mean())
        metrics[f"probed_{name}"] = float(used[:, p].mean())

    if return_episodes:
        episodes = {
            "item": np.asarray(items),
            "correct": correct,
            "held_by": held_by,
            "n_probes": n_probes,
            "n_rejections": n_rejections,
            "cost": cost,
            "return": returns,
            "chain": [">".join(chain) for chain in chains],
        }
        return metrics, episodes
    return metrics
