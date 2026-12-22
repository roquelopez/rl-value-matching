"""Proximal Policy Optimization (Schulman et al., 2017) in plain PyTorch.

Three pieces, each small enough to read in one go:

    ActorCritic   policy and value networks with action masking
    compute_gae   Generalized Advantage Estimation (Schulman et al., 2016)
    ppo_update    the clipped-surrogate update on one rollout
"""

import numpy as np
import torch
import torch.nn as nn

_ACTIVATIONS = {"tanh": nn.Tanh, "relu": nn.ReLU}


def _layer(in_dim, out_dim, gain):
    """Linear layer with orthogonal weights (scaled by `gain`) and zero bias."""
    layer = nn.Linear(in_dim, out_dim)
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


def _mlp(in_dim, hidden, activation):
    """Stack of hidden layers; returns (module, output width)."""
    layers, width = [], in_dim
    for size in hidden:
        layers += [_layer(width, size, np.sqrt(2)), _ACTIVATIONS[activation]()]
        width = size
    return nn.Sequential(*layers), width


class ActorCritic(nn.Module):
    """Policy pi(a|s) and state value V(s).

    hidden=()          linear policy and value (no hidden layer)
    shared_trunk=True  one MLP feeds both heads; otherwise two separate MLPs
    """

    def __init__(self, obs_dim, n_actions, hidden=(64, 64), activation="tanh",
                 shared_trunk=False):
        """Build the policy and value networks for observations of size `obs_dim`
        and `n_actions` actions; `hidden` lists the hidden layer sizes.
        """
        super().__init__()
        self.shared_trunk = shared_trunk
        self.policy_body, width = _mlp(obs_dim, hidden, activation)
        if shared_trunk:
            self.value_body = self.policy_body
        else:
            self.value_body, _ = _mlp(obs_dim, hidden, activation)
        # Small policy gain: the initial policy is close to uniform.
        self.policy_head = _layer(width, n_actions, 0.01)
        self.value_head = _layer(width, 1, 1.0)

    def forward(self, obs, mask):
        """Masked action distribution and value for a batch of observations."""
        logits = self.policy_head(self.policy_body(obs))
        # Illegal actions get a huge negative logit, i.e. probability zero.
        logits = logits.masked_fill(~mask, -1e9)
        value = self.value_head(self.value_body(obs)).squeeze(-1)
        return torch.distributions.Categorical(logits=logits), value

    @torch.no_grad()
    def act(self, obs, mask, greedy=False):
        """Choose one action per observation: sampled, or the most probable one
        if `greedy`. Returns (action, its log-probability, state value).
        """
        dist, value = self.forward(obs, mask)
        action = dist.probs.argmax(dim=-1) if greedy else dist.sample()
        return action, dist.log_prob(action), value

    def n_parameters(self):
        """Number of trainable parameters (a shared trunk is counted once)."""
        return sum(p.numel() for p in set(self.parameters()))


def compute_gae(rewards, values, dones, last_value, gamma, gae_lambda):
    """Advantages and value targets for a rollout of shape [T, N].

    dones[t] = 1 when the episode ended *at* step t, so nothing after it is
    bootstrapped into step t.

        delta_t = r_t + gamma * V(s_{t+1}) * (1 - done_t) - V(s_t)
        A_t     = delta_t + gamma * lambda * (1 - done_t) * A_{t+1}

    lambda = 0 is the one-step TD error (low variance, biased by V);
    lambda = 1 is the Monte-Carlo return minus V (unbiased, high variance).
    """
    steps = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    next_advantage = torch.zeros_like(last_value)
    next_value = last_value
    for t in reversed(range(steps)):
        not_done = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * not_done - values[t]
        next_advantage = delta + gamma * gae_lambda * not_done * next_advantage
        advantages[t] = next_advantage
        next_value = values[t]
    return advantages, advantages + values


def ppo_update(model, optimizer, batch, *, clip_coef, vf_coef, ent_coef,
               epochs, minibatches, max_grad_norm, normalize_advantages=True,
               generator=None):
    """Several epochs of minibatch updates on one rollout.

    `batch` holds flat tensors: obs, mask, actions, log_probs (of the policy
    that collected the data), advantages, returns. Returns diagnostics
    averaged over the minibatches.
    """
    size = batch["obs"].shape[0]
    minibatch_size = size // minibatches
    stats = {"policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": [],
             "clip_fraction": []}

    for _ in range(epochs):
        permutation = torch.randperm(size, generator=generator)
        for start in range(0, minibatch_size * minibatches, minibatch_size):
            idx = permutation[start : start + minibatch_size]
            dist, value = model(batch["obs"][idx], batch["mask"][idx])
            log_prob = dist.log_prob(batch["actions"][idx])
            log_ratio = log_prob - batch["log_probs"][idx]
            ratio = log_ratio.exp()

            advantage = batch["advantages"][idx]
            if normalize_advantages:
                advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)

            # Clipped surrogate objective: no gain from moving the policy
            # further than `clip_coef` away from the one that took the data.
            policy_loss = -torch.min(
                ratio * advantage,
                ratio.clamp(1 - clip_coef, 1 + clip_coef) * advantage,
            ).mean()
            value_loss = 0.5 * (value - batch["returns"][idx]).pow(2).mean()
            entropy = dist.entropy().mean()
            loss = policy_loss + vf_coef * value_loss - ent_coef * entropy

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                stats["policy_loss"].append(policy_loss.item())
                stats["value_loss"].append(value_loss.item())
                stats["entropy"].append(entropy.item())
                stats["approx_kl"].append(((ratio - 1) - log_ratio).mean().item())
                stats["clip_fraction"].append(
                    ((ratio - 1).abs() > clip_coef).float().mean().item()
                )
    return {key: float(np.mean(values)) for key, values in stats.items()}
