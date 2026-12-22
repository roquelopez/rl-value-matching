"""The value-matching MDP, vectorised over many episodes at once.

One episode = one source value that has to be matched to a target vocabulary.

Actions   0..P-1  run primitive p: its candidate is put "on the table" (held)
                  and its self-reported confidence becomes observable.
          P       accept: commit to the held candidate and end the episode.

Observation (all gold-free):
    [ value/column features | order in which primitives were tried |
      confidence each tried primitive reported | which primitive's candidate is
      held (one-hot) | confidence of the held candidate ]

Action mask (returned next to the observation):
    * a primitive cannot be run twice;
    * accept is legal only once a candidate is held;
    * identity is a membership test whose outcome is visible in the features,
      so it is forced first when the source is in the vocabulary and removed
      when it is not.

The gold value is used only for the reward of the accept action, so the
policy can be run unchanged where no gold exists.

User feedback (optional, `RewardConfig.feedback_rounds > 0`): a user checks the
accepted answer. A wrong answer is *rejected* instead of ending the episode:
the agent pays `feedback_cost`, the rejected candidate is taken off the table
(any primitive that proposes the same string again is flagged as rejected) and
the agent goes on, now knowing what the answer is not. After `feedback_rounds`
rejections a wrong accept ends the episode as usual. The observation then has
one extra block: which tried primitives proposed a rejected candidate. The user
is simulated with the gold value, so a rejection is always right.

The environment replays precomputed primitive outcomes (`OutcomeTable`), which
is what makes hundreds of training runs affordable.
"""

from dataclasses import dataclass

import numpy as np

from selector.primitives import PRIMITIVE_COSTS


@dataclass
class RewardConfig:
    """Reward of one episode.

    probe p            : -cost_weight * cost[p]
    accept, correct    : +1 - step_penalty * (probes - 1)
                            + cost_weight * cheapest_solver_cost   (if regret)
    accept, wrong      : wrong_penalty

    With `regret=True` the cost charged over an episode nets out to
    cost_weight * (cost spent - cost of the cheapest primitive that solves the
    item): the agent pays only for what it spent *beyond what was necessary*.
    """

    cost_weight: float = 1.0
    step_penalty: float = 0.2
    wrong_penalty: float = -2.0
    regret: bool = True
    # User feedback: number of wrong answers the user will reject per value
    # (0 = no feedback) and what each rejection costs the agent.
    feedback_rounds: int = 0
    feedback_cost: float = 0.2


def make_reward(form, cost_weight=1.0, step_penalty=0.2, wrong_penalty=-2.0,
                feedback_rounds=0, feedback_cost=0.2):
    """The reward formulations compared in the report.

    accuracy     : cost is ignored, only the correctness of the answer counts.
    linear_cost  : every probe is charged its cost, scaled by `cost_weight`.
    cost_regret  : only the cost beyond the cheapest solver is charged, plus a
                   penalty per extra probe.
    """
    feedback = {"feedback_rounds": feedback_rounds, "feedback_cost": feedback_cost}
    if form == "accuracy":
        return RewardConfig(0.0, 0.0, wrong_penalty, regret=False, **feedback)
    if form == "linear_cost":
        return RewardConfig(cost_weight, 0.0, wrong_penalty, regret=False, **feedback)
    if form == "cost_regret":
        return RewardConfig(cost_weight, step_penalty, wrong_penalty, regret=True, **feedback)
    raise ValueError(f"unknown reward form: {form}")


class MatchingEnv:
    """Batched environment over the items of an `OutcomeTable`.

    Training mode (`num_envs` given): `num_envs` parallel episodes; a finished
    episode is replaced at once by a new item drawn from `items` (with
    `sample_weights`, if given).

    Evaluation mode (`num_envs=None`): exactly one episode per entry of
    `items`, in order, with no resets; `all_done` turns true at the end.
    """

    def __init__(
        self,
        table,
        items,
        reward,
        costs=PRIMITIVE_COSTS,
        num_envs=None,
        sample_weights=None,
        seed=0,
    ):
        """`items` are the rows of `table` to draw episodes from, `reward` a
        `RewardConfig`. `num_envs` selects training mode (see the class docstring);
        `sample_weights` gives the probability of drawing each item in that mode.
        """
        self.table = table
        self.items = np.asarray(items)
        self.reward = reward
        self.costs = np.asarray(costs, dtype=np.float32)
        self.n_prim = table.n_primitives
        self.accept_action = self.n_prim
        self.n_actions = self.n_prim + 1
        self.feedback = reward.feedback_rounds > 0
        self.obs_dim = table.feature_dim + (4 if self.feedback else 3) * self.n_prim + 1
        self.training = num_envs is not None
        self.n = num_envs if self.training else len(self.items)
        self.rng = np.random.default_rng(seed)
        self.sample_weights = sample_weights
        _, self.min_solver_cost = table.cheapest_solver(self.costs)

        n, p = self.n, self.n_prim
        self.item = np.zeros(n, dtype=np.int64)
        self.used = np.zeros((n, p), dtype=bool)
        self.order = np.zeros((n, p), dtype=np.float32)
        self.signal = np.zeros((n, p), dtype=np.float32)
        self.held_by = np.full(n, -1, dtype=np.int64)
        self.held_conf = np.zeros(n, dtype=np.float32)
        self.held_correct = np.zeros(n, dtype=bool)
        self.n_probes = np.zeros(n, dtype=np.int64)
        # Feedback state: rejections so far, and the primitives whose candidate
        # is a string the user already rejected (hidden until they are tried).
        self.n_rejections = np.zeros(n, dtype=np.int64)
        self.rejected = np.zeros((n, p), dtype=bool)
        self.cost_spent = np.zeros(n, dtype=np.float32)
        self.episode_return = np.zeros(n, dtype=np.float32)
        self.active = np.ones(n, dtype=bool)
        self._reset(np.arange(n))

    # ------------------------------------------------------------------ state
    def _reset(self, idx):
        """Start a new episode in the slots `idx`: a sampled item in training
        mode, the item of that slot in evaluation mode.
        """
        if len(idx) == 0:
            return
        if self.training:
            self.item[idx] = self.rng.choice(
                self.items, size=len(idx), p=self.sample_weights
            )
        else:
            self.item[idx] = self.items[idx]
        self.used[idx] = False
        self.order[idx] = 0.0
        self.signal[idx] = 0.0
        self.held_by[idx] = -1
        self.held_conf[idx] = 0.0
        self.held_correct[idx] = False
        self.n_probes[idx] = 0
        self.n_rejections[idx] = 0
        self.rejected[idx] = False
        self.cost_spent[idx] = 0.0
        self.episode_return[idx] = 0.0

    @property
    def all_done(self):
        """True once every episode has ended (evaluation mode)."""
        return not self.active.any()

    def observe(self):
        """(observation [n, obs_dim] float32, legal-action mask [n, P+1] bool)."""
        features = self.table.features[self.item]
        held_one_hot = np.zeros((self.n, self.n_prim), dtype=np.float32)
        has_held = self.held_by >= 0
        held_one_hot[np.flatnonzero(has_held), self.held_by[has_held]] = 1.0
        blocks = [features, self.order, self.signal, held_one_hot, self.held_conf[:, None]]
        if self.feedback:
            blocks.append((self.rejected & self.used).astype(np.float32))
        obs = np.concatenate(blocks, axis=1).astype(np.float32)

        mask = np.zeros((self.n, self.n_actions), dtype=bool)
        mask[:, : self.n_prim] = ~self.used
        mask[:, self.accept_action] = has_held
        in_vocabulary = features[:, 0] == 1.0
        force_identity = in_vocabulary & ~self.used[:, 0]
        mask[force_identity] = False
        mask[force_identity, 0] = True
        mask[~in_vocabulary, 0] = False
        # Nothing left to try and nothing held: the episode can only end.
        mask[~mask.any(axis=1), self.accept_action] = True
        return obs, mask

    # ------------------------------------------------------------------- step
    def step(self, actions):
        """Apply one action per episode.

        Returns (reward [n], done [n], finished) where `finished` describes
        the episodes that ended at this step (arrays aligned with each other).
        An accept that the user rejects does not end the episode.
        Call `observe()` for the next observation.
        """
        actions = np.asarray(actions)
        reward = np.zeros(self.n, dtype=np.float32)
        cfg = self.reward

        accept = (actions == self.accept_action) & self.active
        probe = np.flatnonzero((actions != self.accept_action) & self.active)

        if len(probe):
            prim = actions[probe]
            item = self.item[probe]
            conf = self.table.conf[item, prim]
            # A candidate the user already rejected is not put on the table again.
            has_cand = self.table.has_cand[item, prim] & ~self.rejected[probe, prim]

            self.order[probe, prim] = 1.0 / (self.n_probes[probe] + 1)
            self.n_probes[probe] += 1
            self.used[probe, prim] = True
            # 0 = untried, -1 = abstained, (0, 1] = confidence it reported.
            self.signal[probe, prim] = np.where(
                conf < 0, -1.0, np.clip(conf, 0.01, 1.0)
            )
            new_held = probe[has_cand]
            self.held_by[new_held] = prim[has_cand]
            self.held_conf[new_held] = np.clip(conf[has_cand], 0.0, 1.0)
            self.held_correct[new_held] = self.table.correct[item, prim][has_cand]

            self.cost_spent[probe] += self.costs[prim]
            reward[probe] = -cfg.cost_weight * self.costs[prim]

        done = np.flatnonzero(accept)
        if self.feedback and len(done):
            # The user rejects a wrong answer while rejections remain: the
            # episode goes on without that candidate.
            wrong = (self.held_by[done] >= 0) & ~self.held_correct[done]
            rejected = done[wrong & (self.n_rejections[done] < cfg.feedback_rounds)]
            if len(rejected):
                candidates = self.table.cand_id[self.item[rejected]]
                held_candidate = candidates[np.arange(len(rejected)), self.held_by[rejected]]
                self.rejected[rejected] |= candidates == held_candidate[:, None]
                self.n_rejections[rejected] += 1
                self.held_by[rejected] = -1
                self.held_conf[rejected] = 0.0
                self.held_correct[rejected] = False
                reward[rejected] = -cfg.feedback_cost
                accept[rejected] = False
                done = np.flatnonzero(accept)
        if len(done):
            is_correct = (self.held_by[done] >= 0) & self.held_correct[done]
            success = 1.0 - cfg.step_penalty * np.maximum(self.n_probes[done] - 1, 0)
            if cfg.regret:
                success = success + cfg.cost_weight * self.min_solver_cost[self.item[done]]
            reward[done] = np.where(is_correct, success, cfg.wrong_penalty)

        self.episode_return += reward
        finished = {
            "env": done,
            "item": self.item[done].copy(),
            "correct": (self.held_by[done] >= 0) & self.held_correct[done],
            "held_by": self.held_by[done].copy(),
            "n_probes": self.n_probes[done].copy(),
            "n_rejections": self.n_rejections[done].copy(),
            "cost": self.cost_spent[done].copy(),
            "used": self.used[done].copy(),
            "return": self.episode_return[done].copy(),
        }
        if self.training:
            self._reset(done)
        else:
            self.active[done] = False
        return reward, accept, finished


def balanced_sample_weights(table, items, costs=PRIMITIVE_COSTS):
    """Sampling weights that draw every cheapest-solver class equally often.

    Most values are solved by the free identity primitive; sampled uniformly
    they dominate the batch and the agent sees few of the items where its
    decision matters. The class of an item is the cheapest primitive that
    solves it (or "unsolved").
    """
    label, _ = table.cheapest_solver(costs)
    label = label[items]
    classes, counts = np.unique(label, return_counts=True)
    count_of = dict(zip(classes, counts))
    weights = np.array([1.0 / (len(classes) * count_of[c]) for c in label])
    return weights / weights.sum()
