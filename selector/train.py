"""Train one PPO agent and evaluate it on held-out tables.

    python -m selector.train --reward cost_regret --seed 0 --fold 0

Writes to `results/<experiment>/<run_name>/`:

    config.json     every hyperparameter of the run
    curve.csv       one row per PPO update (training and validation curves)
    metrics.json    train / val / test metrics of the selected checkpoint
    episodes.csv    what the agent did on every test item (for error analysis)
    model.pt        weights of the selected checkpoint

Model selection: the policy is evaluated greedily on the validation tables
every `eval_every` updates and the checkpoint with the best validation reward
(under the run's own reward function) is the one reported on the test tables.
"""

import argparse
import csv
import json
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch

from selector.data import load_table, results_dir, split_indices
from selector.env import MatchingEnv, balanced_sample_weights, make_reward
from selector.evaluate import evaluate, greedy_policy
from selector.ppo import ActorCritic, compute_gae, ppo_update
from selector.primitives import PRIMITIVE_COSTS, PRIMITIVE_NAMES



@dataclass
class Config:
    """Every setting of one training run. The defaults are the default agent of
    the report (cost-regret reward, 2x64 tanh networks, no user feedback).
    """

    # --- data ---
    dataset: str = "general"  # a benchmark or a pool of them (selector/data.py)
    fold: int = 0  # which fold of tables is the test set
    n_folds: int = 5
    seed: int = 0
    transfer: tuple = ()  # other benchmarks to test on, zero-shot
    # --- reward (selector/env.py) ---
    reward: str = "cost_regret"  # accuracy | linear_cost | cost_regret
    cost_weight: float = 1.0
    step_penalty: float = 0.2
    wrong_penalty: float = -2.0
    # --- user feedback (selector/env.py); 0 rounds = no feedback ---
    feedback_rounds: int = 0
    feedback_cost: float = 0.2
    # --- networks ---
    hidden: tuple = (64, 64)
    activation: str = "tanh"
    shared_trunk: bool = False
    # --- PPO ---
    total_steps: int = 300_000
    num_envs: int = 64
    rollout_steps: int = 32
    epochs: int = 4
    minibatches: int = 4
    lr: float = 3e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    normalize_advantages: bool = True
    balanced_sampling: bool = True
    # --- bookkeeping ---
    eval_every: int = 5  # updates between validation passes
    experiment: str = "default"
    variant: str = ""  # label of the setting under study (set by sweep.py)
    run_name: str = ""


def run_dir(config):
    """Folder of a run: `results/<experiment>/<run_name>/` (under
    `results/<dataset>/` for a dataset other than the default).
    """
    name = config.run_name or f"fold{config.fold}_seed{config.seed}"
    return results_dir(config.dataset) / config.experiment / name


def train(config, out_dir=None, verbose=True):
    """Train one agent; returns the metrics dict that is written to disk."""
    torch.set_num_threads(1)  # tiny networks: one thread per run, many runs in parallel
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    start_time = time.time()

    table = load_table(config.dataset)
    split = split_indices(table, config.fold, config.n_folds)
    reward = make_reward(
        config.reward, config.cost_weight, config.step_penalty, config.wrong_penalty,
        config.feedback_rounds, config.feedback_cost,
    )
    weights = (
        balanced_sample_weights(table, split["train"])
        if config.balanced_sampling
        else None
    )
    env = MatchingEnv(
        table, split["train"], reward, num_envs=config.num_envs,
        sample_weights=weights, seed=config.seed,
    )
    model = ActorCritic(
        env.obs_dim, env.n_actions, tuple(config.hidden), config.activation,
        config.shared_trunk,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, eps=1e-5)

    steps_per_update = config.num_envs * config.rollout_steps
    n_updates = max(1, config.total_steps // steps_per_update)
    T, N = config.rollout_steps, config.num_envs
    buffer = {
        "obs": torch.zeros(T, N, env.obs_dim),
        "mask": torch.zeros(T, N, env.n_actions, dtype=torch.bool),
        "actions": torch.zeros(T, N, dtype=torch.long),
        "log_probs": torch.zeros(T, N),
        "rewards": torch.zeros(T, N),
        "dones": torch.zeros(T, N),
        "values": torch.zeros(T, N),
    }

    curve = []
    best = {"reward": -np.inf, "update": 0, "state": None}
    obs, mask = env.observe()

    for update in range(1, n_updates + 1):
        if config.anneal_lr:
            optimizer.param_groups[0]["lr"] = config.lr * (1 - (update - 1) / n_updates)

        # ---- collect a rollout with the current (stochastic) policy ----
        ep_return, ep_correct, ep_cost, ep_llm = [], [], [], []
        for t in range(T):
            obs_t, mask_t = torch.from_numpy(obs), torch.from_numpy(mask)
            action, log_prob, value = model.act(obs_t, mask_t)
            step_reward, done, finished = env.step(action.numpy())
            buffer["obs"][t], buffer["mask"][t] = obs_t, mask_t
            buffer["actions"][t], buffer["log_probs"][t] = action, log_prob
            buffer["values"][t] = value
            buffer["rewards"][t] = torch.from_numpy(step_reward)
            buffer["dones"][t] = torch.from_numpy(done.astype(np.float32))
            ep_return.extend(finished["return"])
            ep_correct.extend(finished["correct"])
            ep_cost.extend(finished["cost"])
            ep_llm.extend(finished["used"][:, -1])
            obs, mask = env.observe()

        # ---- advantages, then the PPO update ----
        with torch.no_grad():
            _, last_value = model(torch.from_numpy(obs), torch.from_numpy(mask))
        advantages, returns = compute_gae(
            buffer["rewards"], buffer["values"], buffer["dones"], last_value,
            config.gamma, config.gae_lambda,
        )
        batch = {
            "obs": buffer["obs"].reshape(T * N, -1),
            "mask": buffer["mask"].reshape(T * N, -1),
            "actions": buffer["actions"].reshape(-1),
            "log_probs": buffer["log_probs"].reshape(-1),
            "advantages": advantages.reshape(-1),
            "returns": returns.reshape(-1),
        }
        stats = ppo_update(
            model, optimizer, batch,
            clip_coef=config.clip_coef, vf_coef=config.vf_coef,
            ent_coef=config.ent_coef, epochs=config.epochs,
            minibatches=config.minibatches, max_grad_norm=config.max_grad_norm,
            normalize_advantages=config.normalize_advantages, generator=generator,
        )
        values_flat, returns_flat = buffer["values"].reshape(-1), batch["returns"]
        explained_variance = 1 - (returns_flat - values_flat).var() / (
            returns_flat.var() + 1e-8
        )

        row = {
            "update": update,
            "steps": update * steps_per_update,
            "train_return": float(np.mean(ep_return)),
            "train_accuracy": float(np.mean(ep_correct)),
            "train_cost": float(np.mean(ep_cost)),
            "train_llm_rate": float(np.mean(ep_llm)),
            "explained_variance": float(explained_variance),
            **stats,
        }

        # ---- validation and model selection ----
        if update % config.eval_every == 0 or update == n_updates:
            val = evaluate(table, split["val"], greedy_policy(model), reward)
            row.update({f"val_{k}": val[k] for k in
                        ("reward", "accuracy", "avg_cost", "llm_rate", "avg_probes",
                         "avg_feedback")})
            if val["reward"] > best["reward"]:
                best = {
                    "reward": val["reward"],
                    "update": update,
                    "state": {k: v.clone() for k, v in model.state_dict().items()},
                }
            if verbose:
                print(
                    f"update {update:4d}/{n_updates} steps {row['steps']:7d} | "
                    f"train return {row['train_return']:+.3f} entropy {stats['entropy']:.3f} | "
                    f"val reward {val['reward']:+.3f} acc {val['accuracy']:.3f} "
                    f"cost {val['avg_cost']:.3f} llm {val['llm_rate']:.2f}"
                )
        curve.append(row)

    # ---- final evaluation of the selected checkpoint ----
    model.load_state_dict(best["state"])
    policy = greedy_policy(model)
    metrics = {
        "config": asdict(config),
        "selected_update": best["update"],
        "selected_steps": best["update"] * steps_per_update,
        "n_parameters": model.n_parameters(),
        "train_seconds": round(time.time() - start_time, 1),
        "final_entropy": curve[-1]["entropy"],
        "train": evaluate(table, split["train"], policy, reward),
        "val": evaluate(table, split["val"], policy, reward),
    }
    metrics["test"], episodes = evaluate(
        table, split["test"], policy, reward, return_episodes=True
    )
    # The same test episodes, broken down by benchmark.
    metrics["test_by_benchmark"] = {}
    benchmark = table.benchmark[episodes["item"]]
    used_llm = np.array(["llm" in chain.split(">") for chain in episodes["chain"]])
    for b, name in enumerate(table.benchmark_names):
        rows = benchmark == b
        if rows.any():
            metrics["test_by_benchmark"][name] = {
                "n_items": int(rows.sum()),
                "accuracy": float(episodes["correct"][rows].mean()),
                "avg_cost": float(episodes["cost"][rows].mean()),
                "llm_rate": float(used_llm[rows].mean()),
                "avg_feedback": float(episodes["n_rejections"][rows].mean()),
            }
    # Zero-shot transfer: the same policy on benchmarks from other domains.
    metrics["transfer"] = {}
    for other in config.transfer:
        try:
            other_table = load_table(other)
        except FileNotFoundError:
            continue
        metrics["transfer"][other] = evaluate(
            other_table, np.arange(other_table.n_items), policy, reward
        )

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "config.json", "w") as f:
            json.dump(asdict(config), f, indent=2)
        columns = list(dict.fromkeys(key for row in curve for key in row))
        with open(out_dir / "curve.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(curve)
        with open(out_dir / "episodes.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["item", "correct", "answered_by", "n_probes", "n_rejections",
                             "cost", "chain"])
            for i in range(len(episodes["item"])):
                held = episodes["held_by"][i]
                writer.writerow([
                    int(episodes["item"][i]), int(episodes["correct"][i]),
                    PRIMITIVE_NAMES[held] if held >= 0 else "none",
                    int(episodes["n_probes"][i]), int(episodes["n_rejections"][i]),
                    round(float(episodes["cost"][i]), 3),
                    episodes["chain"][i],
                ])
        torch.save(best["state"], out_dir / "model.pt")
        # Written last: its presence marks the run as complete (see sweep.py).
        with open(out_dir / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)

    if verbose:
        test = metrics["test"]
        print(
            f"TEST (fold {config.fold}, {test['n_items']} items): "
            f"accuracy {test['accuracy']:.4f}  avg cost {test['avg_cost']:.4f}  "
            f"LLM rate {test['llm_rate']:.3f}  [{metrics['train_seconds']}s]"
        )
    return metrics


def _parse_args():
    """Build a `Config` from the command line: one `--flag` per field."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for field in fields(Config):
        flag = f"--{field.name.replace('_', '-')}"
        if field.type is bool:
            parser.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"),
                                default=field.default)
        elif field.type is tuple:
            element = int if field.name == "hidden" else str
            parser.add_argument(flag, nargs="*", type=element, default=field.default)
        else:
            parser.add_argument(flag, type=field.type, default=field.default)
    args = vars(parser.parse_args())
    for key in ("hidden", "transfer"):
        args[key] = tuple(args[key])
    return Config(**args)


if __name__ == "__main__":
    config = _parse_args()
    train(config, out_dir=run_dir(config))
