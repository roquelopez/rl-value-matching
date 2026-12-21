"""Figures of the report, drawn from the saved runs.

    python -m selector.figures          # -> figures/*.png

Needs `results/summary.csv` (python -m selector.aggregate) and
`results/baselines/gdc.csv` (python -m selector.baselines).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, INK, MUTED = "#8a8a8a", "#191919", "#666666"
# One hue, light to dark, for an ordered hyperparameter.
BLUE_RAMP = ["#b9d6f6", "#8dbcf0", "#5fa0e8", "#257de0", "#1a62b5", "#124a8a", "#0b3260"]

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#b0b0b0", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def _save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / name, dpi=220)
    plt.close(fig)
    print(f"figures/{name}")


def _stats(frame, by, columns):
    """Mean and standard deviation over runs (folds x seeds) per variant."""
    grouped = frame.groupby(by, sort=True)[columns]
    return grouped.mean(), grouped.std()


def pareto(summary, baselines):
    """Cost vs accuracy of every reward formulation, against the heuristics."""
    runs = summary[summary.experiment == "reward_form"]
    base = baselines.groupby("method")[["accuracy", "avg_cost"]].mean()
    fig, ax = plt.subplots(figsize=(6.4, 4.0))

    cascade = base[base.index.str.startswith("cascade:")].sort_values("avg_cost")
    ax.plot(cascade.avg_cost, cascade.accuracy, color=GRAY, lw=1.5, marker="o", ms=3.5,
            label="confidence-threshold cascade (threshold swept)", zorder=2)
    extras = {"cascade_tuned": ("D", "tuned cascade"), "oracle": ("*", "oracle (uses gold)")}
    for method, (marker, label) in extras.items():
        ax.scatter(base.avg_cost[method], base.accuracy[method], marker=marker,
                   s=70 if marker == "*" else 34, color=INK, zorder=4)
        ax.annotate(label, (base.avg_cost[method], base.accuracy[method]),
                    xytext=(6, -11), textcoords="offset points", fontsize=8, color=INK)

    forms = [("accuracy", ORANGE, "s", "accuracy only"),
             ("linear_cost", BLUE, "o", "linear cost"),
             ("cost_regret", AQUA, "^", "cost regret")]
    for form, color, marker, label in forms:
        mean, std = _stats(runs[runs.reward == form], "cost_weight",
                           ["test_accuracy", "test_avg_cost"])
        ax.errorbar(mean.test_avg_cost, mean.test_accuracy, xerr=std.test_avg_cost,
                    yerr=std.test_accuracy, fmt="none", ecolor=color, elinewidth=0.7,
                    alpha=0.45, zorder=3)
        ax.plot(mean.test_avg_cost, mean.test_accuracy, color=color, lw=1.2,
                marker=marker, ms=6, mec="white", mew=1.0, label=f"PPO, {label}", zorder=5)
        if form != "accuracy":
            for weight, row in mean.iterrows():
                ax.annotate(f"{weight:g}", (row.test_avg_cost, row.test_accuracy),
                            xytext=(4, 5), textcoords="offset points", fontsize=7,
                            color=MUTED)
    ax.set_xlabel("average cost per value (test studies)")
    ax.set_ylabel("accuracy (test studies)")
    ax.set_title("Reward formulation moves the agent along the cost / accuracy curve\n"
                 "(numbers: cost weight; bars: std over 5 folds x 5 seeds)", loc="left")
    ax.legend(loc="lower right", fontsize=8)
    _save(fig, "pareto_reward.png")


def sweep_panels(summary):
    """Test accuracy and cost against each scalar hyperparameter."""
    panels = [("wrong_penalty", "wrong_penalty", "wrong-answer reward"),
              ("step_penalty", "step_penalty", "step penalty"),
              ("entropy", "ent_coef", "entropy coefficient"),
              ("gae_lambda", "gae_lambda", "GAE $\\lambda$"),
              ("learning_rate", "lr", "learning rate")]
    rows = [("test_accuracy", "test accuracy", BLUE),
            ("test_avg_cost", "avg cost per value", ORANGE),
            ("selected_steps", "steps to best\ncheckpoint", GRAY)]
    fig, axes = plt.subplots(len(rows), len(panels), figsize=(11, 5.4), sharex="col",
                             sharey="row")
    for col, (experiment, key, label) in enumerate(panels):
        runs = summary[summary.experiment == experiment]
        mean, std = _stats(runs, key, [r[0] for r in rows])
        positions = np.arange(len(mean))
        for row, (metric, ylabel, color) in enumerate(rows):
            ax = axes[row, col]
            ax.errorbar(positions, mean[metric], yerr=std[metric], color=color, lw=1.5,
                        marker="o", ms=4.5, capsize=2, elinewidth=0.8)
            if col == 0:
                ax.set_ylabel(ylabel)
            if row == len(rows) - 1:
                ax.set_xticks(positions)
                ax.set_xticklabels([f"{v:g}" for v in mean.index], rotation=45)
                ax.set_xlabel(label)
    fig.suptitle("One hyperparameter at a time (mean and std over 5 folds x 5 seeds)",
                 x=0.07, ha="left", fontsize=10)
    fig.tight_layout()
    _save(fig, "sweeps.png")


def learning_curves(experiment, key, label, name):
    """Validation curves per value of one hyperparameter (mean over runs)."""
    frames = []
    for path in (RESULTS / experiment).glob("*/curve.csv"):
        variant = path.parent.name.split("__")[0]
        curve = pd.read_csv(path)
        curve["value"] = float(variant.split("=")[1])
        frames.append(curve)
    curves = pd.concat(frames)
    values = sorted(curves.value.unique())
    panels = [("val_accuracy", "validation accuracy"),
              ("val_llm_rate", "share of values sent to the LLM"),
              ("entropy", "policy entropy (training)")]
    fig, axes = plt.subplots(1, len(panels), figsize=(11, 3.1))
    for ax, (metric, title) in zip(axes, panels):
        for value, color in zip(values, BLUE_RAMP[-len(values):]):
            mean = curves[curves.value == value].groupby("steps")[metric].mean().dropna()
            ax.plot(mean.index / 1000, mean.values, color=color, lw=1.6, label=f"{value:g}")
        ax.set_title(title, loc="left")
        ax.set_xlabel("environment steps (thousands)")
    axes[-1].legend(title=label, fontsize=7.5, title_fontsize=8, ncol=2)
    fig.tight_layout()
    _save(fig, name)


def architecture(summary):
    """Accuracy and cost per network architecture."""
    runs = summary[summary.experiment == "architecture"].copy()
    runs["label"] = (runs.hidden.str.replace("x", " x ") + np.where(runs.shared_trunk, ", shared", "")
                     + np.where(runs.activation == "relu", ", ReLU", ""))
    order = runs.groupby("label").n_parameters.mean().sort_values().index
    mean, std = _stats(runs, "label", ["test_accuracy", "test_avg_cost", "train_accuracy"])
    params = runs.groupby("label").n_parameters.mean()
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.0), sharey=True)
    positions = np.arange(len(order))
    for ax, metric, title, color in [(axes[0], "test_accuracy", "test accuracy", BLUE),
                                     (axes[1], "test_avg_cost", "avg cost per value", ORANGE)]:
        ax.errorbar(mean[metric][order], positions, xerr=std[metric][order], fmt="o",
                    color=color, ms=5, capsize=2, elinewidth=0.9)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(positions)
    axes[0].set_yticklabels([f"{label}  ({int(params[label]):,} params)" for label in order])
    fig.tight_layout()
    _save(fig, "architecture.png")


def main():
    summary = pd.read_csv(RESULTS / "summary.csv")
    baselines = pd.read_csv(RESULTS / "baselines" / "gdc.csv")
    pareto(summary, baselines)
    sweep_panels(summary)
    learning_curves("entropy", "ent_coef", "entropy coef.", "curves_entropy.png")
    learning_curves("gae_lambda", "gae_lambda", "GAE $\\lambda$", "curves_gae_lambda.png")
    architecture(summary)


if __name__ == "__main__":
    main()
