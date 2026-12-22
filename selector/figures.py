"""Figures of the report, drawn from the saved runs.

    python -m selector.figures [--dataset general]     # -> figures/*.png

Needs `results/summary.csv` (python -m selector.aggregate),
`results/baselines.csv` (python -m selector.baselines) and, for the
learning curves, the per-run folders written by the sweep.
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from selector.data import DEFAULT_DATASET, ROOT, figures_dir, results_dir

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


DATASET = DEFAULT_DATASET


def _save(fig, name):
    """Write `fig` to the figures folder of the dataset and close it."""
    out = figures_dir(DATASET)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / name, dpi=220)
    plt.close(fig)
    print((out / name).relative_to(ROOT))


def _stats(frame, by, columns):
    """Mean and standard deviation over runs (folds x seeds) per variant."""
    grouped = frame.groupby(by, sort=True)[columns]
    return grouped.mean(), grouped.std()


def _label_runs(ax, mean, color, gap=0.02):
    """Label the cost weights of a curve, merging points that sit on top of each other."""
    weights, clusters = list(mean.index), []
    for weight in weights:
        point = mean.loc[weight]
        last = mean.loc[clusters[-1][-1]] if clusters else None
        if last is not None and abs(point.test_avg_cost - last.test_avg_cost) < gap \
                and abs(point.test_accuracy - last.test_accuracy) < gap:
            clusters[-1].append(weight)
        else:
            clusters.append([weight])
    for cluster in clusters:
        point = mean.loc[cluster].mean()
        if len(cluster) == 1:
            text = f"w = {cluster[0]:g}"
        elif cluster[0] == weights[0]:
            text = f"w ≤ {cluster[-1]:g}"
        elif cluster[-1] == weights[-1]:
            text = f"w ≥ {cluster[0]:g}"
        else:
            text = f"w = {cluster[0]:g} to {cluster[-1]:g}"
        # The low-weight cluster sits next to its neighbour: its label goes lower.
        offset = (2, -25) if text.startswith("w ≤") else (7, -11)
        ax.annotate(text, (point.test_avg_cost, point.test_accuracy), xytext=offset,
                    textcoords="offset points", fontsize=7.5, color=color)


def pareto(summary, baselines):
    """Cost vs accuracy of every reward formulation, against the non-learned rules."""
    runs = summary[summary.experiment == "reward_form"]
    base = baselines.groupby("method")[["accuracy", "avg_cost"]].mean()
    fig, ax = plt.subplots(figsize=(6.6, 4.1))

    cascade = base[base.index.str.startswith("cascade:")].sort_values("avg_cost")
    ax.plot(cascade.avg_cost, cascade.accuracy, color=GRAY, lw=1.5, marker="o", ms=3.5,
            label="confidence-threshold cascade (threshold swept)", zorder=2)
    references = [("cascade_tuned", "D", 34, "tuned cascade", (8, -3)),
                  ("single:llm", "X", 44, "LLM only", (7, 8))]
    for method, marker, size, label, offset in references:
        ax.scatter(base.avg_cost[method], base.accuracy[method], marker=marker, s=size,
                   color=INK, zorder=6)
        ax.annotate(label, (base.avg_cost[method], base.accuracy[method]), xytext=offset,
                    textcoords="offset points", fontsize=8, color=INK)

    forms = [("linear_cost", BLUE, "o", "PPO, linear cost"),
             ("cost_regret", AQUA, "^", "PPO, cost regret")]
    for form, color, marker, label in forms:
        mean, std = _stats(runs[runs.reward == form], "cost_weight",
                           ["test_accuracy", "test_avg_cost"])
        ax.errorbar(mean.test_avg_cost, mean.test_accuracy, yerr=std.test_accuracy,
                    fmt="none", ecolor=color, elinewidth=0.7, alpha=0.4, zorder=3)
        ax.plot(mean.test_avg_cost, mean.test_accuracy, color=color, lw=1.2,
                marker=marker, ms=6, mec="white", mew=1.0, label=label, zorder=5)
    # The two curves share their end points, so those are labelled once.
    _label_runs(ax, _stats(runs[runs.reward == "linear_cost"], "cost_weight",
                           ["test_accuracy", "test_avg_cost"])[0], MUTED)
    regret = _stats(runs[runs.reward == "cost_regret"], "cost_weight",
                    ["test_accuracy", "test_avg_cost"])[0]
    ax.annotate("w = 1", (regret.test_avg_cost[1.0], regret.test_accuracy[1.0]),
                xytext=(-8, 8), textcoords="offset points", fontsize=7.5, color=MUTED)
    only = runs[runs.reward == "accuracy"]
    fig.text(0.125, -0.02,
             f"PPO with the accuracy-only reward coincides with LLM only: "
             f"{only.test_accuracy.mean():.3f} accuracy at cost {only.test_avg_cost.mean():.2f}.",
             fontsize=7.5, color=MUTED)
    ax.set_xlabel("average cost per value (test tables)")
    ax.set_ylabel("accuracy (test tables)")
    ax.set_title("The cost weight w decides where the agent lands on the cost / accuracy curve\n"
                 "(bars: std of accuracy over 5 folds x 5 seeds)", loc="left")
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
    for path in (results_dir(DATASET) / experiment).glob("*/curve.csv"):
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


def feedback(summary):
    """What a user who rejects wrong answers buys, and what it costs the user."""
    panels = [("feedback_rounds", "feedback_rounds", "rejections the user allows per value"),
              ("feedback_cost", "feedback_cost", "cost of one rejection (one allowed)")]
    rows = [("test_accuracy", "final accuracy", BLUE),
            ("test_first_accuracy", "accuracy of the\nfirst answer", BLUE),
            ("test_avg_cost", "avg primitive cost\nper value", ORANGE),
            ("test_avg_feedback", "rejections\nper value", AQUA)]
    fig, axes = plt.subplots(len(rows), len(panels), figsize=(6.6, 6.2), sharex="col",
                             sharey="row")
    for col, (experiment, key, label) in enumerate(panels):
        mean, std = _stats(summary[summary.experiment == experiment], key, [r[0] for r in rows])
        positions = np.arange(len(mean))
        for row, (metric, ylabel, color) in enumerate(rows):
            ax = axes[row, col]
            ax.errorbar(positions, mean[metric], yerr=std[metric], color=color, lw=1.5,
                        marker="o", ms=4.5, capsize=2, elinewidth=0.8)
            if col == 0:
                ax.set_ylabel(ylabel)
        axes[-1, col].set_xticks(positions)
        axes[-1, col].set_xticklabels([f"{v:g}" for v in mean.index])
        axes[-1, col].set_xlabel(label)
    fig.suptitle("User feedback (mean and std over 5 folds x 5 seeds)", x=0.1, ha="left",
                 fontsize=10)
    fig.tight_layout()
    _save(fig, "feedback.png")


def by_benchmark(summary, baselines):
    """Accuracy and LLM use on each benchmark: the agent against simple rules."""
    names = [c[len("test_"):-len("_accuracy")] for c in summary.columns
             if c.startswith("test_") and c.endswith("_accuracy")
             and c not in ("test_accuracy", "test_first_accuracy")]
    runs = summary[summary.experiment == "baseline"]
    rules = baselines.groupby(["benchmark", "method"])[["accuracy", "llm_rate"]].mean()
    methods = [("single:semantic", "semantic only", GRAY, "s"),
               ("cascade_tuned", "tuned cascade", INK, "D"),
               ("PPO", "PPO (baseline reward)", BLUE, "o"),
               ("single:llm", "LLM only", ORANGE, "^")]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.9), sharey=True)
    positions = np.arange(len(names))
    for ax, metric, title in [(axes[0], "accuracy", "accuracy"),
                              (axes[1], "llm_rate", "share of values sent to the LLM")]:
        for method, label, color, marker in methods:
            if method == "PPO":
                values = [runs[f"test_{n}_{metric}"].mean() for n in names]
            else:
                values = [rules.loc[(n, method), metric] for n in names]
            ax.scatter(values, positions, color=color, marker=marker, s=34, label=label,
                       zorder=3, edgecolor="white", linewidth=0.8)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(positions)
    axes[0].set_yticklabels(names)
    axes[0].invert_yaxis()
    axes[1].legend(fontsize=7.5, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    _save(fig, "by_benchmark.png")


def main():
    """Draw every figure the available results allow."""
    global DATASET
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", default="general")
    DATASET = parser.parse_args().dataset
    summary = pd.read_csv(results_dir(DATASET) / "summary.csv")
    baselines = pd.read_csv(results_dir(DATASET) / "baselines.csv")
    if "benchmark" in baselines:
        if baselines.benchmark.nunique() > 1:
            by_benchmark(summary, baselines)
        baselines = baselines[baselines.benchmark == "all"]
    pareto(summary, baselines)
    sweep_panels(summary)
    learning_curves("entropy", "ent_coef", "entropy coef.", "curves_entropy.png")
    learning_curves("gae_lambda", "gae_lambda", "GAE $\\lambda$", "curves_gae_lambda.png")
    architecture(summary)
    feedback(summary)


if __name__ == "__main__":
    main()
