# Deep RL design choices for cost-aware value matching

Course project (Deep Learning, Fall 2026).

**Research question.** A PPO agent has to map a value from one table (e.g.
`"1. George Washington (1732-1799)"`) to the matching value of another table
(e.g. `"George Washington"`). It can try cheap string matchers or call an
expensive LLM. How do the **reward design**, the **network architecture** and
the **PPO training choices** (exploration, variance reduction) change what the
agent learns and where it lands on the cost / accuracy trade-off?

## Installation

Python 3.11, on CPU. Clone the repository, create an environment and install
the requirements:

```bash
git clone https://github.com/roquelopez/rl_selector.git
cd rl_selector
conda create -n rl_selector python=3.11 && conda activate rl_selector
pip install -r requirements.txt
```

Without conda, `python -m venv .venv && source .venv/bin/activate` works the
same way. Check the installation with the tests:

```bash
pytest -q                      # 31 tests, about 15 seconds
```

No GPU, API key or network access is needed to train and evaluate: the
precomputed outcomes (`data/outcomes/`) and the cached LLM answers
(`data/llm_answers/`) are in the repository. `sentence-transformers` is only
used to rebuild `data/outcomes/`. All five primitives are implemented in
`selector/primitives.py`; the `llm` primitive answers from its cache and only
calls the LLM (`litellm`, `json-repair` and an API key) for values the cache
does not cover, when run with `python -m selector.precompute --live-llm`.

The third-party methods (Auto-FuzzyJoin, LOTUS) are optional and run in their
own conda environments; see [other_matchers/README.md](other_matchers/README.md).

## The task

One episode is one source value. At each step the agent either runs one
*matching primitive*, which puts a candidate answer on the table together with
a confidence, or *accepts* the candidate on the table, which ends the episode.

| Primitive | What it does | Cost |
|---|---|---|
| `identity` | exact string membership | 0.00 |
| `lexical` | fuzzy string match (rapidfuzz) | 0.02 |
| `structural` | token / substring / acronym overlap | 0.05 |
| `semantic` | sentence-embedding cosine (all-MiniLM-L6-v2) | 0.08 |
| `llm` | an LLM picks the value from the target column | 0.80 |

The agent observes only gold-free signals: string-similarity features of the
value against the target column, six categorical features of the column pair,
which primitives it has tried and the confidence each one reported. The gold
answer is used only for the reward of the accept action.

**User feedback (extension).** Without feedback an episode ends with the
accepted answer. With feedback, a simulated user (the gold value) rejects a
wrong answer: the agent pays a feedback cost, the rejected candidate is taken
off the table and the episode continues. The number of rejections per value is
reported as the cost to the user.

## Data and evaluation protocol

Four public value-matching benchmarks, pooled into one dataset (`general`):
34,220 unique source values in 271 tables.

| Benchmark | Values | Tables | What it contains |
|---|---|---|---|
| `wt` | 3,043 | 32 | web tables, mostly syntactic transformations |
| `ss` | 3,710 | 108 | spreadsheet columns, syntactic transformations |
| `autofj` | 16,477 | 50 | fuzzy joins between entity names |
| `kbwt` | 10,990 | 81 | web tables whose mapping needs world knowledge |

- **Split.** By *table*, inside every benchmark, in 5 folds: one fold is the
  test set, the next one the validation set, the other three the training set.
  The agent is always tested on tables it never saw (`selector/data.py`).
- **Training data.** The gold matches of the training tables. No synthetic
  data and no curriculum are used.
- **Model selection.** The checkpoint with the best validation reward is the
  one evaluated on the test tables.
- **Repetitions.** Every setting is trained on 5 folds × 5 seeds = 25 runs.
- **Metrics.** Accuracy, average cost per value, share of values sent to the
  LLM, rejections per value (with feedback); overall and per benchmark.

Training needs millions of environment steps, so the primitives are run
**once** on every value (`selector/precompute.py`) and the environment replays
the recorded outcomes. One training run takes about 6 seconds on a laptop CPU.

## Reproducing the results

```bash
python -m selector.sweep --workers 8               # all experiments (about 35 min)
python -m selector.aggregate                       # -> results/summary.csv
python -m selector.baselines                       # non-learned baselines
python -m selector.baselines --feedback-rounds 1   # the same, with user feedback
python -m selector.classifier                      # supervised classifier baseline
python -m selector.figures                         # -> figures/*.png
```

A single run, with the training curve printed:

```bash
python -m selector.train --reward linear_cost --cost-weight 0.5 --seed 0 --fold 0
```

Other entry points:

```bash
python -m selector.sweep --list                # every run of every experiment
python -m selector.sweep --exp entropy         # one experiment
python -m selector.sweep --dataset autofj      # train on one benchmark only -> results/autofj/
sbatch scripts/sweep.sbatch                    # the sweep as a SLURM array (optional)
python -m selector.precompute                  # rebuild data/outcomes/ (5 min)
```

## Experiments

Every experiment changes one thing from the baseline agent
(`Config()` in `selector/train.py`); the grids are in `selector/sweep.py`.

| Experiment | What varies |
|---|---|
| `baseline` | nothing: PPO, cost-regret reward, 2×64 tanh MLPs |
| `reward_form` | accuracy-only vs linear cost vs cost-regret, cost weight 0.1 to 4 |
| `wrong_penalty` | reward of a wrong answer, 0 to −8 |
| `step_penalty` | penalty per extra primitive tried, 0 to 0.4 |
| `entropy` | entropy coefficient (exploration), 0 to 0.3 |
| `gae_lambda` | GAE λ (variance reduction), 0 to 1 |
| `architecture` | linear, 1 to 3 hidden layers, width 16 to 256, shared trunk, ReLU |
| `learning_rate` | 1e-4 to 3e-3 |
| `sampling` | class-balanced vs uniform sampling of training values |
| `feedback_rounds` | a user rejects wrong answers: 0 (none) to 3 rejections per value |
| `feedback_cost` | what one rejection costs the agent, 0 to 2 |

Reward formulations (`selector/env.py`), with `c` the cost of a primitive and
`w` the cost weight:

- **accuracy**: +1 for a correct answer, the wrong-answer penalty otherwise.
- **linear cost**: as above, and every primitive tried costs `w·c`.
- **cost regret**: only the cost spent *beyond the cheapest primitive that
  solves the value* is charged, plus a step penalty per extra primitive.

**Non-learned baselines** (`selector/baselines.py`): each primitive alone, a
random policy, a cheapest-first cascade with a confidence threshold (swept, and
tuned per primitive on the training tables).

**Classifier baseline** (`selector/classifier.py`). An MLP of the same size as
the policy, trained with cross-entropy to predict the cheapest primitive that
solves a value from its features; it runs that primitive and returns its answer.

**Other methods** (`other_matchers/`, see its README). Auto-FuzzyJoin (no LLM)
and LOTUS (an LLM decides every value), run from their own repositories (git
submodules) on the same column pairs and scored on the same test tables:

```bash
git submodule update --init --recursive
python -m other_matchers.autofj.driver             # -> results/other_matchers.csv
python -m other_matchers.lotus.driver              # calls a paid LLM API, see the README
```

## Main results

Test tables of the pooled benchmarks, mean over 5 folds × 5 seeds
(`results/`).

| Method | Accuracy | Avg cost | LLM rate | Rejections / value |
|---|---|---|---|---|
| Best cheap primitive alone (semantic) | 0.589 | 0.08 | 0% | – |
| Classifier | 0.830 | 0.29 | 35% | – |
| Tuned cascade | 0.899 | 0.47 | 47% | – |
| PPO, linear cost (w = 1) | 0.831 | 0.34 | 36% | – |
| PPO baseline, cost regret (w = 1) | 0.917 | 0.57 | 67% | – |
| LLM alone | 0.955 | 0.80 | 100% | – |
| Tuned cascade + user feedback (1 rejection) | 0.944 | 0.44 | 44% | 0.36 |
| PPO + user feedback (1 rejection) | 0.958 | 0.41 | 42% | 0.38 |

- The reward decides the regime: with a cost weight of 0.5 or less the agent
  calls the LLM on 99% of the values, with 2 or more it never does.
- Entropy coefficient and GAE λ change the accuracy by about 0.02 at most.
- With user feedback the agent learns to try a cheap primitive first and to
  escalate after a rejection.

## Baseline hyperparameters

| | |
|---|---|
| Policy / value networks | separate MLPs, 2 hidden layers of 64, tanh, orthogonal init |
| Observation / actions | 31 features (36 with feedback) / 5 primitives + accept, with action masking |
| Training budget | 300,000 environment steps (64 parallel episodes × 32 steps per update) |
| PPO | 4 epochs, 4 minibatches, clip 0.2, Adam, lr 3e-4 annealed linearly |
| Discount γ, GAE λ | 0.99, 0.95 |
| Entropy / value coefficients | 0.01 / 0.5, gradient norm clipped at 0.5 |
| Reward | cost regret, cost weight 1, step penalty 0.2, wrong answer −2 |
| Sampling | balanced over cheapest-solver classes |

Compute: everything in the report was run on one laptop CPU (Apple M3 Pro, 9
worker processes).

## Repository layout

```
selector/
  primitives.py   the five matching primitives
  features.py     gold-free features of a (value, target column) pair
  precompute.py   runs every primitive once -> data/outcomes/
  data.py         outcome tables, pooling of benchmarks, table-level split
  env.py          the MDP (vectorised), action masking, rewards, user feedback
  ppo.py          actor-critic networks, GAE, the PPO update
  evaluate.py     one scorer for the agent and for every baseline
  baselines.py    non-learned baselines
  classifier.py   supervised classifier baseline
  train.py        one training run
  sweep.py        the experiment grids, parallel / SLURM runner
  aggregate.py    collects runs into results/summary.csv
  figures.py      the figures of the report -> figures/
other_matchers/   third-party methods (Auto-FuzzyJoin, LOTUS) as git submodules, with drivers
tests/            unit tests (environment, rewards, feedback, GAE, PPO, pipeline)
data/datasets/    the benchmarks as column pairs with gold mappings
data/llm_answers/ cache of the LLM primitive (covers the benchmarks: no API call needed)
data/outcomes/    precomputed primitive outcomes
results/          aggregated results (per-run folders are not in git)
figures/          figures of the report
```

## Acknowledgments

- The matching primitives, the features, the formatted benchmarks in
  `data/datasets/` and the recorded LLM answers come from the authors' own
  research project on value matching. That project trains its agent with Ray
  RLlib on LLM-generated synthetic data with a curriculum; none of that is
  used here. The environment, the PPO implementation, the reward formulations,
  the user-feedback setting, the baselines and all experiments were written
  for this course project.
- The cached LLM answers were produced by Claude Sonnet 5.5 in that project
  (`tools/export_llm_answers.py` documents the export), with the same prompt
  as the `llm` primitive here.
- The PPO implementation follows Schulman et al. (2017) and the implementation
  details catalogued by Huang et al., "The 37 Implementation Details of PPO"
  (2022).
- A coding assistant (Claude Code) was used to write and test the code.
