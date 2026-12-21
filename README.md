# Deep RL design choices for cost-aware biomedical value matching

Course project (Deep Learning, Fall 2026).

**Research question.** A PPO agent has to map a value from a biomedical dataset
(e.g. `"Stage 2a"`) to the right term of a standard vocabulary (e.g.
`"Stage IIA"`). It can try cheap string matchers or call an expensive LLM. How
do the **reward design**, the **network architecture** and the **PPO training
choices** (exploration, variance reduction) change what the agent learns and
where it lands on the cost / accuracy trade-off?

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
| `llm` | an LLM picks the term from the vocabulary | 0.80 |

The agent observes only gold-free signals: string-similarity features of the
value against the vocabulary, six categorical features of the column pair,
which primitives it has tried and the confidence each one reported. The gold
answer is used only for the reward of the accept action.

## Data and evaluation protocol

- **Dataset.** GDC value matching: 10 cancer proteogenomic studies whose
  clinical values are mapped to the NCI Genomic Data Commons vocabulary. 221
  column pairs, 3,374 unique source values.
- **Split.** By *study*, 5 folds of 2 studies each: one fold is the test set,
  the next one the validation set, the other three the training set. The agent
  is always tested on studies it never saw (`selector/data.py`).
- **Model selection.** The checkpoint with the best validation reward is the
  one evaluated on the test studies.
- **Repetitions.** Every setting is trained on 5 folds × 5 seeds = 25 runs.
- **Metrics.** Accuracy, average cost per value, share of values sent to the
  LLM, number of primitives tried.
- **Transfer.** Each agent is also tested, without retraining, on two
  non-biomedical benchmarks (`wt`: web tables, `ss`: spreadsheets).

Training needs millions of environment steps, so the primitives are run
**once** on every value (`selector/precompute.py`) and the environment replays
the recorded outcomes. One training run takes about 5 seconds on a laptop CPU.

## Setup

```bash
conda create -n rl_selector python=3.11 && conda activate rl_selector
pip install -r requirements.txt
pytest -q                      # 25 tests, a few seconds
```

No GPU, API key or network access is needed: the precomputed outcomes
(`data/outcomes/`) and the recorded LLM answers (`data/llm_answers/`) are in
the repository.

## Reproducing the results

```bash
python -m selector.baselines --dataset gdc     # non-learned baselines (10 s)
python -m selector.sweep --workers 8           # all experiments (about 30 min)
python -m selector.aggregate                   # -> results/summary.csv
```

A single run, with the training curve printed:

```bash
python -m selector.train --reward linear_cost --cost-weight 0.5 --seed 0 --fold 0
```

Other entry points:

```bash
python -m selector.sweep --list                # every run of every experiment
python -m selector.sweep --exp entropy         # one experiment
sbatch scripts/sweep.sbatch                    # the sweep as a SLURM array (optional)
python -m selector.precompute                  # rebuild data/outcomes/ (1 min)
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

Reward formulations (`selector/env.py`), with `c` the cost of a primitive and
`w` the cost weight:

- **accuracy**: +1 for a correct answer, the wrong-answer penalty otherwise.
- **linear cost**: as above, and every primitive tried costs `w·c`.
- **cost regret**: only the cost spent *beyond the cheapest primitive that
  solves the value* is charged, plus a step penalty per extra primitive.

Non-learned baselines (`selector/baselines.py`): each primitive alone, a random
policy, a cheapest-first cascade with a confidence threshold (swept, and tuned
per primitive on the training studies), and a gold-based oracle.

## Baseline hyperparameters

| | |
|---|---|
| Policy / value networks | separate MLPs, 2 hidden layers of 64, tanh, orthogonal init |
| Observation / actions | 31 features / 5 primitives + accept, with action masking |
| Training budget | 300,000 environment steps (64 parallel episodes × 32 steps per update) |
| PPO | 4 epochs, 4 minibatches, clip 0.2, Adam, lr 3e-4 annealed linearly |
| Discount γ, GAE λ | 0.99, 0.95 |
| Entropy / value coefficients | 0.01 / 0.5, gradient norm clipped at 0.5 |
| Reward | cost regret, cost weight 1, step penalty 0.2, wrong answer −2 |
| Sampling | balanced over cheapest-solver classes |

Compute: everything in the report was run on one laptop CPU (Apple M3 Pro, 8
worker processes).

## Repository layout

```
selector/
  primitives.py   the five matching primitives
  features.py     gold-free features of a (value, vocabulary) pair
  precompute.py   runs every primitive once -> data/outcomes/
  data.py         outcome tables and the study-level split
  env.py          the MDP (vectorised), action masking, reward formulations
  ppo.py          actor-critic networks, GAE, the PPO update
  evaluate.py     one scorer for the agent and for every baseline
  baselines.py    non-learned baselines
  train.py        one training run
  sweep.py        the experiment grids, parallel / SLURM runner
  aggregate.py    collects runs into results/summary.csv
tests/            unit tests (environment, rewards, GAE, PPO, pipeline)
data/datasets/    the benchmarks as column pairs with gold mappings
data/llm_answers/ recorded LLM answers (no API call is made here)
data/outcomes/    precomputed primitive outcomes
results/          saved runs: config, curve, metrics, per-item episodes
```

## Acknowledgments

- The matching primitives, the features, the datasets in `data/datasets/` and
  the recorded LLM answers come from the authors' own research project on
  value matching. That project trains its agent with Ray RLlib on LLM-generated
  synthetic data; none of that is used here. The environment, the PPO
  implementation, the reward formulations, the baselines and all experiments
  were written for this course project.
- The LLM answers were produced by Claude Sonnet 5.5 in that project and are
  only replayed here (`tools/export_llm_answers.py` documents the export).
- The PPO implementation follows Schulman et al. (2017) and the implementation
  details catalogued by Huang et al., "The 37 Implementation Details of PPO"
  (2022).
- A coding assistant (Claude Code) was used to write and test the code.
