# Other matchers

Third-party value-matching methods the agent is compared against. Each method
has one folder with the same shape:

| File | Runs in | Role |
|---|---|---|
| `repo/` | – | git submodule pointing at the method's repository |
| `driver.py` | this project's env | writes the column pairs in the method's input format, runs it, collects one prediction per value and scores it |
| `runner.py` | the method's own env | subprocess the driver starts once per column pair |
| `environment.yml` | – | conda env of the method |

```
other_matchers/
├── common.py     shared by the drivers: inputs, predictions, scoring on the agent's test folds
├── autofj/       repo → github.com/Asai-Yume/AutomaticFuzzyJoin   (fork, algorithm untouched)
│                 Auto-FuzzyJoin (Li et al., SIGMOD 2021): unsupervised fuzzy join, no LLM
├── lotus/        repo → github.com/Asai-Yume/lotus                (fork: bounded retries, request accounting)
│                 LOTUS semantic operators (Patel et al., 2024): every value is decided by an LLM
├── predictions/  <method>/<benchmark>.csv, one row per value (in git)
└── _work/        materialized inputs and raw outputs (not in git)
```

| Method | Uses an LLM | Uses labels | What it stands for |
|---|---|---|---|
| Auto-FuzzyJoin | no | no | what a dedicated string-matching method reaches without an LLM |
| LOTUS (`topk_verify`) | yes, on every value | no | an LLM-only pipeline |

## Setup

```bash
git submodule update --init --recursive      # fetch the two repositories

# Auto-FuzzyJoin: env `autofj` (the runner imports AutoFJ from repo/src)
conda env create -f other_matchers/autofj/environment.yml

# LOTUS: env `lotus`
conda env create -f other_matchers/lotus/environment.yml
/opt/miniconda3/envs/lotus/bin/pip install -e other_matchers/lotus/repo
```

`AUTOFJ_PYTHON` / `LOTUS_PYTHON` override the interpreter a driver starts
(default `/opt/miniconda3/envs/<env>/bin/python`).

## Running

From the project root, with the project's env active:

```bash
python -m other_matchers.autofj.driver                        # all four benchmarks (about an hour, CPU only)
python -m other_matchers.autofj.driver --datasets wt --limit 3   # smoke test
python -m other_matchers.lotus.driver --datasets wt --limit 3    # smoke test (a few LLM requests)
python -m other_matchers.lotus.driver                            # all four benchmarks
python -m other_matchers.lotus.driver --method sem_sim_join      # LOTUS retrieval only, no LLM
```

Both drivers take `--resume` (keep the column pairs that already finished) and
`--score-only` (recompute the scores from the saved predictions).

**LOTUS calls a paid LLM API.** With the default `topk_verify --top-k 5` it
sends up to five requests per value, about 170,000 for the four benchmarks.
`--lm-model` takes any litellm model string and the provider's API key is read
from the environment (see `lotus/runner.py`). Start with `--limit`.

## Protocol

- **Same inputs.** A method sees the column pairs of `data/datasets/`: the
  unique source values and the target vocabulary. No gold match is given to it.
- **One decision per value.** The prediction for a source value is the target
  the method returned. No answer (Auto-FuzzyJoin abstains to meet its precision
  target; the LLM of LOTUS may reject every candidate) counts as wrong.
- **Same test values.** The methods are not trained on our data, so the folds
  are used only for scoring: a method is scored on the test tables of each of
  the five folds, exactly the values the agent is tested on.

## Outputs

- `other_matchers/predictions/<method>/<benchmark>.csv`: column pair, source
  value, predicted value, whether it is a gold match, LLM requests.
- `results/general/other_matchers.csv`: one row per method, fold and benchmark
  (`all` = the pooled test split): accuracy, coverage (share of values the
  method answered), precision on the answered values, LLM requests per value.
