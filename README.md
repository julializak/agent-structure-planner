# agent-structure-planner

Picks a multi-agent team structure per problem (GSM8K, HotpotQA, HumanEval), using a critic + coordinator loop adapted from Guo et al. 2024. Full plan in [PROJECT_SPEC.md](PROJECT_SPEC.md).

## Progress

- [x] Repo setup: config, requirements, folder layout
- [x] Step 1: data loading, train/test split, scorers
- [x] Step 2: team structures
- [x] Step 3: runner (smoke test: 5 structures x 15 tasks, $0.05; rerun from cache $0)
- [x] Step 4: pilot + cost estimate (5 structures x 21 tasks; full plan estimated at $4-15)
- [x] All benchmarks hooked up: loader for `data/final/`, train/test split, scorers for 13 of 15 cells (FollowBench and BigCodeBench left out for now)
- [x] Run all structures on all benchmarks (3,250 runs) + poster figures
- [x] `--model` option so the same benchmark can run on gpt-4o, results kept per model
- [x] Run all structures on all benchmarks with gpt-4o ($26.67) + comparison figures
- [x] Routing comparison: per-domain and per-cell pickers vs. fixed options and the oracle
- [ ] Step 5: menu on train
- [ ] Step 6: critic + coordinator, lessons
- [ ] Step 7: planner
- [ ] Step 8: evaluation and report

## Setup

Python 3.11+.

```
git clone <repo-url>
cd agent-structure-planner
python -m venv .venv
.venv\Scripts\activate        # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` installs AllenAI's `ifbench` from GitHub (the IFEval/IFBench rule checkers); it downloads a few NLTK files the first time it's imported.

Copy `.env.example` to `.env` and add your OpenAI key. Save it as UTF-8.

Settings are in `config.yaml`. Keep `seed: 1` so everyone gets the same split. (The 1,000-item caps in `data/final/` used seed 42; that's separate.)

## Running

Run from the repo root with the venv active.

`python -m pytest tests` runs the unit tests (scorers, structure checks, runner logic). They make no API calls.

**Step 1: data**

```
python scripts/prepare_data.py
```

`prepare_data.py` downloads GSM8K, HotpotQA and HumanEval from Hugging Face (cached in `~/.cache/huggingface`), samples 160 of each with the seed, and writes `data/train.jsonl` (180) and `data/test.jsonl` (300). Both files are committed, so you only need to rerun this to change the sample. The HF_TOKEN and symlink warnings on Windows can be ignored.

**Steps 2-3: structures and runner**

```
python scripts/run_menu.py --split train --structures all --per-type 5
```

Runs every structure in `structures/` on the first 5 tasks of each type and prints accuracy, tokens and cost per structure. Results go to `results/runs.jsonl`. Pairs already there are skipped, so you can stop and restart. API replies are cached in `cache/`, so a rerun costs nothing. Use `--structures single,debate` to pick structures, or leave out `--per-type` to run every task.

**Step 4: pilot**

```
python scripts/pilot.py
```

Runs every structure on the first 7 train tasks of each type (`pilot.per_type` in config), prints the same table, and estimates the cost of Steps 5-8 from the measured tokens per run, once with the configured meta model and once with gpt-4o.

**All benchmarks (`data/final/`)**

```
python scripts/run_benchmarks.py pilot
python scripts/run_benchmarks.py run
```

The split is in `data/splits.json`: 20 train and 30 test tasks from every domain x difficulty cell, seed 1. It's committed, so everyone runs the same tasks (`run_benchmarks.py split --force` rebuilds it). GPQA is included by ID; if your local GPQA file is missing, those tasks are skipped with a warning. FollowBench and BigCodeBench are left out for now (`split.exclude` in `config.yaml`), which leaves 13 cells.

`pilot` runs the 5 structures on 3 train tasks per cell (195 runs, about $0.08) and prints the usual table plus how many replies had no `FINAL ANSWER` line, to catch cut-off answers.

`run` runs the 5 structures on every task in the split (650 tasks, about 3,250 runs, roughly $1.50). Runs go to `results/benchmarks/gpt-4o-mini/runs.jsonl` (not committed). It can be stopped and restarted like `run_menu.py`, and the pilot's runs come free from the cache. At the end it saves two tables to the same folder:
- `summary.csv`: accuracy and avg tokens per structure, by cell, domain and difficulty, for train and test separately
- `baselines.csv`: single, best fixed, best per domain, random pick and oracle. Best fixed and best per domain are chosen on train, then scored on test.

`python scripts/run_benchmarks.py summary` rebuilds the tables without running anything.

To run the same tasks on a bigger model, add `--model` (it needs a price in `config.yaml`):

```
python scripts/run_benchmarks.py run --model gpt-4o --workers 8
```

Each model gets its own folder, `results/benchmarks/<model>/`, so nothing is overwritten. All 5 structures on gpt-4o cost about $25. Each run row now records `model` and `cost_usd` (the older gpt-4o-mini rows don't have them).

```
python scripts/plot_benchmarks.py
```

Makes 4 poster figures from `results/benchmarks/gpt-4o-mini/runs.jsonl` and saves them to `results/benchmarks/gpt-4o-mini/figures/` (`--model gpt-4o` for the other one): `heatmap.png` (team x cell), `accuracy_vs_tokens.png` (one panel per domain), `by_difficulty.png` and `baselines.png` (every team and the baselines, test set). The first three use train and test together (50 tasks per cell). Needs `run_benchmarks.py run` first.

```
python scripts/plot_compare.py
```

Puts both models on the same plots, saved to `results/benchmarks/compare/`: `comparison.csv` (accuracy, avg tokens and avg cost per task for each model and team) and 6 figures in `figures/`: `accuracy_by_team.png`, `accuracy_vs_cost.png`, `heatmaps.png` (both models' team x cell heatmaps, stacked), `heatmap_diff.png` (gpt-4o minus gpt-4o-mini, per team and cell), `by_difficulty.png` and `baselines.png` (every team and the baselines, test set). Needs `run` done for both models.

**Picking a model and structure per task**

```
python scripts/route.py
```

Compares ways of picking one of the 10 options (2 models x 5 structures) for each test task. Nothing is rerun: each pick's score and cost are looked up from the saved runs, and picks are learned on train only.
- `domain` / `cell`: the best option on train tasks from the same domain or domain/difficulty cell
- `oracle`: the best option per task, as an upper bound

"Best" is accuracy minus λ × cost ($ per 1,000 tasks), swept over a few λ values to trade accuracy for cost. Results go to `results/benchmarks/routing/`: `routing.csv` and `figures/accuracy_vs_cost.png`.

Commands for later steps get added here as they're finished.



**Step 5: ...**


**Step 6: ...**


**Step 7: ...**


**Step 8: Evaluation**

```
python scripts/evaluate.py gpt-4o-mini
python scripts/evaluate.py gpt-4o
```

The word after `evaluate.py` picks which model's runs to read: `results/benchmarks/<model>/runs.jsonl`. If you leave it out, default uses `gpt-4o-mini`. You need that model's `runs.jsonl` first (it's not in git because GPQA requests that no questions are made public).

Each run is tagged train or test using `data/splits.json`. Baselines pick their team on train and are scored on test, so they match `run_benchmarks.py`.


Saves 4 tables to `results/eval/<model>/`:
- `team_scores.csv`   (accuracy, avg tokens and accuracy per 1,000 tokens for each structure, per dataset)
- `baselines.csv`     (one agent, best fixed, best per type, random pick, oracle; test set)
- `by_domain.csv`     (the same scores, grouped by domain)
- `by_difficulty.csv` (the same scores, grouped by difficulty) 

Makes no API calls.

Planner comparison --to be implemented--. 



**Poster Figures**

```
python scripts/make_poster_figures.py gpt-4o-mini
python scripts/make_poster_figures.py gpt-4o
```

Same model option as `evaluate.py` (run that first for the same model). Reads `results/eval/<model>/by_domain.csv` and saves 2 PNGs to `results/figures/<model>/`:
- `heatmap.png`: accuracy for each structure, per domain
- `accuracy_vs_tokens.png`: accuracy vs. avg tokens, one panel per domain

The old pilot tables and figures are in `archive/`.