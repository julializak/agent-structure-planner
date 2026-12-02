# agent-structure-planner

Picks a multi-agent team structure per problem (GSM8K, HotpotQA, HumanEval), using a critic + coordinator loop adapted from Guo et al. 2024. Full plan in [PROJECT_SPEC.md](PROJECT_SPEC.md).

## Progress

- [x] Repo setup: config, requirements, folder layout
- [x] Step 1: data loading, train/test split, scorers
- [x] Step 2: team structures
- [x] Step 3: runner (smoke test: 5 structures x 15 tasks, $0.05; rerun from cache $0)
- [x] Step 4: pilot + cost estimate (5 structures x 21 tasks; full plan estimated at $4-15)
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

Copy `.env.example` to `.env` and add your OpenAI key. Save it as UTF-8.

Settings are in `config.yaml`. Keep `seed: 42` so everyone gets the same split.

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

Commands for later steps get added here as they're finished.



**Step 5: ...**


**Step 6: ...**


**Step 7: ...**


**Step 8: Evaluation**

```
python scripts/evaluate.py
```

Reads `results/runs.jsonl` and saves 4 tables to `results/eval/`:
- `team_scores.csv` (accuracy, avg tokens and accuracy per 1,000 tokens for each structure, per task type)
- `baselines.csv` (one agent, best fixed, best per type, random pick, oracle)
- `by_domain.csv` (the same scores, grouped by domain)
- `by_difficulty.csv` (the same scores, grouped by difficulty) 

Makes no API calls.

Planner comparison --to be implemented--. 



**Poster Figures**

```
python scripts/make_poster_figures.py
```

Reads the table in `results/eval/` ( need to run `evaluate.py` first) and saves 2 PNGs to `results/figures/`:
- `heatmap.png`: accuracy for each structure, per task type
- `accuracy_vs_tokens.png`: accuracy vs. avg tokens, one panel per task type

Currently made from the pilot data. Rerun both scripts once the final runs are in.