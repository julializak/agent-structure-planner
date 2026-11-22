# agent-structure-planner

Picks a multi-agent team structure per problem (GSM8K, HotpotQA, HumanEval), using a critic + coordinator loop adapted from Guo et al. 2024. Full plan in [PROJECT_SPEC.md](PROJECT_SPEC.md).

## Progress

- [x] Repo setup: config, requirements, folder layout
- [x] Step 1: data loading, train/test split, scorers
- [ ] Step 2: team structures
- [ ] Step 3: runner
- [ ] Step 4: pilot + cost estimate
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

**Step 1: data**

```
python -m pytest tests
python scripts/prepare_data.py
```

The tests check the scorers on known right and wrong answers. `prepare_data.py` downloads GSM8K, HotpotQA and HumanEval from Hugging Face (cached in `~/.cache/huggingface`), samples 160 of each with the seed, and writes `data/train.jsonl` (180) and `data/test.jsonl` (300). Both files are committed, so you only need to rerun this to change the sample. The HF_TOKEN and symlink warnings on Windows can be ignored.

Commands for later steps get added here as they're finished.
