# Data preprocessing

Turns 15 benchmark datasets into one shared format, then caps each at 1,000 examples
so they're ready to run.

**Final output:** `data/final/` (9,109 examples total). Use these files for experiments.

## How we picked the datasets
We picked one well-established, automatically gradable benchmark for each of the
15 domain × difficulty cells (5 domains × easy/medium/hard), favoring coverage across
many datasets over depth in any one.

## Datasets

| Domain | Difficulty | Benchmark | Full size | Used |
|---|---|---|---|---|
| Math | Easy | GSM8K | 1,319 | 1,000 |
| Math | Medium | MATH-500 | 500 | 500 |
| Math | Hard | AIME 2024 + 2025 | 30 + 30 | 60 |
| Q&A | Easy | NQ-Open | 3,610 | 1,000 |
| Q&A | Medium | HotpotQA | 7,405 | 1,000 |
| Q&A | Hard | MuSiQue (answerable, dev) | 2,417 | 1,000 |
| Instruction following | Easy | IFEval | 541 | 541 |
| Instruction following | Medium | FollowBench (levels 1–5) | 820 | 820 |
| Instruction following | Hard | IFBench | 300 | 300 |
| Coding | Easy | HumanEval+ | 164 | 164 |
| Coding | Medium | MBPP+ | 378 | 378 |
| Coding | Hard | BigCodeBench-Hard | 148 | 148 |
| Science | Easy | ARC-Easy | 2,376 | 1,000 |
| Science | Medium | ARC-Challenge | 1,172 | 1,000 |
| Science | Hard | GPQA Diamond | 198 | 198 |
| | | **Total** | | **9,109** |

## Sampling
- Datasets with fewer than 1,000 examples are used in full.
- Larger ones get a random sample of 1,000 (seed 42).
- Sampled IDs are in `data/sampled_ids/`, and sizes are in `data/manifest.csv`.
- Every structure and model runs on these exact same items.

## Using the data (most people)
The final files are already in the repo under `data/final/<domain>/<difficulty>/`.
**The one exception is GPQA**, which you have to create yourself (see "GPQA stays local").

## Rebuilding from scratch

Run everything from the repo root.

### 1. Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install datasets gdown
```

### 2. GPQA access (gated)
1. Log in at https://huggingface.co/datasets/Idavidrein/gpqa and click **agree and access**.
2. Make a **Read** token at https://huggingface.co/settings/tokens.
3. Run `hf auth login` (or `huggingface-cli login`), paste the token, and answer `n` to the git credential question.

### 3. MuSiQue (manual download)
```bash
cd ~
git clone https://github.com/StonyBrookNLP/musique
cd musique && bash download_data.sh
mkdir -p ~/agent-structure-planner/data/raw/musique
cp data/musique_ans_v1.0_dev.jsonl ~/agent-structure-planner/data/raw/musique/
cd ~/agent-structure-planner
```

### 4. FollowBench (manual download + merge)
```bash
cd ~
git clone https://github.com/YJiangcm/FollowBench
mkdir -p ~/agent-structure-planner/data/raw/followbench
cp FollowBench/data/*.json ~/agent-structure-planner/data/raw/followbench/
cd ~/agent-structure-planner
python datasets/preprocessing/merge_followbench.py
```
The merge is needed because `example_constraints.json` has an extra `answer` column.

### 5. Convert everything
```bash
python datasets/preprocessing/preprocess.py
```
This writes full-size files to `data/processed/`. Check the row counts against the
"Full size" column above.

### 6. Apply the 1,000 cap
```bash
python datasets/preprocessing/sample.py
```
This writes `data/final/`, `data/sampled_ids/`, and `data/manifest.csv`. The total
should be 9,109.

## Row format

Every row has the same 7 fields:

- **id**: unique name (e.g. `gsm8k-0001`)
- **domain**: `math`, `qa`, `instruction_following`, `coding`, or `science`
- **difficulty**: `easy`, `medium`, or `hard`
- **source**: which benchmark it came from
- **question**: what the model gets asked (multiple-choice options are included in the text)
- **answer**: the correct answer, or the tests/rules used to check it
- **eval_type**: how to grade it

| eval_type | Used by | `answer` contains |
|---|---|---|
| `exact_match` | GSM8K, MATH-500, AIME, NQ-Open, HotpotQA, MuSiQue | a string, or a **list** of acceptable answers (NQ-Open, HotpotQA, MuSiQue) |
| `mcq` | ARC-Easy, ARC-Challenge, GPQA | the correct letter |
| `code_exec` | HumanEval+, MBPP+, BigCodeBench-Hard | test code (+ entry point / reference solution) |
| `ifeval_checker` | IFEval, IFBench | constraint IDs + kwargs |
| `llm_judge` | FollowBench | constraint level, category, and target (often empty) |

## Notes
- **GPQA:** answer choices are shuffled with a fixed seed (the original data always lists
  the correct answer first). The letters come out roughly even: A 44, B 59, C 51, D 44.
- **FollowBench:** level 0 (no constraints) is skipped, and levels 1–5 add one constraint each.
- **GSM8K:** commas are stripped from answers (`1,200` → `1200`).
- **MuSiQue / HotpotQA:** these are question-only (closed-book), without the supporting paragraphs.
  ---
  

# !!!!!!! -------> GPQA stays local <------- !!!!!!!
`gpqa_diamond.jsonl` (in both `processed/` and `final/`) is in `.gitignore` on purpose.
GPQA's authors ask that its questions not be posted publicly, so **never commit it**.
To get your own copy, do steps 1, 2, 5 and 6 above. Your copy will match everyone
else's because the shuffle and sampling use fixed seeds.

## Adding a new benchmark
1. Write a small function in `preprocess.py` that maps its columns to the 7 fields above.
2. Add a line to the `BENCHMARKS` list.
3. Run `preprocess.py`, then `sample.py`, and check the counts.
