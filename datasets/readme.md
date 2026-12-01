## Benchmarks

| Domain | Easy | Medium | Hard |
|---|---|---|---|
| Math | [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) | AIME [2024](https://huggingface.co/datasets/HuggingFaceH4/aime_2024)+[2025](https://huggingface.co/datasets/opencompass/AIME2025) |
| Q&A | [NQ-Open](https://huggingface.co/datasets/google-research-datasets/nq_open) | [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa) | [MuSiQue](https://github.com/StonyBrookNLP/musique) |
| Instruction following | [IFEval](https://huggingface.co/datasets/google/IFEval) | [FollowBench](https://github.com/YJiangcm/FollowBench) | [IFBench](https://github.com/allenai/IFBench) |
| Coding | [HumanEval+](https://huggingface.co/datasets/evalplus/humanevalplus) | [MBPP+](https://huggingface.co/datasets/evalplus/mbppplus) | [BigCodeBench-Hard](https://huggingface.co/datasets/bigcode/bigcodebench-hard) |
| Science | [ARC-Easy](https://huggingface.co/datasets/allenai/ai2_arc) | [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc) | [GPQA Diamond](https://huggingface.co/datasets/Idavidrein/gpqa) |


## Sampling
- Datasets with fewer than 1,000 examples are used in full.
- Larger datasets get a random sample of 1,000 (seed 42).
- Sampled IDs are saved in `data/sampled_ids/`, so every structure and model sees the same items.
---


# Data preprocessing

Turns 15 benchmark datasets into one shared format so they're easy to use together.
Everything downloads automatically from Hugging Face when you run the script.

## Setup (one time)

```bash
# from the repo root
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install datasets
```

### GPQA access (one time)
GPQA is gated, so you need to accept its terms before the script can download it.

1. Log in at https://huggingface.co/datasets/Idavidrein/gpqa and click **agree and access**.
2. Make a **Read** token at https://huggingface.co/settings/tokens.
3. Run `hf auth login` (or `huggingface-cli login`), paste the token, and answer `n` to the git credential question.

## Run it

```bash
python datasets/preprocessing/preprocess.py
```

Files land in `data/processed/<domain>/<difficulty>/`.

## What you should get

| Domain | Difficulty | File | Rows |
|---|---|---|---|
| Math | Easy | gsm8k.jsonl | 1,319 |
| Math | Medium | math500.jsonl | 500 |
| Math | Hard | aime_2024.jsonl + aime_2025.jsonl | 30 + 30 |
| Q&A | Easy | nq_open.jsonl | 3,610 |
| Q&A | Medium | hotpotqa.jsonl | 7,405 |
| Q&A | Hard | musique.jsonl | *TODO* |
| Instruction following | Easy | ifeval.jsonl | 541 |
| Instruction following | Medium | followbench.jsonl | *TODO* |
| Instruction following | Hard | ifbench.jsonl | *TODO* |
| Coding | Easy | humaneval_plus.jsonl | 164 |
| Coding | Medium | mbpp_plus.jsonl | 378 |
| Coding | Hard | bigcodebench_hard.jsonl | 148 |
| Science | Easy | arc_easy.jsonl | 2,376 |
| Science | Medium | arc_challenge.jsonl | 1,172 |
| Science | Hard | gpqa_diamond.jsonl | 198 |

If your row counts don't match, something went wrong, so don't use the files.

## ⚠️ GPQA stays local
`gpqa_diamond.jsonl` is in `.gitignore` on purpose. GPQA's authors ask that its questions
not be posted publicly, so **never commit it**. Each person creates their own copy by
running the script.

## Row format

Every row has the same 7 fields:

- **id**: a unique name (e.g. `gsm8k-0001`)
- **domain**: `math`, `qa`, `instruction_following`, `coding`, or `science`
- **difficulty**: `easy`, `medium`, or `hard`
- **source**: which benchmark it came from
- **question**: what the model gets asked (multiple-choice options are included in the text)
- **answer**: the correct answer, or the tests/rules used to check it
- **eval_type**: how to grade it (`exact_match`, `mcq`, `code_exec`, or `ifeval_checker`)

Notes:
- NQ-Open and HotpotQA answers are **lists** of acceptable answers.
- GPQA options are shuffled with a fixed seed, so the correct letter is consistent for everyone.
- Coding answers contain the tests (and a reference solution where available).

## Sampling (next step)
Datasets with fewer than 1,000 rows are used in full. Larger ones get a random sample
of 1,000 (seed 42), so every structure and model sees the same items.

## Adding a new benchmark
1. Write a small function that maps its columns to the 7 fields above.
2. Add a line to the `BENCHMARKS` list in `preprocess.py`.
3. Run the script and check the row count.
