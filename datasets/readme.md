## Benchmarks

| Domain | Easy | Medium | Hard |
|---|---|---|---|
| Math | GSM8K | MATH-500 | AIME 2024+2025 |
| Q&A | NQ-Open | HotpotQA | MuSiQue |
| Instruction following | IFEval | FollowBench | IFBench |
| Coding | HumanEval+ | MBPP+ | BigCodeBench-Hard |
| Science | ARC-Easy | ARC-Challenge | GPQA Diamond |


## Sampling
- Datasets with fewer than 1,000 examples are used in full.
- Larger datasets get a random sample of 1,000 (seed 42).
- Sampled IDs are saved in `data/sampled_ids/`, so every structure and model sees the same items.

