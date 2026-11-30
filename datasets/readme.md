## Benchmarks

| Domain | Easy | Medium | Hard |
|---|---|---|---|
| Math | [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) | AIME [2024](https://huggingface.co/datasets/HuggingFaceH4/aime_2024)+[2025](https://huggingface.co/datasets/opencompass/AIME2025) |
| Q&A | [NQ-Open](https://huggingface.co/datasets/google-research-datasets/nq_open) | [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa)
| [MuSiQue](https://github.com/StonyBrookNLP/musique) |
| Instruction following | [IFEval](https://huggingface.co/datasets/google/IFEval) | [FollowBench](https://github.com/YJiangcm/FollowBench) | [IFBench](https://github.com/allenai/IFBench) |
| Coding | [HumanEval+](https://huggingface.co/datasets/evalplus/humanevalplus) | [MBPP+](https://huggingface.co/datasets/evalplus/mbppplus) | [BigCodeBench-Hard](https://huggingface.co/datasets/bigcode/bigcodebench-hard) |
| Science | [ARC-Easy](https://huggingface.co/datasets/allenai/ai2_arc) | [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc) | [GPQA Diamond](https://huggingface.co/datasets/Idavidrein/gpqa) |


## Sampling
- Datasets with fewer than 1,000 examples are used in full.
- Larger datasets get a random sample of 1,000 (seed 42).
- Sampled IDs are saved in `data/sampled_ids/`, so every structure and model sees the same items.

