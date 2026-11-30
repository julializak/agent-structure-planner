# Data preprocessing

Converts all 15 benchmarks into one shared JSONL format.

## Schema
Every row in every file has the same 7 fields:

| field | example |
|---|---|
| id | gsm8k-0001 |
| domain | math / qa / instruction_following / coding / science |
| difficulty | easy / medium / hard |
| source | gsm8k |
| question | the prompt text |
| answer | gold answer, alias list, constraint IDs, or test code |
| eval_type | exact_match / mcq / ifeval_checker / code_exec |

## Usage
```bash
pip install datasets
python scripts/preprocess.py
```
Output goes to `data/processed/{domain}/{difficulty}/{benchmark}.jsonl`.

## Adding a benchmark
1. Write a converter that maps the raw fields to the schema.
2. Add `(hf_path, config, split, converter, out_path)` to `BENCHMARKS`.
3. Print one raw example first to check the field names.

MuSiQue, FollowBench, and IFBench come from GitHub, so load them from local files in `data/raw/`.

## Load everything
```python
import pandas as pd
from glob import glob

df = pd.concat(pd.read_json(f, lines=True) for f in glob("data/processed/*/*/*.jsonl"))
```
