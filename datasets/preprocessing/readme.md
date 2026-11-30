# Data preprocessing

Turns 15 different benchmark datasets into one matching format, so they're easy to use together.

## What each row looks like
Every file has the same 7 columns:
- **id**: a unique name for the row (e.g. `gsm8k-0001`)
- **domain**: the topic (math, qa, instruction_following, coding, science)
- **difficulty**: easy, medium, or hard
- **source**: which benchmark it came from
- **question**: what the model gets asked
- **answer**: the correct answer (or the tests and rules to check it)
- **eval_type**: how to grade it

## How to run
```bash
pip install datasets
python scripts/preprocess.py
```
The files land in `data/processed/`, sorted into folders by topic and difficulty.

## Adding a new benchmark
Write a small function that renames its columns to match the 7 above, then add it to the list in the script.
