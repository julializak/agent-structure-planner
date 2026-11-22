"""Download the benchmarks, sample tasks and write data/train.jsonl and data/test.jsonl.

Usage: python scripts/prepare_data.py
"""
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets import load_dataset

from src.config import load_config, path
from src.tasks import CONVERTERS, write_jsonl


def main():
    cfg = load_config()
    d = cfg["data"]
    train, test = [], []

    for t in d["types"]:
        src = d["sources"][t]
        print(f"loading {t} ({src['path']}, {src['split']})")
        ds = load_dataset(src["path"], src["name"], split=src["split"])

        rng = random.Random(f"{cfg['seed']}:{t}")
        idx = rng.sample(range(len(ds)), d["per_type"])
        tasks = [CONVERTERS[t](ds[i], i) for i in idx]

        train += tasks[: d["train_per_type"]]
        test += tasks[d["train_per_type"]:]

    out = path(cfg, "data")
    out.mkdir(exist_ok=True)
    write_jsonl(train, out / "train.jsonl")
    write_jsonl(test, out / "test.jsonl")

    for name, rows in [("train", train), ("test", test)]:
        counts = dict(Counter(r["type"] for r in rows))
        print(f"{name}: {len(rows)} tasks {counts}")


if __name__ == "__main__":
    main()
