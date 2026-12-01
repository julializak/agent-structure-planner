# datasets/preprocessing/merge_followbench.py
# FollowBench's 6 files don't share the same columns, so merge them into one file first.
import json, glob, os

os.makedirs("data/raw/followbench_merged", exist_ok=True)
n = 0
with open("data/raw/followbench_merged/followbench.jsonl", "w") as f:
    for p in sorted(glob.glob("data/raw/followbench/*.json")):
        for ex in json.load(open(p)):
            f.write(json.dumps({
                "example_id": ex["example_id"],
                "category": ex["category"],
                "source": ex.get("source", ""),
                "level": ex["level"],
                "instruction": ex["instruction"],
                "target": ex.get("target") or ex.get("answer") or "",
            }) + "\n")
            n += 1
print(f"merged {n} rows")