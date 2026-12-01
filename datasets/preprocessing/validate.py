# datasets/preprocessing/validate.py
# Loads every file in data/final/ with the team's loader, then feeds the correct
# answers through the existing scorers. Should print ~100% where a scorer exists.
import sys, glob
sys.path.insert(0, ".")
from src.tasks import read_jsonl, SCORERS

files = sorted(glob.glob("data/final/*/*/*.jsonl"))
loaded, report = 0, []
for p in files:
    rows = read_jsonl(p)
    loaded += len(rows)
    src = rows[0]["source"]
    if src not in SCORERS:
        report.append(f"⬜ {src}: loads fine, no scorer yet")
        continue
    scores = []
    for r in rows:
        gold = r["answer"][0] if isinstance(r["answer"], list) else r["answer"]
        task = {"task_id": r["id"], "type": src, "prompt": r["question"], "answer": gold, "meta": {}}
        scores.append(SCORERS[src](task, f"FINAL ANSWER: {gold}"))
    pct = sum(scores) / len(scores)
    report.append(f"{'✅' if pct > 0.99 else '❌'} {src}: gold answers score {pct:.1%}")

print(f"\n📦 loaded {loaded} rows from {len(files)} files\n")
print("\n".join(report))
