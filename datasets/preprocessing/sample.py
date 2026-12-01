# datasets/preprocessing/sample.py
# Keeps datasets under 1,000 whole; randomly samples 1,000 from bigger ones (seed 42).
import json, glob, os, random, csv

SEED, CAP = 42, 1000
manifest = []

for path in sorted(glob.glob("data/processed/*/*/*.jsonl")):
    rows = [json.loads(l) for l in open(path)]
    full = len(rows)
    if full > CAP:
        rows = random.Random(SEED).sample(rows, CAP)
        rows.sort(key=lambda r: r["id"])

    out = path.replace("data/processed", "data/final")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    name = os.path.basename(path).replace(".jsonl", "")
    os.makedirs("data/sampled_ids", exist_ok=True)
    with open(f"data/sampled_ids/{name}.txt", "w") as f:
        f.write("\n".join(r["id"] for r in rows) + "\n")

    _, _, domain, difficulty, _ = path.split("/")
    manifest.append([name, domain, difficulty, full, len(rows), SEED])
    print(f"🎀 {name}: {full} → {len(rows)}")

with open("data/manifest.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["benchmark", "domain", "difficulty", "full_size", "n_used", "seed"])
    w.writerows(manifest)

print(f"\n✨ total examples: {sum(m[4] for m in manifest)}")