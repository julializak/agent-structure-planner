'''
Plots for the poster from results/benchmarks/runs.jsonl.

Saves PNGs to results/benchmarks/figures/:
1. heatmap.png: accuracy for each team in each domain/difficulty cell
2. accuracy_vs_tokens.png: accuracy vs. average tokens, one panel per domain
3. by_difficulty.png: accuracy for each team on easy, medium and hard tasks
4. baselines.png: test accuracy of the baselines

Plots 1-3 use all tasks (train + test). Plot 4 uses test only.
Run `python scripts/run_benchmarks.py run` first. Usage: python scripts/plot_benchmarks.py
'''
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

RESULTS = Path("results/benchmarks")
FIG_DIR = RESULTS / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

TEAMS = ["single", "chain", "leader_workers", "worker_reviewer", "debate"]
DOMAINS = ["math", "qa", "science", "coding", "instruction_following"]
LEVELS = ["easy", "medium", "hard"]

runs = pd.read_json(RESULTS / "runs.jsonl", lines=True)
split = json.load(open("data/splits.json"))
runs["part"] = runs["task_id"].map({i: name for name in ["train", "test"] for i in split[name]})
print(f"Loaded {len(runs)} runs")


# --- 1. Heatmap ---
runs["cell"] = runs["domain"] + "\n" + runs["difficulty"]
cells = [f"{d}\n{l}" for d in DOMAINS for l in LEVELS if f"{d}\n{l}" in set(runs["cell"])]
grid = runs.pivot_table(index="structure", columns="cell", values="score").reindex(index=TEAMS, columns=cells)

fig, ax = plt.subplots(figsize=(14, 4))
im = ax.imshow(grid.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(len(cells)), labels=[c.replace("instruction_following", "instr.") for c in cells])
ax.set_yticks(range(len(TEAMS)), labels=TEAMS)
for i in range(len(TEAMS)):
    for j in range(len(cells)):
        value = grid.values[i, j]
        ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                color="white" if value > 0.6 else "black")
fig.colorbar(im, ax=ax, label="accuracy")
ax.set_title("Accuracy by team and task type")
fig.tight_layout()
fig.savefig(FIG_DIR / "heatmap.png", dpi=200)
plt.close(fig)
print("Saved heatmap.png")


# --- 2. Accuracy vs tokens ---
fig, axes = plt.subplots(1, len(DOMAINS), figsize=(4 * len(DOMAINS), 4), sharey=True)
for ax, domain in zip(axes, DOMAINS):
    sub = runs[runs["domain"] == domain].groupby("structure")[["score", "total_tokens"]].mean()
    for team in TEAMS:
        ax.scatter(sub.loc[team, "total_tokens"], sub.loc[team, "score"], s=60, label=team)
    ax.set_xlim(left=0)
    ax.set_title(domain)
    ax.set_xlabel("avg tokens per task")
axes[0].set_ylabel("accuracy")
axes[0].set_ylim(0, 1)
axes[0].legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "accuracy_vs_tokens.png", dpi=200)
plt.close(fig)
print("Saved accuracy_vs_tokens.png")


# --- 3. Accuracy by difficulty ---
by_level = runs.pivot_table(index="difficulty", columns="structure", values="score").reindex(LEVELS)
fig, ax = plt.subplots(figsize=(6, 4))
for team in TEAMS:
    ax.plot(LEVELS, by_level[team], marker="o", label=team)
ax.set_ylim(0, 1)
ax.set_ylabel("accuracy")
ax.set_title("Accuracy by difficulty")
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "by_difficulty.png", dpi=200)
plt.close(fig)
print("Saved by_difficulty.png")


# --- 4. Baselines (test set, from run_benchmarks.py summary) ---
baselines = pd.read_csv(RESULTS / "baselines.csv")
test = baselines[baselines["part"] == "test"]
fig, ax = plt.subplots(figsize=(7, 4))
ax.barh(test["baseline"], test["accuracy"])
for y, (acc, tok) in enumerate(zip(test["accuracy"], test["avg_tokens"])):
    ax.text(acc + 0.01, y, f"{acc:.2f} ({tok:,.0f} tokens)", va="center")
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.set_xlabel("test accuracy")
ax.set_title("Baselines on the test set")
fig.tight_layout()
fig.savefig(FIG_DIR / "baselines.png", dpi=200)
plt.close(fig)
print("Saved baselines.png")
