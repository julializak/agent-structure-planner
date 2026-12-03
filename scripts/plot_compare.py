'''
Compares the models on the same plots, from results/benchmarks/<model>/runs.jsonl.

Saves to results/benchmarks/compare/:
1. comparison.csv: accuracy, avg tokens and avg cost per task for each model and team
2. figures/accuracy_by_team.png: test accuracy of each team, one bar per model
3. figures/accuracy_vs_cost.png: accuracy vs. average cost per task, each team's line goes from the small to the big model
4. figures/heatmap_diff.png: how much the big model gains over the small one, per team and cell
   figures/heatmaps.png: accuracy per team and cell, one heatmap per model, stacked
5. figures/by_difficulty.png: accuracy by difficulty, one panel per model
6. figures/baselines.png: test accuracy of every team and the baselines, for each model

Plots use all tasks (train + test) except accuracy_by_team.png and baselines.png (test only).
Usage: python scripts/plot_compare.py   (run run_benchmarks.py for both models first)
'''
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from pathlib import Path

MODELS = ["gpt-4o-mini", "gpt-4o"]
TEAMS = ["single", "chain", "leader_workers", "worker_reviewer", "debate"]
DOMAINS = ["math", "qa", "science", "coding", "instruction_following"]
LEVELS = ["easy", "medium", "hard"]

RESULTS = Path("results/benchmarks")
OUT = RESULTS / "compare"
FIG_DIR = OUT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
prices = yaml.safe_load(open("config.yaml"))["prices"]

runs = []
for model in MODELS:
    r = pd.read_json(RESULTS / model / "runs.jsonl", lines=True)
    r["model"] = model
    p = prices[model]   # older rows have no cost_usd, so work it out from tokens
    r["cost_usd"] = (r["prompt_tokens"] * p["prompt"] + r["completion_tokens"] * p["completion"]) / 1e6
    runs.append(r)
runs = pd.concat(runs)
print(f"Loaded {len(runs)} runs")

table = (runs.groupby(["model", "structure"])
         .agg(accuracy=("score", "mean"), avg_tokens=("total_tokens", "mean"), avg_cost_usd=("cost_usd", "mean"))
         .reindex(pd.MultiIndex.from_product([MODELS, TEAMS])))
table.round(5).to_csv(OUT / "comparison.csv", index_label=["model", "structure"])
print(table.round(4))
x = np.arange(len(TEAMS))


# --- 1. Accuracy by team (test set, so it matches the routing plot) ---
test_ids = set(json.load(open("data/splits.json"))["test"])
test_acc = runs[runs["task_id"].isin(test_ids)].groupby(["model", "structure"])["score"].mean()
fig, ax = plt.subplots(figsize=(8, 4))
for i, model in enumerate(MODELS):
    acc = test_acc.loc[model].reindex(TEAMS)
    bars = ax.bar(x + (i - 0.5) * 0.4, acc, width=0.4, label=model)
    ax.bar_label(bars, fmt="%.2f")
ax.set_xticks(x, TEAMS)
ax.set_ylim(0, 1)
ax.set_ylabel("test accuracy")
ax.set_title("Accuracy by team (test set, 390 tasks)")
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "accuracy_by_team.png", dpi=200)
plt.close(fig)
print("Saved accuracy_by_team.png")


# --- 2. Accuracy vs cost ---
fig, ax = plt.subplots(figsize=(7, 5))
for team in TEAMS:
    t = table.xs(team, level=1)
    ax.plot(t["avg_cost_usd"], t["accuracy"], marker="o", label=team)
ax.set_xscale("log")
ax.set_xlabel("avg cost per task (USD, log scale)")
ax.set_ylabel("accuracy")
ax.set_title("Accuracy vs. cost (left point gpt-4o-mini, right point gpt-4o)")
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "accuracy_vs_cost.png", dpi=200)
plt.close(fig)
print("Saved accuracy_vs_cost.png")


# --- 3. Gain from the bigger model, per team and cell ---
runs["cell"] = runs["domain"] + "\n" + runs["difficulty"]
cells = [f"{d}\n{l}" for d in DOMAINS for l in LEVELS if f"{d}\n{l}" in set(runs["cell"])]
grid = {m: runs[runs["model"] == m].pivot_table(index="structure", columns="cell", values="score")
        .reindex(index=TEAMS, columns=cells) for m in MODELS}
diff = grid[MODELS[1]] - grid[MODELS[0]]

fig, ax = plt.subplots(figsize=(14, 4))
im = ax.imshow(diff.values, cmap="RdBu", vmin=-0.4, vmax=0.4, aspect="auto")
ax.set_xticks(range(len(cells)), labels=[c.replace("instruction_following", "instr.") for c in cells])
ax.set_yticks(range(len(TEAMS)), labels=TEAMS)
for i in range(len(TEAMS)):
    for j in range(len(cells)):
        value = diff.values[i, j]
        ax.text(j, i, f"{value:+.2f}", ha="center", va="center", color="white" if abs(value) > 0.25 else "black")
fig.colorbar(im, ax=ax, label="accuracy change")
ax.set_title(f"Accuracy change from {MODELS[0]} to {MODELS[1]}")
fig.tight_layout()
fig.savefig(FIG_DIR / "heatmap_diff.png", dpi=200)
plt.close(fig)
print("Saved heatmap_diff.png")

# Both models' accuracy heatmaps, one above the other, same colour scale
fig, axes = plt.subplots(len(MODELS), 1, figsize=(14, 7.5), sharex=True)
for ax, model in zip(axes, MODELS):
    im = ax.imshow(grid[model].values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_yticks(range(len(TEAMS)), labels=TEAMS)
    for i in range(len(TEAMS)):
        for j in range(len(cells)):
            value = grid[model].values[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", color="white" if value > 0.6 else "black")
    ax.set_title(model)
axes[-1].set_xticks(range(len(cells)), labels=[c.replace("instruction_following", "instr.") for c in cells])
fig.colorbar(im, ax=axes, label="accuracy")
fig.suptitle("Accuracy by team and task type")
fig.savefig(FIG_DIR / "heatmaps.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("Saved heatmaps.png")


# --- 4. Accuracy by difficulty ---
fig, axes = plt.subplots(1, len(MODELS), figsize=(11, 4), sharey=True)
for ax, model in zip(axes, MODELS):
    by_level = runs[runs["model"] == model].pivot_table(index="difficulty", columns="structure",
                                                        values="score").reindex(LEVELS)
    for team in TEAMS:
        ax.plot(LEVELS, by_level[team], marker="o", label=team)
    ax.set_title(model)
axes[0].set_ylim(0, 1)
axes[0].set_ylabel("accuracy")
axes[0].legend()
fig.suptitle("Accuracy by difficulty")
fig.tight_layout()
fig.savefig(FIG_DIR / "by_difficulty.png", dpi=200)
plt.close(fig)
print("Saved by_difficulty.png")


# --- 5. Every team and the baselines (test set) ---
# The 5 teams, then the baselines that pick a team per task. "single" and "best fixed" are left
# out of baselines.csv here because they're already among the teams (best fixed is debate for both).
test = runs[runs["task_id"].isin(test_ids)]
rows = {}
for model in MODELS:
    t = test[test["model"] == model].groupby("structure")[["score", "total_tokens"]].mean().reindex(TEAMS)
    t.columns = ["accuracy", "avg_tokens"]
    b = pd.read_csv(RESULTS / model / "baselines.csv").query("part == 'test'").set_index("baseline")
    b = b[~b.index.str.startswith(("single", "best fixed"))][["accuracy", "avg_tokens"]]
    rows[model] = pd.concat([t, b])
labels = list(rows[MODELS[0]].index)
y = np.arange(len(labels))
fig, ax = plt.subplots(figsize=(8, 7))
for i, model in enumerate(MODELS):
    b = rows[model]
    bars = ax.barh(y + (i - 0.5) * 0.4, b["accuracy"], height=0.4, label=model)
    ax.bar_label(bars, labels=[f"{a:.2f} ({t:,.0f} tokens)" for a, t in zip(b["accuracy"], b["avg_tokens"])],
                 padding=3)
ax.axhline(len(TEAMS) - 0.5, color="gray", linewidth=0.8)
ax.set_yticks(y, labels)
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.set_xlabel("test accuracy")
ax.set_title("Every team and the baselines on the test set")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2)
fig.tight_layout()
fig.savefig(FIG_DIR / "baselines.png", dpi=200)
plt.close(fig)
print("Saved baselines.png")
