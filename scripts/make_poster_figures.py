'''
Make the figures for the poster from the tables in results/eval/.

Save them as PNGs to results/figures/
1. heatmap.png: accuracy for each team, per task type
2. accuracy_vs_tokens.png: accuracy vs. average tokens, one panel for each task type

Run evaluate.py first. Usage: python scripts/make_poster_figures.py
'''

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

EVAL_DIR = Path("results/eval")
FIG_DIR = Path("results/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

# keep same order and color for each team in every figure
TEAMS = ["single", "chain", "leader_workers", "worker_reviewer", "debate"]
COLORS = {
    "single":           "#257de0",
    "chain":            "#f47230",
    "leader_workers":   "#00b894",
    "worker_reviewer":  "#f2a600",
    "debate":           "#ee7fac",
}

scores = pd.read_csv(EVAL_DIR / "team_scores.csv")

# print the 15 rows of team_scores.csv
# one row per team per task types
# 5 teams x 3 types = 15
print(f"Loaded {len(scores)} rows")


# ------------------------------------------------------------
# for now, these are just being loaded/created on the pilot data
# will rerun once final data is in
# ------------------------------------------------------------


# --- Heatmap ---
grid = scores.pivot(index="structure", columns="type", values="accuracy").reindex(TEAMS)    # make rows = teams, and columns = task types
                                                                                            # reindex = TEAMS in fixed order
fig, ax = plt.subplots(figsize=(8, 4.5))
im = ax.imshow(grid.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")                    # draw the grid (darker blue = more accurate) 

ax.set_xticks(range(len(grid.columns)), labels=grid.columns)
ax.set_yticks(range(len(grid.index)), labels=grid.index)

for i in range(len(grid.index)):                                        # write each number in its cell
    for j in range(len(grid.columns)):
        value = grid.values[i, j]
        ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                color="white" if value > 0.6 else "black")

fig.colorbar(im, ax=ax, label="accuracy")                               # scale legend on side
ax.set_title("Accuracy by team and task type")
fig.tight_layout()
fig.savefig(FIG_DIR / "heatmap.png", dpi=200)                           # save PNG into results/figures/
plt.close(fig)                                                          # close figure so we don't use memory 
print("Saved heatmap.png")





# --- Accuracy vs tokens ---
