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

from matplotlib.ticker import FuncFormatter

## --- update this to account for now the two model outputs -- ##
# EVAL_DIR = Path("results/eval")
# FIG_DIR = Path("results/figures")
import sys
MODEL = sys.argv[1] if len(sys.argv) > 1 else "gpt-4o-mini"    # same as evaluate.py
EVAL_DIR = Path("results/eval") / MODEL                         # read that model's tables
FIG_DIR = Path("results/figures") / MODEL                       # save that model's figures in its own folder
print("Model:", MODEL)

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

scores = pd.read_csv(EVAL_DIR / "by_domain.csv")   # switch from 14 datasets to the 5 domains

# print the 15 rows of team_scores.csv
# one row per team per task types
# 5 teams x 3 types = 15
print(f"Loaded {len(scores)} rows")


# ------------------------------------------------------------
# for now, these are just being loaded/created on the pilot data
# will rerun once final data is in
# ------------------------------------------------------------


# --- Heatmap ---
grid = scores.pivot(index="structure", columns="domain", values="accuracy").reindex(TEAMS)    # make rows = teams, and columns = task types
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
ax.set_title("Accuracy by team and domain")
fig.tight_layout()
fig.savefig(FIG_DIR / "heatmap.png", dpi=200)                           # save PNG into results/figures/
plt.close(fig)                                                          # close figure so we don't use memory 
print("Saved heatmap.png")





# --- Accuracy vs tokens ---
# up = more accurate
# left = cheaper
# best teams -- in the top-left
types = sorted(scores["domain"].unique())
fig, axes = plt.subplots(1, len(types), figsize=(4 * len(types), 4),        # make one panel per task type
                         sharey=True, squeeze=False)
axes = axes[0]

for ax, typ in zip(axes, types):
    sub = scores[scores["domain"] == typ]
    for team in TEAMS:
        row = sub[sub["structure"] == team]
        if row.empty:
            continue
        x = row["avg_tokens"].iloc[0]
        y = row["accuracy"].iloc[0]
        ax.scatter(x, y, s=80, color=COLORS[team], edgecolor="white",
                   linewidth=1.5, label=team, zorder=3)

    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))   # plain numbers with commas
    ax.tick_params(axis="x", labelrotation=45)                              # diagonal so long numbers fit
    ax.margins(x=0.15)                                                      # space so dots aren't on the edges
    ax.set_xlim(left=0)                                                     # start at 0 tokens

    ax.set_title(typ)                              
    ax.set_xlabel("avg tokens per question")
    ax.grid(alpha=0.3)

axes[0].set_ylabel("accuracy")
axes[0].set_ylim(0, 1.05)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=len(TEAMS), frameon=False,
           bbox_to_anchor=(0.5, 0.05))
fig.text(0.5, 0.01, "Note: x-axis scales differ per panel.",
         ha="center", fontsize=8, color="gray")
fig.suptitle("Accuracy vs. cost (up and to the left is better)")
fig.tight_layout(rect=(0, 0.12, 1, 1))
fig.savefig(FIG_DIR / "accuracy_vs_tokens.png", dpi=200)
plt.close(fig)
print("Saved accuracy_vs_tokens.png")