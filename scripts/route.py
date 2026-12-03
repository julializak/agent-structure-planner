"""Compare ways of picking a model + structure for each task, using the runs we already have.

Every method picks one of the 10 options (2 models x 5 structures) for each test task; its score
and cost are looked up from results/benchmarks/<model>/runs.jsonl. Choices are learned on train only.

Methods:
  fixed      always the same option (10 points)
  oracle     best option for each task, cheapest if tied (upper bound, uses the test answers)
  domain     best option on the train tasks of the same domain
  cell       best option on the train tasks of the same domain/difficulty cell

"Best" means highest  accuracy - lam * cost  (cost in $ per 1,000 tasks). lam = 0 only cares about
accuracy; bigger lam prefers cheaper options. Each learned method is run for several lam values.

Usage: python scripts/route.py   (no API calls; table + plot in results/benchmarks/routing/)
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, path
from src.tasks import load_final_split

MODELS = ["gpt-4o-mini", "gpt-4o"]
TEAMS = ["single", "chain", "leader_workers", "worker_reviewer", "debate"]
OPTIONS = [f"{m}/{t}" for m in MODELS for t in TEAMS]
LAMS = [0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1]


def load_runs(cfg):
    rows = []
    for m in MODELS:
        r = pd.read_json(path(cfg, "results") / "benchmarks" / m / "runs.jsonl", lines=True)
        p = cfg["prices"][m]   # older rows have no cost_usd, so work it out from tokens
        r["cost"] = (r["prompt_tokens"] * p["prompt"] + r["completion_tokens"] * p["completion"]) / 1e6 * 1000
        r["option"] = m + "/" + r["structure"]
        rows.append(r)
    return pd.concat(rows)


def pick(value, cost):
    """Index of the best value per row; ties go to the cheaper option."""
    value = value.round(9)
    best = value.max(axis=1, keepdims=True)
    return np.where(value == best, cost, np.inf).argmin(axis=1)


def by_group(S, C, groups, train, test, lam):
    """Best option on train tasks of the same group (domain or cell)."""
    choice = np.zeros(test.sum(), dtype=int)
    for g in np.unique(groups[test]):
        rows = groups[train] == g
        value = S[train][rows].mean(0) - lam * C[train][rows].mean(0)
        choice[groups[test] == g] = pick(value[None], C[train][rows].mean(0)[None])[0]
    return choice


def main():
    cfg = load_config()
    runs = load_runs(cfg)
    S = runs.pivot_table(index="task_id", columns="option", values="score")[OPTIONS]
    C = runs.pivot_table(index="task_id", columns="option", values="cost")[OPTIONS]
    S = S.dropna()   # tasks that have all 10 options
    C = C.loc[S.index]
    ids = S.index.to_numpy()
    tasks = {t["task_id"]: t for name in ["train", "test"] for t in load_final_split(cfg, name)}
    with open(path(cfg, "data") / "splits.json", encoding="utf-8") as f:
        split = json.load(f)
    train, test = np.isin(ids, split["train"]), np.isin(ids, split["test"])
    domain = np.array([tasks[t]["domain"] for t in ids])
    cell = np.array([tasks[t]["domain"] + "/" + tasks[t]["difficulty"] for t in ids])
    S, C = S.to_numpy(), C.to_numpy()
    print(f"{train.sum()} train and {test.sum()} test tasks with all {len(OPTIONS)} options")

    rows = []

    def add(method, lam, choice):
        rows.append({"method": method, "lam": lam,
                     "accuracy": S[test][np.arange(len(choice)), choice].mean(),
                     "cost_per_1k": C[test][np.arange(len(choice)), choice].mean(),
                     "share_gpt-4o": np.mean([OPTIONS[c].startswith("gpt-4o/") for c in choice])})

    for i, o in enumerate(OPTIONS):
        add(f"fixed {o}", None, np.full(test.sum(), i))
    add("oracle", None, pick(S[test], C[test]))
    for lam in LAMS:
        add("domain", lam, by_group(S, C, domain, train, test, lam))
        add("cell", lam, by_group(S, C, cell, train, test, lam))

    table = pd.DataFrame(rows).round(4)
    out = path(cfg, "results") / "benchmarks" / "routing"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "routing.csv", index=False)
    pd.set_option("display.width", 200)
    print(table.to_string(index=False))

    fig, ax = plt.subplots(figsize=(9, 6))
    fixed = table[table["method"].str.startswith("fixed")].sort_values("cost_per_1k")
    # best fixed options: no other fixed option is both cheaper and more accurate
    best = fixed[fixed["accuracy"] > fixed["accuracy"].cummax().shift(fill_value=0)]
    ax.scatter(fixed["cost_per_1k"], fixed["accuracy"], color="gray", label="fixed options")
    ax.plot(best["cost_per_1k"], best["accuracy"], "--", color="gray", label="best fixed options")
    # where each label goes relative to its dot (points right, points up, alignment), so they don't overlap
    spots = {"gpt-4o-mini/single": (0, 8, "left"), "gpt-4o-mini/chain": (-4, -14, "right"),
             "gpt-4o-mini/leader_workers": (4, -14, "left"), "gpt-4o-mini/worker_reviewer": (7, -4, "left"),
             "gpt-4o-mini/debate": (0, -15, "center"), "gpt-4o/single": (0, 8, "center"),
             "gpt-4o/chain": (0, 8, "center"), "gpt-4o/leader_workers": (-7, -8, "right"),
             "gpt-4o/worker_reviewer": (0, -15, "center"), "gpt-4o/debate": (0, -15, "right")}
    for _, r in fixed.iterrows():
        dx, dy, ha = spots[r["method"][6:]]
        ax.annotate(r["method"][6:], (r["cost_per_1k"], r["accuracy"]), xytext=(dx, dy),
                    textcoords="offset points", ha=ha, fontsize=9)
    for name in ["domain", "cell"]:
        t = table[table["method"] == name]
        ax.plot(t["cost_per_1k"], t["accuracy"], marker="o", label=f"per-{name} router")
    t = table[table["method"] == "oracle"]
    ax.plot(t["cost_per_1k"], t["accuracy"], "o", markersize=9, label="oracle")
    ax.annotate("oracle (upper bound)", (t["cost_per_1k"].iloc[0], t["accuracy"].iloc[0]), xytext=(8, -4),
                textcoords="offset points")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(lambda x, _: f"${x:g}")
    ax.set_xlabel("cost per 1,000 tasks (log scale)")
    ax.set_ylabel("test accuracy")
    ax.set_title("Choosing a model and structure: cost vs. accuracy (test set)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "figures" / "accuracy_vs_cost.png", dpi=200)
    plt.close(fig)
    print(f"saved {out / 'routing.csv'} and {out / 'figures' / 'accuracy_vs_cost.png'}")


if __name__ == "__main__":
    main()
