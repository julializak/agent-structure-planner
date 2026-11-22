"""Step 4: run every structure on a few train tasks per type, then estimate
what the whole plan will cost from the measured tokens per run.

Usage: python scripts/pilot.py

The estimate is rough. Critic, coordinator and planner prompt sizes are
guesses until those steps exist; the team runs dominate the total anyway.
"""
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import llm
from src.config import load_config, path
from src.menu import pick_tasks, print_spent, print_summary, run_cost, run_many
from src.structures import load_all
from src.tasks import load_split


def estimate(rows, cfg, meta_model):
    d, r = cfg["data"], cfg["reflect"]
    n_types = len(d["types"])
    n_train = d["train_per_type"] * n_types
    n_test = (d["per_type"] - d["train_per_type"]) * n_types

    by_struct = defaultdict(list)
    for row in rows:
        by_struct[row["structure"]].append(row)
    per_run = {s: sum(run_cost(x, cfg) for x in rs) / len(rs) for s, rs in by_struct.items()}
    tokens = {s: sum(x["total_tokens"] for x in rs) / len(rs) for s, rs in by_struct.items()}
    multi = [s for s in per_run if s != "single"]
    team_cost = sum(per_run[s] for s in multi) / len(multi)        # a typical multi-agent run
    team_tokens = sum(tokens[s] for s in multi) / len(multi)
    task_tokens = sum(x["prompt_tokens"] for x in by_struct["single"]) / max(len(by_struct["single"]), 1)

    def meta(prompt, completion, calls):
        return calls * llm.cost(prompt, completion, meta_model, cfg)

    loop_runs = n_types * r["rounds"] * r["tasks_per_round"]      # per loop
    n_new = 2 * n_types                                             # reflect_* from critic + no-critic loops
    lines = [
        ("Step 5: menu on train", sum(per_run.values()) * n_train),
        ("Step 6: reflect loops (critic + no-critic)", 2 * loop_runs * team_cost),
        ("Step 6: critic calls", meta(team_tokens + 1500, 400, loop_runs)),
        ("Step 6: coordinator + lessons calls", meta(5000, 800, 2 * n_types * r["rounds"] + n_types)),
        ("Step 6: new structures on train", n_new * n_train * team_cost),
        ("Step 7: planner calls (3 variants)", meta(task_tokens + 2500, 150, 3 * n_test)),
        ("Step 7: embeddings", llm.cost(task_tokens * (n_train + n_test), 0, cfg["models"]["embedding_model"], cfg)),
        ("Step 8: all structures on test", (sum(per_run.values()) + n_new * team_cost) * n_test),
    ]
    return lines


def main():
    cfg = load_config()
    menu = load_all(path(cfg, "structures"))
    per_type = cfg["pilot"]["per_type"]
    tasks = pick_tasks(load_split(cfg, "train"), per_type)

    rows = run_many(list(menu.values()), tasks, cfg, path(cfg, "results") / "runs.jsonl")
    print_summary(rows, cfg)
    print_spent(cfg)

    for meta_model in dict.fromkeys([cfg["models"]["meta_model"], "gpt-4o"]):
        lines = estimate(rows, cfg, meta_model)
        print(f"\nEstimated cost of the full plan (task model {cfg['models']['task_model']}, meta model {meta_model}):")
        for name, usd in lines:
            print(f"  {name:<45}${usd:>8.2f}")
        print(f"  {'total':<45}${sum(u for _, u in lines):>8.2f}")


if __name__ == "__main__":
    main()
