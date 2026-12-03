"""Run the team structures on the benchmarks in data/final/ and summarise the results.

Usage:
    python scripts/run_benchmarks.py split      # write data/splits.json (once; already committed)
    python scripts/run_benchmarks.py pilot      # 5 structures x 3 train tasks per cell
    python scripts/run_benchmarks.py run        # 5 structures x every task in the split, then summary
    python scripts/run_benchmarks.py summary    # summary tables from the saved runs only

pilot, run and summary take --model (default: task_model in config.yaml). Each model's
results go to their own folder, results/benchmarks/<model>/.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, path
from src.menu import print_spent, print_summary, run_many
from src.structures import load_all
from src.tasks import SCORABLE, final_answer, load_final_split, make_split


def cmd_split(cfg, args):
    out = path(cfg, "data") / "splits.json"
    if out.exists() and not args.force:
        sys.exit(f"{out.name} already exists. Use --force to rewrite it.")
    split = make_split(cfg)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(split, f, indent=1)
    for name in cfg["split"]["per_cell"]:
        print(f"{name}: {len(split[name])} tasks")
    print(f"saved {out}")


def out_dir(cfg):
    d = path(cfg, "results") / "benchmarks" / cfg["models"]["task_model"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def cmd_pilot(cfg, args):
    per_cell = cfg["split"]["pilot_per_cell"]
    count, tasks = Counter(), []
    for t in load_final_split(cfg, "train"):
        cell = (t["domain"], t["difficulty"])
        if t["type"] in SCORABLE and count[cell] < per_cell:
            tasks.append(t)
            count[cell] += 1

    out = out_dir(cfg) / "pilot_runs.jsonl"
    rows = run_many(list(load_all(path(cfg, "structures")).values()), tasks, cfg, out, args.workers)
    if rows:
        print_summary(rows, cfg)
        missing = defaultdict(list)
        for r in rows:
            if r.get("eval_type") in ("exact_match", "mcq"):
                missing[r["type"]].append(final_answer(r["answer"]) is None)
        print("\nReplies with no FINAL ANSWER line (a sign of cut-off or format problems):")
        for t, flags in sorted(missing.items()):
            print(f"  {t:<16}{sum(flags)}/{len(flags)}")
    print_spent(cfg)


def all_tasks(cfg):
    return [t for name in ["train", "test"] for t in load_final_split(cfg, name)]


def cmd_run(cfg, args):
    """Every structure on every task of the split (train and test)."""
    out = out_dir(cfg) / "runs.jsonl"
    print(f"model: {cfg['models']['task_model']}, saving to {out}")
    run_many(list(load_all(path(cfg, "structures")).values()), all_tasks(cfg), cfg, out, args.workers)
    print_spent(cfg)
    cmd_summary(cfg, args)


def best(scores, tokens, ids):
    """Most accurate structure on these tasks (ties -> fewer tokens)."""
    acc, tok = scores.loc[ids].mean().round(9), tokens.loc[ids].mean()   # round: float noise isn't a win
    return sorted(acc.index, key=lambda s: (-acc[s], tok[s]))[0]


def cmd_summary(cfg, args):
    """Tables from the runs, kept apart for train and test.
    Choices for the 'best fixed' and 'best per domain' baselines are made on train only."""
    import pandas as pd

    runs_file = out_dir(cfg) / "runs.jsonl"
    if not runs_file.exists():
        sys.exit(f"no runs yet at {runs_file}")
    with open(path(cfg, "data") / "splits.json", encoding="utf-8") as f:
        split = json.load(f)
    part = {i: name for name in ["train", "test"] for i in split[name]}
    want = {t["task_id"] for t in all_tasks(cfg)}
    runs = pd.read_json(runs_file, lines=True)
    runs = runs[runs["task_id"].isin(want)].copy()
    runs["part"] = runs["task_id"].map(part)
    runs["cell"] = runs["domain"] + "/" + runs["difficulty"]
    n_struct = runs["structure"].nunique()
    done = runs.groupby("task_id")["structure"].nunique()
    missing = len(want) - int((done == n_struct).sum())
    if missing:
        print(f"note: {missing} of {len(want)} tasks don't have all {n_struct} structures yet")

    tables = []
    for by in ["cell", "domain", "difficulty"]:
        t = (runs.groupby(["part", by, "structure"])
             .agg(accuracy=("score", "mean"), avg_tokens=("total_tokens", "mean"), n=("score", "count"))
             .reset_index().rename(columns={by: "group"}))
        t.insert(1, "group_by", by)
        tables.append(t)
    summary = pd.concat(tables).round(3)

    full = runs[runs["task_id"].isin(done[done == n_struct].index)]
    domain_of = full.groupby("task_id")["domain"].first()
    rows = []
    train_scores = full[full["part"] == "train"].pivot_table(index="task_id", columns="structure", values="score")
    train_tokens = full[full["part"] == "train"].pivot_table(index="task_id", columns="structure", values="total_tokens")
    fixed = best(train_scores, train_tokens, train_scores.index)
    per_domain = {d: best(train_scores, train_tokens, train_scores.index[domain_of[train_scores.index] == d])
                  for d in sorted(domain_of.unique())}
    for name in ["train", "test"]:
        sub = full[full["part"] == name]
        scores = sub.pivot_table(index="task_id", columns="structure", values="score")
        tokens = sub.pivot_table(index="task_id", columns="structure", values="total_tokens")
        if scores.empty:
            continue

        def pick(label, choice):
            acc = [scores.loc[t, choice(t)] for t in scores.index]
            tok = [tokens.loc[t, choice(t)] for t in scores.index]
            rows.append({"part": name, "baseline": label, "accuracy": sum(acc) / len(acc),
                         "avg_tokens": sum(tok) / len(tok), "n_tasks": len(acc)})

        pick("single", lambda t: "single")
        pick(f"best fixed ({fixed})", lambda t: fixed)
        pick("best per domain", lambda t: per_domain[domain_of[t]])
        rows.append({"part": name, "baseline": "random pick", "accuracy": scores.mean(axis=1).mean(),
                     "avg_tokens": tokens.mean(axis=1).mean(), "n_tasks": len(scores)})
        pick("oracle", lambda t: min(scores.columns[scores.loc[t] == scores.loc[t].max()],
                                     key=lambda s: tokens.loc[t, s]))
    baselines = pd.DataFrame(rows).round(3)

    folder = runs_file.parent
    summary.to_csv(folder / "summary.csv", index=False)
    baselines.to_csv(folder / "baselines.csv", index=False)

    pd.set_option("display.width", 200)
    for name in ["train", "test"]:
        t = summary[(summary["part"] == name) & (summary["group_by"] == "domain")]
        if not t.empty:
            print(f"\nAccuracy by domain ({name}):")
            print(t.pivot(index="structure", columns="group", values="accuracy"))
    print("\nBaselines (best fixed and best per domain are chosen on train):")
    print(baselines.to_string(index=False))
    print(f"\nBest per domain on train: {per_domain}")
    print(f"saved {folder / 'summary.csv'} and {folder / 'baselines.csv'}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("split")
    sp.add_argument("--force", action="store_true")
    for name in ["pilot", "run", "summary"]:
        p = sub.add_parser(name)
        p.add_argument("--model", default=None, help="task model, e.g. gpt-4o (default: config.yaml)")
        if name != "summary":
            p.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config()
    if getattr(args, "model", None):
        if args.model not in cfg["prices"]:
            sys.exit(f"no price for {args.model} in config.yaml; add it under prices first")
        cfg["models"]["task_model"] = args.model
    {"split": cmd_split, "pilot": cmd_pilot, "run": cmd_run, "summary": cmd_summary}[args.cmd](cfg, args)


if __name__ == "__main__":
    main()
