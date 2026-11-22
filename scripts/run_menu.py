"""Run team structures on tasks and append results to results/runs.jsonl.

Usage:
    python scripts/run_menu.py --split train --structures all --per-type 5
    python scripts/run_menu.py --split train --structures single,debate

Pairs already in the results file are skipped, so a stopped run can be resumed.
"""
import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import llm
from src.config import load_config, path
from src.runner import append, done_pairs, run
from src.structures import load_all
from src.tasks import load_split


def pick_tasks(tasks, per_type):
    if per_type is None:
        return tasks
    count, out = defaultdict(int), []
    for t in tasks:
        if count[t["type"]] < per_type:
            out.append(t)
            count[t["type"]] += 1
    return out


def summary(rows, cfg):
    model = cfg["models"]["task_model"]
    types = sorted({r["type"] for r in rows})
    by = defaultdict(list)
    for r in rows:
        by[(r["structure"], r["type"])].append(r)
        by[(r["structure"], "all")].append(r)

    header = f"{'structure':<18}" + "".join(f"{t:>11}" for t in types + ["all"]) + f"{'tokens/run':>12}{'$/run':>10}"
    print("\n" + header + "\n" + "-" * len(header))
    for s in sorted({r["structure"] for r in rows}):
        line = f"{s:<18}"
        for t in types + ["all"]:
            rs = by[(s, t)]
            line += f"{sum(r['score'] for r in rs) / len(rs):>11.2f}" if rs else f"{'-':>11}"
        rs = by[(s, "all")]
        tok = sum(r["total_tokens"] for r in rs) / len(rs)
        usd = sum(llm.cost(r["prompt_tokens"], r["completion_tokens"], model, cfg) for r in rs) / len(rs)
        line += f"{tok:>12.0f}{usd:>10.4f}"
        print(line)
    print(f"\nshown: {len(rows)} runs (accuracy = mean score)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "test"])
    ap.add_argument("--structures", default="all", help="'all' or comma-separated names")
    ap.add_argument("--per-type", type=int, default=None, help="first N tasks of each type")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", default=None, help="results file (default results/runs.jsonl)")
    args = ap.parse_args()

    cfg = load_config()
    out = Path(args.out) if args.out else path(cfg, "results") / "runs.jsonl"
    menu = load_all(path(cfg, "structures"))
    names = list(menu) if args.structures == "all" else args.structures.split(",")
    for n in names:
        if n not in menu:
            sys.exit(f"unknown structure '{n}'. Known: {', '.join(menu)}")

    tasks = pick_tasks(load_split(cfg, args.split), args.per_type)
    done = done_pairs(out)
    jobs = [(menu[n], t) for n in names for t in tasks if (t["task_id"], n) not in done]
    print(f"{len(tasks)} tasks x {len(names)} structures: {len(jobs)} to run, "
          f"{len(tasks) * len(names) - len(jobs)} already done")

    failed = 0
    with ThreadPoolExecutor(args.workers or cfg["run"]["workers"]) as pool:
        futures = {pool.submit(run, s, t, cfg): (s["name"], t["task_id"]) for s, t in jobs}
        for i, f in enumerate(as_completed(futures), 1):
            name, task_id = futures[f]
            try:
                r = f.result()
            except Exception as e:  # keep going; the pair is retried on the next run
                failed += 1
                print(f"[{i}/{len(jobs)}] FAILED {name} {task_id}: {e}")
                continue
            append(r, out)
            print(f"[{i}/{len(jobs)}] {name:<16} {task_id:<15} score={r['score']:.2f} tokens={r['total_tokens']}")

    wanted = {(t["task_id"], n) for n in names for t in tasks}
    rows = []
    if out.exists():
        with open(out, encoding="utf-8") as f:
            rows = [r for r in map(json.loads, filter(str.strip, f)) if (r["task_id"], r["structure"]) in wanted]
    if rows:
        summary(rows, cfg)

    model = cfg["models"]["task_model"]
    s = llm.spent
    print(f"API calls this run: {s['calls']}, spent ${llm.cost(s['prompt_tokens'], s['completion_tokens'], model, cfg):.4f}"
          + (f", {failed} failed" if failed else ""))


if __name__ == "__main__":
    main()
