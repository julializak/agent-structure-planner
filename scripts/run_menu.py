"""Run team structures on tasks and append results to results/runs.jsonl.

Usage:
    python scripts/run_menu.py --split train --structures all --per-type 5
    python scripts/run_menu.py --split train --structures single,debate

Pairs already in the results file are skipped, so a stopped run can be resumed.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, path
from src.menu import pick_tasks, print_spent, print_summary, run_many
from src.structures import load_all
from src.tasks import load_split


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
    rows = run_many([menu[n] for n in names], tasks, cfg, out, args.workers)
    if rows:
        print_summary(rows, cfg)
    print_spent(cfg)


if __name__ == "__main__":
    main()
