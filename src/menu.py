"""Run many (structure, task) pairs and summarise the results."""
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from src import llm
from src.runner import append, done_pairs, run


def pick_tasks(tasks, per_type):
    """First `per_type` tasks of each type (all tasks if None)."""
    if per_type is None:
        return tasks
    count, out = defaultdict(int), []
    for t in tasks:
        if count[t["type"]] < per_type:
            out.append(t)
            count[t["type"]] += 1
    return out


def read_results(file, pairs=None):
    if not file.exists():
        return []
    with open(file, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if pairs is not None:
        rows = [r for r in rows if (r["task_id"], r["structure"]) in pairs]
    return rows


def run_many(structures, tasks, cfg, out, workers=None):
    """Run every structure on every task, skipping pairs already in `out`.
    Returns the result rows for these pairs (old and new)."""
    done = done_pairs(out)
    jobs = [(s, t) for s in structures for t in tasks if (t["task_id"], s["name"]) not in done]
    print(f"{len(tasks)} tasks x {len(structures)} structures: {len(jobs)} to run, "
          f"{len(tasks) * len(structures) - len(jobs)} already done")

    failed = 0
    with ThreadPoolExecutor(workers or cfg["run"]["workers"]) as pool:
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
    if failed:
        print(f"{failed} runs failed; run again to retry them")

    pairs = {(t["task_id"], s["name"]) for s in structures for t in tasks}
    return read_results(out, pairs)


def run_cost(r, cfg):
    return llm.cost(r["prompt_tokens"], r["completion_tokens"], cfg["models"]["task_model"], cfg)


def print_summary(rows, cfg):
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
        line += f"{sum(r['total_tokens'] for r in rs) / len(rs):>12.0f}"
        line += f"{sum(run_cost(r, cfg) for r in rs) / len(rs):>10.4f}"
        print(line)
    print(f"\n{len(rows)} runs. Accuracy = mean score.")


def print_spent(cfg):
    s = llm.spent
    usd = llm.cost(s["prompt_tokens"], s["completion_tokens"], cfg["models"]["task_model"], cfg)
    print(f"API calls this run: {s['calls']}, spent ${usd:.4f}")
