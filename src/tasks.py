"""Load tasks into one format, and score answers.

Two kinds of tasks:
- pilot tasks (GSM8K, HotpotQA, HumanEval) from data/train.jsonl and test.jsonl,
  scored by `type`;
- tasks from data/final/ (15 benchmarks), which also carry `eval_type`, `domain`
  and `difficulty`, scored by `eval_type` and `type` (the benchmark name).

Task format:
    {"task_id", "type", "prompt", "answer", "meta"}
Every scorer takes (task, output_text) and returns a float in [0, 1].
"""
import csv
import json
import logging
import random
import re
import string
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from math_verify import parse as math_parse, verify as math_verify

logging.getLogger("math_verify").setLevel(logging.ERROR)   # silences "timeout is disabled"

# ---------- output format the final agent is asked to follow ----------

FORMAT = {
    "gsm8k": "End your reply with one line: FINAL ANSWER: <number>",
    "hotpotqa": ("End your reply with one line: FINAL ANSWER: <answer>. The answer is only the "
                 "name, number, date or yes/no asked for, not a sentence."),
    "humaneval": "Reply with exactly one ```python code block containing the complete function.",
}


def format_instruction(task_type):
    return FORMAT[task_type]


# ---------- converting raw dataset rows ----------

def from_gsm8k(row, i):
    gold = row["answer"].split("####")[-1].strip().replace(",", "")
    return {
        "task_id": f"gsm8k-{i:04d}",
        "type": "gsm8k",
        "prompt": row["question"],
        "answer": gold,
        "meta": {},
    }


def from_hotpotqa(row, i):
    paragraphs = []
    for title, sents in zip(row["context"]["title"], row["context"]["sentences"]):
        paragraphs.append(f"{title}: {''.join(sents)}")
    prompt = "Context:\n" + "\n\n".join(paragraphs) + f"\n\nQuestion: {row['question']}"
    return {
        "task_id": f"hotpotqa-{i:04d}",
        "type": "hotpotqa",
        "prompt": prompt,
        "answer": row["answer"],
        "meta": {"hotpot_id": row["id"], "level": row["level"], "qtype": row["type"]},
    }


def from_humaneval(row, i):
    return {
        "task_id": f"humaneval-{i:04d}",
        "type": "humaneval",
        "prompt": "Complete this Python function.\n\n" + row["prompt"],
        "answer": "",
        "meta": {
            "he_id": row["task_id"],
            "code_prompt": row["prompt"],
            "test": row["test"],
            "entry_point": row["entry_point"],
        },
    }


CONVERTERS = {"gsm8k": from_gsm8k, "hotpotqa": from_hotpotqa, "humaneval": from_humaneval}


# ---------- reading answers out of model output ----------

def final_answer(text):
    """Text after the last 'FINAL ANSWER:', or None."""
    matches = re.findall(r"FINAL ANSWER:\s*(.+)", text, flags=re.IGNORECASE)
    return matches[-1].strip() if matches else None


def last_number(text):
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    if not nums:
        return None
    return float(nums[-1].replace(",", "").rstrip("."))


def code_block(text):
    """Contents of the last ```python block (or any ``` block), or None."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL)
    return blocks[-1] if blocks else None


# ---------- scorers ----------

def score_gsm8k(task, output):
    ans = final_answer(output)
    if ans is None:
        return 0.0
    pred = last_number(ans)
    if pred is None:
        return 0.0
    return float(abs(pred - float(task["answer"])) < 1e-6)


def normalize(s):
    """SQuAD-style: lowercase, drop punctuation and articles, squash spaces."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1(pred, gold):
    p, g = normalize(pred).split(), normalize(gold).split()
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(p), same / len(g)
    return 2 * precision * recall / (precision + recall)


def exact_match(pred, gold):
    return float(normalize(pred) == normalize(gold))


def score_hotpotqa(task, output):
    ans = final_answer(output)
    return 0.0 if ans is None else f1(ans, task["answer"])


def with_prompt(code, code_prompt, entry_point):
    """The prompt goes first so its imports and helper functions exist. If the
    model wrote only the function body, it is attached to the prompt's signature."""
    if f"def {entry_point}" in code:
        return code_prompt + "\n\n" + code
    return code_prompt + code


def score_humaneval(task, output, timeout=10):
    code = code_block(output)
    if code is None:
        return 0.0
    meta = task["meta"]
    program = with_prompt(code, meta["code_prompt"], meta["entry_point"])
    program += "\n\n" + meta["test"] + f"\n\ncheck({meta['entry_point']})\n"
    return run_python(program, timeout)


def run_python(program, timeout):
    """1.0 if the program exits cleanly within `timeout` seconds."""
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "solution.py"
        file.write_text(program, encoding="utf-8")
        try:
            result = subprocess.run(
                [sys.executable, "-I", str(file)],
                cwd=tmp, capture_output=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return 0.0
    return float(result.returncode == 0)


SCORERS = {"gsm8k": score_gsm8k, "hotpotqa": score_hotpotqa, "humaneval": score_humaneval}


def score(task, output, **kwargs):
    if "eval_type" in task:
        return score_final(task, output, **kwargs)
    return SCORERS[task["type"]](task, output, **kwargs)


# ---------- tasks from data/final/ ----------
# Grouped by how the answer is checked. `type` is the benchmark name.

NUMBER = {"gsm8k", "aime_2024", "aime_2025"}
LATEX = {"math500"}
SHORT = {"nq_open", "hotpotqa", "musique"}
MCQ = {"arc_easy", "arc_challenge", "gpqa_diamond"}
CODE = {"humaneval_plus", "mbpp_plus"}
RULES = {"ifeval", "ifbench"}
SCORABLE = NUMBER | LATEX | SHORT | MCQ | CODE | RULES   # FollowBench and BigCodeBench: not yet

FINAL_FORMAT = {
    "number": FORMAT["gsm8k"],
    "latex": ("End your reply with one line: FINAL ANSWER: <answer>. The answer is only the "
              "final value in LaTeX, with no words."),
    "short": FORMAT["hotpotqa"],
    "mcq": "End your reply with one line: FINAL ANSWER: <letter>, the label of the correct option.",
    "code": FORMAT["humaneval"],
    "text": "Reply with only the response the task asks for, following every instruction in it.",
}


def answer_kind(task):
    t = task["type"]
    for kind, group in [("number", NUMBER), ("latex", LATEX), ("short", SHORT),
                        ("mcq", MCQ), ("code", CODE)]:
        if t in group:
            return kind
    if task["eval_type"] == "code_exec":
        return "code"
    return "text"            # IFEval, IFBench, FollowBench: the whole reply is graded


def format_for(task):
    """Answer-format line for the final agent."""
    if "eval_type" in task:
        return FINAL_FORMAT[answer_kind(task)]
    return format_instruction(task["type"])


def golds(task):
    return task["answer"] if isinstance(task["answer"], list) else [task["answer"]]


def score_latex(task, output):
    ans = final_answer(output)
    if ans is None:
        return 0.0
    ans = ans[:300]          # parsing has no timeout here, so keep it short
    if normalize(ans) == normalize(task["answer"]):
        return 1.0
    gold = math_parse(f"${task['answer']}$", parsing_timeout=None)
    pred = math_parse(ans if "$" in ans else f"${ans}$", parsing_timeout=None)
    return float(bool(gold and pred and math_verify(gold, pred, timeout_seconds=None)))


def score_short(task, output):
    """Best F1 over the accepted answers."""
    ans = final_answer(output)
    return 0.0 if ans is None else max(f1(ans, g) for g in golds(task))


def exact_match_any(task, output):
    ans = final_answer(output)
    return 0.0 if ans is None else max(exact_match(ans, g) for g in golds(task))


def mcq_label(text):
    """First option label in the answer: 'C', '(C)', 'C) ...', or '3' for numbered options."""
    m = re.search(r"\(?\b([A-J]|[1-9])\b\)?", text.strip())
    return m.group(1) if m else None


def score_mcq(task, output):
    ans = final_answer(output)
    return float(ans is not None and mcq_label(ans) == task["answer"].strip().upper())


def score_code(task, output, timeout=10):
    code = code_block(output)
    if code is None:
        return 0.0
    test, entry = task["answer"]["test"], task["meta"]["entry_point"]
    if task["type"] == "humaneval_plus":
        program = with_prompt(code, task["meta"]["code_prompt"], entry)
        program += "\n\n" + test + f"\n\ncheck({entry})\n"
    else:                    # MBPP+: the tests call the function directly
        program = code + "\n\n" + test + "\n"
    return run_python(program, timeout)


def loose_variants(text):
    """The reply plus the variants IFEval's 'loose' check also accepts: markdown
    asterisks removed, and/or the first and last line removed (e.g. "Sure, here it is:")."""
    out = []
    for t in [text, text.replace("*", "")]:
        lines = t.split("\n")
        out += [t, "\n".join(lines[1:]).strip(), "\n".join(lines[:-1]).strip(),
                "\n".join(lines[1:-1]).strip()]
    return [v for v in out if v.strip()]


def check_rules(task, output):
    """Check the reply against each IFEval/IFBench rule, with the official checkers
    from AllenAI's `ifbench` package. Returns (followed_loose, followed_strict), one bool per rule."""
    from ifbench.instructions_registry import INSTRUCTION_DICT

    loose, strict = [], []
    variants = loose_variants(output)
    for rule_id, kwargs in zip(task["answer"]["ids"], task["answer"]["kwargs"]):
        rule = INSTRUCTION_DICT[rule_id](rule_id)
        rule.build_description(**{k: v for k, v in kwargs.items() if v is not None})
        args = rule.get_instruction_args()
        if args and "prompt" in args:
            rule.build_description(prompt=task["prompt"])

        def ok(text):
            try:
                return bool(rule.check_following(text))
            except Exception:       # a checker that can't read the reply counts as not followed
                return False

        strict.append(bool(output.strip()) and ok(output))
        loose.append(any(ok(v) for v in variants))
    return loose, strict


def score_rules(task, output):
    """Fraction of rules followed (loose check)."""
    loose, _ = check_rules(task, output)
    return sum(loose) / len(loose)


def score_final(task, output, timeout=10):
    kind = answer_kind(task)
    if task["type"] not in SCORABLE:
        raise NotImplementedError(f"no scorer yet for {task['type']}")
    if task["type"] in RULES:
        return score_rules(task, output)
    if kind == "number":
        return score_gsm8k(task, output)
    if kind == "latex":
        return score_latex(task, output)
    if kind == "short":
        return score_short(task, output)
    if kind == "mcq":
        return score_mcq(task, output)
    return score_code(task, output, timeout)


def mbpp_signature(row):
    """MBPP+ questions don't name the function, but the tests call it by name."""
    name = re.findall(r"assertion\((\w+)\(", row["answer"]["test"])[-1]
    m = re.search(rf"^def {name}\([^)]*\)[^:]*:", row["answer"]["reference"], flags=re.MULTILINE)
    sig = " ".join(m.group(0).split()) if m else f"def {name}(...):"
    return name, sig


def from_final(row):
    task = {
        "task_id": row["id"],
        "type": row["source"],
        "domain": row["domain"],
        "difficulty": row["difficulty"],
        "eval_type": row["eval_type"],
        "prompt": row["question"],
        "answer": row["answer"],
        "meta": {},
    }
    if row["source"] == "humaneval_plus":
        task["prompt"] = "Complete this Python function.\n\n" + row["question"]
        task["meta"] = {"code_prompt": row["question"], "entry_point": row["answer"]["entry_point"]}
    elif row["source"] == "mbpp_plus":
        name, sig = mbpp_signature(row)
        task["prompt"] = f"{row['question']}\n\nWrite it as a Python function with this signature:\n{sig}"
        task["meta"] = {"entry_point": name}
    elif row["eval_type"] == "code_exec":
        task["meta"] = {"entry_point": row["answer"].get("entry_point")}
    return task


def load_final(cfg):
    """Every task in data/final/. GPQA is not in git, so it is skipped if missing."""
    from src.config import path
    root = path(cfg, "data")
    tasks = []
    with open(root / "manifest.csv", encoding="utf-8") as f:
        for b in csv.DictReader(f):
            file = root / "final" / b["domain"] / b["difficulty"] / f"{b['benchmark']}.jsonl"
            if not file.exists():
                print(f"warning: {file.relative_to(root.parent)} is missing, skipping {b['benchmark']}")
                continue
            tasks += [from_final(r) for r in read_jsonl(file)]
    return tasks


def make_split(cfg):
    """Split the task IDs of every domain x difficulty cell into train and test.
    Uses data/sampled_ids/, so GPQA is included even where the file is missing."""
    from src.config import path
    root = path(cfg, "data")
    cells = defaultdict(list)
    with open(root / "manifest.csv", encoding="utf-8") as f:
        for b in csv.DictReader(f):
            ids = (root / "sampled_ids" / f"{b['benchmark']}.txt").read_text(encoding="utf-8").split()
            cells[(b["domain"], b["difficulty"])] += ids

    sizes = cfg["split"]["per_cell"]
    split = {"seed": cfg["seed"], **{name: [] for name in sizes}}
    for (domain, difficulty), ids in sorted(cells.items()):
        if len(ids) < sum(sizes.values()):
            raise ValueError(f"{domain}/{difficulty} has {len(ids)} tasks, need {sum(sizes.values())}")
        ids = sorted(ids)
        random.Random(f"{cfg['seed']}:{domain}:{difficulty}").shuffle(ids)
        start = 0
        for name, n in sizes.items():
            split[name] += ids[start:start + n]
            start += n
    return split


def load_final_split(cfg, name):
    """Tasks from data/final/ in one part of data/splits.json (train or test),
    minus the benchmarks in `split.exclude`."""
    from src.config import path
    with open(path(cfg, "data") / "splits.json", encoding="utf-8") as f:
        ids = json.load(f)[name]
    skip = set(cfg["split"].get("exclude", []))
    by_id = {t["task_id"]: t for t in load_final(cfg) if t["type"] not in skip}
    return [by_id[i] for i in ids if i in by_id]


# ---------- reading/writing split files ----------

def write_jsonl(rows, file):
    with open(file, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(file):
    with open(file, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_split(cfg, split):
    from src.config import path
    return read_jsonl(path(cfg, "data") / f"{split}.jsonl")
