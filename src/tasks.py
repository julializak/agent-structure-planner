"""Load the three benchmarks into one task format, and score answers.

Task format:
    {"task_id", "type", "prompt", "answer", "meta"}
Every scorer takes (task, output_text) and returns a float in [0, 1].
"""
import json
import re
import string
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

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


def score_humaneval(task, output, timeout=10):
    code = code_block(output)
    if code is None:
        return 0.0
    meta = task["meta"]
    # The prompt goes first so its imports and helper functions exist. If the
    # model wrote only the function body, it is attached to the prompt's signature.
    if f"def {meta['entry_point']}" in code:
        program = meta["code_prompt"] + "\n\n" + code
    else:
        program = meta["code_prompt"] + code
    program += "\n\n" + meta["test"] + f"\n\ncheck({meta['entry_point']})\n"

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
    return SCORERS[task["type"]](task, output, **kwargs)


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
