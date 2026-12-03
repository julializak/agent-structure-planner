import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from src.config import load_config
from src.tasks import (check_rules, exact_match_any, f1, format_for, format_instruction, from_gsm8k,
                       make_split, mbpp_signature, score)

GSM = {"type": "gsm8k", "answer": "1200", "meta": {}}
HOT = {"type": "hotpotqa", "answer": "the Eiffel Tower", "meta": {}}
HE = {
    "type": "humaneval",
    "answer": "",
    "meta": {
        "code_prompt": 'def add(a, b):\n    """Return a + b."""\n',
        "test": "def check(f):\n    assert f(2, 3) == 5\n    assert f(-1, 1) == 0\n",
        "entry_point": "add",
    },
}


def test_gsm8k_gold_parsing():
    row = {"question": "q", "answer": "work...\n#### 1,200"}
    assert from_gsm8k(row, 0)["answer"] == "1200"


def test_gsm8k():
    assert score(GSM, "Some work.\nFINAL ANSWER: 1200") == 1.0
    assert score(GSM, "FINAL ANSWER: $1,200.") == 1.0
    assert score(GSM, "FINAL ANSWER: 1200.0") == 1.0
    assert score(GSM, "FINAL ANSWER: 1100") == 0.0
    assert score(GSM, "The answer is 1200") == 0.0   # missing format


def test_hotpotqa():
    assert score(HOT, "FINAL ANSWER: Eiffel Tower") == 1.0
    assert score(HOT, "FINAL ANSWER: Big Ben") == 0.0
    assert 0 < score(HOT, "FINAL ANSWER: the tower in Paris") < 1
    assert score(HOT, "Eiffel Tower") == 0.0          # missing format
    assert f1("Yes", "yes") == 1.0


def test_humaneval_full_function():
    good = "```python\ndef add(a, b):\n    return a + b\n```"
    bad = "```python\ndef add(a, b):\n    return a - b\n```"
    assert score(HE, good) == 1.0
    assert score(HE, bad) == 0.0


def test_humaneval_body_only_and_missing():
    assert score(HE, "```python\n    return a + b\n```") == 1.0
    assert score(HE, "def add(a, b): return a + b") == 0.0   # no code block


def test_humaneval_timeout():
    loop = "```python\ndef add(a, b):\n    while True:\n        pass\n```"
    assert score(HE, loop, timeout=1) == 0.0


# ---------- tasks from data/final/ ----------

def final(source, answer, eval_type="exact_match", **meta):
    return {"type": source, "eval_type": eval_type, "answer": answer, "meta": meta}


def test_final_number():
    t = final("aime_2024", "204")
    assert score(t, "FINAL ANSWER: 204") == 1.0
    assert score(t, "FINAL ANSWER: 205") == 0.0


def test_final_latex():
    t = final("math500", r"\left( 3, \frac{\pi}{2} \right)")
    assert score(t, r"FINAL ANSWER: (3, \frac{\pi}{2})") == 1.0
    assert score(t, r"FINAL ANSWER: (3, \pi)") == 0.0
    assert score(final("math500", r"\frac{1}{2}"), "FINAL ANSWER: 0.5") == 1.0


def test_final_short_answer_list():
    t = final("nq_open", ["Bobby Scott", "Bob Russell"])
    assert score(t, "FINAL ANSWER: Bob Russell") == 1.0
    assert score(t, "FINAL ANSWER: Elton John") == 0.0
    assert exact_match_any(t, "FINAL ANSWER: bobby scott.") == 1.0


def test_final_mcq():
    t = final("arc_easy", "C", "mcq")
    for reply in ["FINAL ANSWER: C", "FINAL ANSWER: (C)", "FINAL ANSWER: C) Days get shorter"]:
        assert score(t, reply) == 1.0
    assert score(t, "FINAL ANSWER: B") == 0.0
    assert score(final("arc_easy", "3", "mcq"), "FINAL ANSWER: (3)") == 1.0


def test_final_mbpp():
    t = final("mbpp_plus", {"test": "assert add(2, 3) == 5\n", "reference": ""}, "code_exec",
              entry_point="add")
    assert score(t, "```python\ndef add(a, b):\n    return a + b\n```") == 1.0
    assert score(t, "```python\ndef add(a, b):\n    return a - b\n```") == 0.0


def test_final_humaneval_plus():
    t = final("humaneval_plus", {"test": HE["meta"]["test"], "entry_point": "add"}, "code_exec",
              code_prompt=HE["meta"]["code_prompt"], entry_point="add")
    assert score(t, "```python\n    return a + b\n```") == 1.0
    assert score(t, "no code") == 0.0


def rules(source, *pairs, prompt="Write something."):
    t = final(source, {"ids": [p[0] for p in pairs], "kwargs": [p[1] for p in pairs]}, "ifeval_checker")
    t["prompt"] = prompt
    return t


def test_ifeval_rules():
    t = rules("ifeval", ("punctuation:no_comma", {}),
              ("length_constraints:number_words", {"num_words": 5, "relation": "at least",
                                                   "num_highlights": None}))
    assert score(t, "one two three four five six") == 1.0
    assert score(t, "one, two three four five six") == 0.5      # comma rule broken
    assert score(t, "one two") == 0.5                           # too short


def test_ifeval_loose_drops_intro_line():
    t = rules("ifeval", ("change_case:english_capital", {}))
    reply = "Sure, here it is:\nTHE WEATHER IS SUNNY AND WARM TODAY IN THE CITY."
    assert score(t, reply) == 1.0                    # loose: first line removed
    assert check_rules(t, reply)[1] == [False]       # strict: fails


def test_ifeval_prompt_rule():
    t = rules("ifeval", ("combination:repeat_prompt", {"prompt_to_repeat": "Say hi."}), prompt="Say hi.")
    assert score(t, "Say hi. Hi!") == 1.0
    assert score(t, "Hi!") == 0.0


def test_ifbench_rule():
    t = rules("ifbench", ("count:word_count_range", {"min_words": 3, "max_words": 5}))
    assert score(t, "one two three four") == 1.0
    assert score(t, "one two three four five six seven") == 0.0


def test_final_no_scorer_yet():
    with pytest.raises(NotImplementedError):
        score(final("followbench", {}, "llm_judge"), "anything")


def test_format_for():
    assert format_for(final("arc_easy", "C", "mcq")).startswith("End your reply")
    assert "FINAL ANSWER" not in format_for(final("ifeval", {}, "ifeval_checker"))
    assert format_for(GSM) == format_instruction("gsm8k")    # pilot prompts unchanged


def test_mbpp_signature():
    row = {"answer": {"test": "assertion(add(*inp), exp, 0)",
                      "reference": "import math\ndef helper():\n  pass\ndef add(a,\n        b):\n  return a+b\n"}}
    assert mbpp_signature(row) == ("add", "def add(a, b):")


def test_split_is_fixed_and_disjoint():
    cfg = load_config()
    a, b = make_split(cfg), make_split(cfg)
    assert a == b
    ids = a["train"] + a["test"]
    assert len(ids) == len(set(ids)) == 15 * sum(cfg["split"]["per_cell"].values())
