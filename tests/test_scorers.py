import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.tasks import f1, from_gsm8k, score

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
