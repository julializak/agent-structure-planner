"""Structure validation and runner logic, with a fake LLM (no API calls)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import llm, runner
from src.config import ROOT, load_config
from src.structures import load_all, validate

CFG = load_config()
MENU = load_all(ROOT / "structures")
TASK = {"task_id": "gsm8k-0001", "type": "gsm8k", "prompt": "What is 2 + 3?", "answer": "5", "meta": {}}


def test_menu_loads():
    assert set(MENU) == {"single", "leader_workers", "debate", "chain", "worker_reviewer"}


@pytest.mark.parametrize("change, error", [
    ({"final_agent": "nobody"}, "final_agent"),
    ({"turn_order": ["a", "ghost"]}, "unknown agent"),
    ({"topology": "star"}, "topology"),
    ({"rules": []}, "rules"),
])
def test_validate_rejects(change, error):
    s = {"name": "x", "topology": "single", "agents": [{"id": "a", "role": "r"}],
         "rules": ["r"], "turn_order": ["a"], "final_agent": "a", **change}
    with pytest.raises(ValueError, match=error):
        validate(s)


@pytest.fixture
def fake_llm(monkeypatch):
    """Each agent replies with its name and the agents it could see."""
    calls = []

    def chat(messages, cfg=None, **kw):
        system, user = messages[0]["content"], messages[1]["content"]
        me = system.split(",")[0].removeprefix("You are ")
        seen = [line.split("]")[0][1:] for line in user.splitlines() if line.startswith("[")]
        calls.append((me, seen))
        text = "FINAL ANSWER: 5" if "last turn" in user else f"{me} saw {seen}"
        return {"text": text, "prompt_tokens": 10, "completion_tokens": 2, "cached": False}

    monkeypatch.setattr(llm, "chat", chat)
    return calls


def test_leader_workers_visibility(fake_llm):
    r = runner.run(MENU["leader_workers"], TASK, CFG)
    assert fake_llm == [
        ("leader", []),
        ("worker1", ["leader"]),             # workers only see the leader
        ("worker2", ["leader"]),             # and not each other (same step)
        ("leader", ["leader", "worker1", "worker2"]),
    ]
    assert r["score"] == 1.0 and r["turns"] == 4 and r["total_tokens"] == 48


def test_debate_first_round_is_independent(fake_llm):
    runner.run(MENU["debate"], TASK, CFG)
    first_round = fake_llm[:3]
    assert all(seen == [] for _, seen in first_round)
    assert fake_llm[3][1] == ["debater1", "debater2", "debater3"]


def test_chain_sees_previous_only(fake_llm):
    runner.run(MENU["chain"], TASK, CFG)
    assert fake_llm[2] == ("checker", ["solver"])


def test_resume_skips_done(tmp_path, fake_llm):
    out = tmp_path / "runs.jsonl"
    runner.append(runner.run(MENU["single"], TASK, CFG), out)
    assert runner.done_pairs(out) == {("gsm8k-0001", "single")}


def test_cache_second_call_is_free(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS
    sent = []

    def create(**kw):
        sent.append(kw)
        return NS(choices=[NS(message=NS(content="hi"))],
                  usage=NS(prompt_tokens=7, completion_tokens=3))

    monkeypatch.setattr(llm, "client", lambda: NS(chat=NS(completions=NS(create=create))))
    cfg = {**CFG, "paths": {**CFG["paths"], "cache": str(tmp_path)}}
    msgs = [{"role": "user", "content": "hello"}]
    a = llm.chat(msgs, cfg=cfg)
    b = llm.chat(msgs, cfg=cfg)
    assert len(sent) == 1
    assert not a["cached"] and b["cached"]
    assert b["prompt_tokens"] == 7 and b["text"] == "hi"
