"""Run one team structure on one task.

The agent prompt follows the layout of the Organized-LLM-Agents prompts
(Guo et al. 2024): who you are and who your teammates are, the organization
instructions, the goal, the dialogue so far, then the response format.
"""
import json
import threading

from src import llm
from src.structures import TOPOLOGIES, steps
from src.tasks import check_rules, exact_match, exact_match_any, final_answer, format_for, score

_write_lock = threading.Lock()


def system_prompt(structure, agent, task):
    others = [a["id"] for a in structure["agents"] if a["id"] != agent["id"]]
    team = (f"You are {agent['id']}, working with {', '.join(others)}."
            if others else f"You are {agent['id']}, working alone.")
    rules = "\n".join(f"- {r}" for r in structure["rules"])
    return (
        f"{team}\n\n"
        f"Organization: {TOPOLOGIES[structure['topology']]}\n"
        f"Your role: {agent['role']}\n"
        f"Rules:\n{rules}\n\n"
        "Keep messages short. Don't be polite or repeat what others said; every word costs tokens.\n\n"
        f"Task:\n{task['prompt']}"
    )


def user_prompt(visible, is_final, task):
    if visible:
        history = "\n\n".join(f"[{m['agent']}]: {m['content']}" for m in visible)
    else:
        history = "(none yet)"
    text = f"Messages so far:\n{history}\n\n"
    if is_final:
        text += "This is the last turn. Give the team's final answer.\n" + format_for(task)
    else:
        text += "Write your message now."
    return text


def can_see(agent, message):
    sees = agent.get("sees")
    return sees is None or message["agent"] in sees or message["agent"] == agent["id"]


def run(structure, task, cfg):
    agents = {a["id"]: a for a in structure["agents"]}
    groups = steps(structure)
    transcript = []
    prompt_tokens = completion_tokens = calls = cached = 0

    for i, group in enumerate(groups):
        before = list(transcript)               # agents in one step don't see each other
        is_final = i == len(groups) - 1
        for agent_id in group:
            agent = agents[agent_id]
            visible = [m for m in before if can_see(agent, m)]
            reply = llm.chat(
                [{"role": "system", "content": system_prompt(structure, agent, task)},
                 {"role": "user", "content": user_prompt(visible, is_final, task)}],
                cfg=cfg,
            )
            transcript.append({"agent": agent_id, "content": reply["text"]})
            prompt_tokens += reply["prompt_tokens"]
            completion_tokens += reply["completion_tokens"]
            calls += 1
            cached += reply["cached"]

    output = transcript[-1]["content"]
    is_code = task["type"] == "humaneval" or task.get("eval_type") == "code_exec"
    result = {
        "task_id": task["task_id"],
        "type": task["type"],
        **{k: task[k] for k in ["domain", "difficulty", "eval_type"] if k in task},
        "structure": structure["name"],
        "model": cfg["models"]["task_model"],
        "answer": output,
        "score": score(task, output, **({"timeout": cfg["run"]["code_timeout_s"]} if is_code else {})),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "cost_usd": llm.cost(prompt_tokens, completion_tokens, cfg["models"]["task_model"], cfg),
        "turns": calls,
        "cached_calls": cached,
        "transcript": transcript,
    }
    if task["type"] in {"nq_open", "hotpotqa", "musique"} and "eval_type" in task:
        result["exact_match"] = exact_match_any(task, output)
    elif task["type"] in {"ifeval", "ifbench"} and "eval_type" in task:
        _, strict = check_rules(task, output)
        result["all_rules_strict"] = float(all(strict))   # the number IFEval/IFBench papers report
    elif task["type"] == "hotpotqa":
        ans = final_answer(output)
        result["exact_match"] = exact_match(ans, task["answer"]) if ans else 0.0
    return result


# ---------- results file ----------

def done_pairs(file):
    """{(task_id, structure)} already in the results file."""
    if not file.exists():
        return set()
    with open(file, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {(r["task_id"], r["structure"]) for r in rows}


def append(result, file):
    with _write_lock:
        file.parent.mkdir(parents=True, exist_ok=True)
        with open(file, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
