"""Load and validate team structure YAMLs.

A structure lists agents (id, role, optional `sees`), rules, a turn order and
the final agent. A `turn_order` entry is either one agent id, or a list of ids
that speak at the same time (none of them sees the others' message from that
step).
"""
from pathlib import Path

import yaml

TOPOLOGIES = {
    "single": "One agent solves the task alone.",
    "centralized": "A leader coordinates the other agents; they report back to the leader.",
    "decentralized": "Peers work as equals and see each other's answers.",
    "chain": "Each agent passes its work to the next one in a fixed line.",
    "review": "One agent writes a solution, another critiques it, and the writer revises.",
}


def steps(structure):
    """turn_order as a list of groups, e.g. [["leader"], ["w1", "w2"], ["leader"]]."""
    return [s if isinstance(s, list) else [s] for s in structure["turn_order"]]


def validate(s):
    """Raise ValueError describing the first problem found."""
    for key in ["name", "topology", "agents", "rules", "turn_order", "final_agent"]:
        if key not in s:
            raise ValueError(f"missing field '{key}'")
    if s["topology"] not in TOPOLOGIES:
        raise ValueError(f"unknown topology '{s['topology']}', use one of {list(TOPOLOGIES)}")
    if not s["agents"]:
        raise ValueError("no agents")

    ids = [a.get("id") for a in s["agents"]]
    if None in ids or len(set(ids)) != len(ids):
        raise ValueError("every agent needs a unique id")
    for a in s["agents"]:
        if not a.get("role"):
            raise ValueError(f"agent '{a['id']}' has no role")
        for other in a.get("sees", []):
            if other not in ids:
                raise ValueError(f"agent '{a['id']}' sees unknown agent '{other}'")

    if not isinstance(s["rules"], list) or not s["rules"]:
        raise ValueError("rules must be a non-empty list")
    if not isinstance(s["turn_order"], list) or not s["turn_order"]:
        raise ValueError("turn_order must be a non-empty list")
    for group in steps(s):
        for agent in group:
            if agent not in ids:
                raise ValueError(f"turn_order names unknown agent '{agent}'")
        if len(set(group)) != len(group):
            raise ValueError("an agent appears twice in the same turn_order step")

    last = steps(s)[-1]
    if last != [s["final_agent"]]:
        raise ValueError("the last turn_order step must be the final_agent alone")
    return s


def load(file):
    with open(file, encoding="utf-8") as f:
        s = yaml.safe_load(f)
    try:
        return validate(s)
    except ValueError as e:
        raise ValueError(f"{file}: {e}") from None


def load_all(folder):
    """{name: structure} for every YAML in the folder."""
    out = {}
    for file in sorted(Path(folder).glob("*.yaml")):
        s = load(file)
        out[s["name"]] = s
    return out
