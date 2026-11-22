# Project Spec

## Idea

Different problems suit different multi-agent team setups. A math problem might be best solved by one agent, while a coding problem might benefit from a writer and a reviewer. We want a planner that looks at a problem and picks the team structure for it.

We borrow the critic + coordinator loop from Guo et al. 2024, [Embodied LLM Agents Learn to Cooperate in Organized Teams](https://arxiv.org/abs/2403.12482): the critic reviews how a team did, and the coordinator uses that to propose a better team.

Course project, 3 people, about 3 weeks. Code should be simple and cheap to run.

## Ground rules

- Python 3.11+, plain `openai` SDK, no agent frameworks.
- API key comes from `.env`. All settings are in `config.yaml`.
- Every LLM call is cached in `cache/`, so rerunning anything is free.
- Retry on rate limits, count tokens on every call, fix the random seed.

## Code layout

- `src/` holds the library: `llm.py`, `tasks.py`, `structures.py`, `runner.py`, `critic.py`, `planner.py`, `evaluate.py`.
- `scripts/` holds one script per step, run from the repo root.
- `structures/` has one YAML per team. `prompts/` has the critic, coordinator and planner prompts.
- `data/` has the train/test split. `results/` has run outputs.

## Steps

### 1. Data

We use three benchmarks from Hugging Face (IDs are in `config.yaml`): GSM8K (math), HotpotQA (multi-hop questions, with context paragraphs included) and HumanEval (Python functions). We sample 160 problems from each and split them 60 train / 100 test, so 180 train and 300 test. Test is the larger half because that is where we compare methods, and 100 per type keeps the noise to about ±5 points.

Each task is one line in `data/train.jsonl` or `data/test.jsonl`:

```json
{"task_id": "gsm8k-0012", "type": "gsm8k", "prompt": "...", "answer": "...", "meta": {}}
```

For HumanEval, `meta` holds the unit tests and the function name.

The last agent ends with `FINAL ANSWER: ...`, or for code, a single python code block. Scoring gives each answer a 0–1 score:

- GSM8K: 1 if the final number matches.
- HotpotQA: word-overlap F1 with the gold answer.
- HumanEval: 1 if the code passes its tests (run in a subprocess, 10 s limit).

### 2. Team structures

A structure is a YAML file listing the agents, their roles, some rules, and the order they speak in:

```yaml
name: leader_workers
topology: centralized
agents:
  - {id: leader,  role: "Splits the problem, assigns parts, combines the answers."}
  - {id: worker1, role: "Solves the part you are given.", sees: [leader]}
  - {id: worker2, role: "Solves the part you are given.", sees: [leader]}
rules:
  - "Workers only talk to the leader."
turn_order: [leader, [worker1, worker2], leader]
final_agent: leader
```

Agents speak once per entry in `turn_order`. A list like `[worker1, worker2]` means they speak at the same time, so neither sees the other's message from that step. An agent sees every earlier message unless `sees` limits it to certain agents. The last step must be the final agent on its own; that message is the one that gets scored. `topology` is one of `single`, `centralized`, `decentralized`, `chain`, `review`, and each maps to a one-line description the agents are given.

We start with five: `single` (one agent), `leader_workers`, `debate` (three agents answer, revise once, a judge picks), `chain` (planner, solver, checker) and `worker_reviewer` (write, critique, revise).

### 3. Runner

`run(structure, task)` plays out the conversation, scores the final answer, and appends a record to `results/runs.jsonl` with the score, token counts and transcript. Finished (task, structure) pairs are skipped, so runs can be stopped and resumed.

Each agent gets one system message (who it is, its teammates, the organization, its role, the rules, the task) and one user message (the messages it can see so far). This follows the layout of the agent prompts in the Organized-LLM-Agents repo. Only the final turn is told the answer format.

### 4. Pilot

Run all five structures on 7 train tasks of each type (`scripts/pilot.py`). Read the transcripts for format bugs and estimate what the full plan will cost. Stop here and check the cost before going further.

### 5. Train runs

Run all five structures on all 180 train tasks.

### 6. Critic and coordinator

For each task type, start from `leader_workers` and repeat 4 times:

1. Run the current structure on 10 train tasks.
2. The critic reviews each run (what helped, what hurt).
3. The coordinator reads the reviews and writes a new structure YAML.

Keep the structure with the best score after a small penalty for token use, and save it as `structures/reflect_<type>.yaml`. At the end, the critic also writes a few general lessons per task type to `results/lessons.json`.

For comparison, run the same loop once without the critic, where the coordinator only sees scores and transcripts.

### 7. Planner

For each test task, the planner gets the task, the list of structures, the lessons, and how each structure did on the 5 most similar train tasks (found with embeddings). It returns one structure name and a short reason.

We also try the planner without lessons, and without the similar-task results, to see what each part adds.

### 8. Evaluation

Run every structure on all 300 test tasks. That gives us the planner's results and these baselines:

- Single agent on everything.
- Best fixed: the structure with the best train accuracy, used on everything.
- Random pick.
- Oracle: the best structure for each task in hindsight.

Report accuracy and cost per task, overall and by type. Also report how much of the gap between best fixed and oracle the planner closes, and which structures it picks. Output CSV tables and a couple of charts.

## Done when

1. The train/test files exist and the scorer tests pass.
2. All five structures run on a few tasks of each type, and a rerun costs nothing.
3. The pilot prints a cost estimate.
4. Every train task has a result for every structure.
5. There are at least 3 `reflect_*` structures and a lessons file.
6. The planner picks a valid structure for every test task.
7. The report script writes the tables and charts.
