'''
Step 8: Turn results files into the tables for the poster and paper. 

Goal: take a results file (all of the runs) and turn it into the numbers and tables that will help us to answer our hypotheses.
    Which team is most accurate?
    Which is cheapest? 
    Does the planner beat simple choices? 

Reads every run (one team on one question) and reports:
1. accuracy + tokens for each team, per task type
2. accuracy per 1,000 tokens 
3. baselines: 
    one agent,
    best fixed team, 
    best team per type,
    random pick,
    oracle 

    Usage: python scripts/evaluate.py
'''


########################################################
# --- 1. Load the runs ---
########################################################
print("\n")
print("\nSTEP 1: LOAD THE RUNS ---------- \n")

import pandas as pd                                                         # load pandas (for the tables)

# --- pilot data --- #
# RUNS_FILE = "results/runs.jsonl"                                            # where the resutls will live here

# --- real results --- #
# RUNS_FILE = "results/benchmarks/gpt-4o-mini/runs.jsonl" 
# replace this with an option for user to type in the model they want to run 
import sys
MODEL = sys.argv[1] if len(sys.argv) > 1 else "gpt-4o-mini"      # model name typed after the command (default: gpt-4o-mini)
RUNS_FILE = f"results/benchmarks/{MODEL}/runs.jsonl"             # that model's runs
print("Model:", MODEL)


runs = pd.read_json(RUNS_FILE, lines=True)                                  # read the file into a table
runs = runs[["task_id", "type", "structure", "score", "total_tokens"]]      # keep only the 5 columns I want


## -- domain/difficulty additions [step 1]
# Domain + difficulty for each dataset (from datasets/readme.md)
DATASET_INFO = {                                                            # dictionary/lookup table 
    # math                                                                  # give it the dataset name, it will give back (domain, difficulty)
    "gsm8k":             ("math", "easy"),
    "math500":           ("math", "medium"),
    "aime_2024":         ("math", "hard"),
    "aime_2025":         ("math", "hard"),
    # q&a
    "nq_open":           ("qa", "easy"),
    "hotpotqa":          ("qa", "medium"),
    "musique":           ("qa", "hard"),
    # instruction following
    "ifeval":            ("instruction_following", "easy"),
    "followbench":       ("instruction_following", "medium"),
    "ifbench":           ("instruction_following", "hard"),
    # coding
    "humaneval":         ("coding", "easy"),
    "humaneval_plus":    ("coding", "easy"),
    "mbpp_plus":         ("coding", "medium"),
    "bigcodebench_hard": ("coding", "hard"),
    # science
    "arc_easy":          ("science", "easy"),
    "arc_challenge":     ("science", "medium"),
    "gpqa_diamond":      ("science", "hard"),
}

unknown = ("unknown", "unknown")                                                    # if dataset isn't in list, mark it as unknown instead of crashing
runs["domain"] = runs["type"].map(lambda t: DATASET_INFO.get(t, unknown)[0])        # add new column(s)
runs["difficulty"] = runs["type"].map(lambda t: DATASET_INFO.get(t, unknown)[1])    # fill in each run's domain and difficulty 

missing = sorted(runs.loc[runs["domain"] == "unknown", "type"].unique())            # if missing, tell us which one
if missing:
    print("WARNING: no domain/difficulty for:", missing)




### -------------------------------------------------------------------------- ## 
### ------------- add in train/test split so the numbers are fair ------------ ## 
## before this, my baseline was just picking and scoring on the same questions ## 
##              this makes them look better than they actually are             ## 
### -------------------------------------------------------------------------- ## 

# split: 20 train + 30 test questions per benchmark
import json
with open("data/splits.json") as f:                     # open the list of train/test question ids
    split = json.load(f)

part = {}                                               # lookup: question id -> "train" or "test"
for name in ["train", "test"]:
    for task_id in split[name]:
        part[task_id] = name

runs["part"] = runs["task_id"].map(part)                # new column: is this run train or test?
print(runs["part"].value_counts())                      # check: how many runs in each

### -------------------------------------------------------------------------- ## 


print(f"Loaded {len(runs)} runs")
print(runs.head())




########################################################
# --- 2. Accuracy + tokens per team, per task type
########################################################
    # Teams: single, chain, leader_workers, worker_reviewer, debate
    # Task types: gsm8k, hotpotqa, humaneval 
print("\n")
print("\nSTEP 2: ACCURACY + TOKENS PER TEAM ---------- \n")

team_scores = (
    runs.groupby(["type", "structure"])                                     # put the runs into groups (e.g., "all of the gsm8k runs, grouped by debate")
    .agg(                                                                   # for each group, compute the: 
        accuracy=("score", "mean"),                                         # average score
        avg_tokens=("total_tokens", "mean"),                                # average tokens per question
        n_runs=("score", "count"),                                          # how many runs are in the group (so we know how much to trust it)
    )
    .round(2)
    .reset_index()                                                          # turn the results back into a normal table 
)

print("\nAccuracy + tokens per team, per task type:")
print(team_scores)



########################################################
# --- 3. Accuracy per 1,000 tokens ---
########################################################
print("\n")
print("\nSTEP 3: ACCURACY PER 1000 TOKENS ---------- \n")

team_scores["acc_per_1k_tokens"] = (                                        # add new column "acc_per_1k_tokens"
    team_scores["accuracy"] / team_scores["avg_tokens"] * 1000              # (accuracy / tokens) * 1000    --> higher val = more bang for your buck 
).round(3)

print("\nWith efficiency (accuracy per 1,000 tokens):") 
print(team_scores.sort_values(["type", "acc_per_1k_tokens"],                # put the most efficient team at the top, within each task type
                              ascending=[True, False]))



## -- domain/difficulty additions [step 2]
## add 2 new tables: one by domain and one by difficulty
def score_by(group_col):                                                    # same grouping as section 2, but works for any column we give it
    """Accuracy + tokens for each team, grouped by any column."""
    table = (
        runs.groupby([group_col, "structure"])
        .agg(
            accuracy=("score", "mean"),
            avg_tokens=("total_tokens", "mean"),
            n_runs=("score", "count"),
        )
        .reset_index()
    )
    table["acc_per_1k_tokens"] = table["accuracy"] / table["avg_tokens"] * 1000
    return table.round(3)


by_domain = score_by("domain")                             # each team's scores per DOMAIN (math, qa, coding, ...)
print("\nBy domain (for H1):")        
print(by_domain)

by_difficulty = score_by("difficulty")                     # each team's scores per DIFFICULTY (easy, medium, hard)
print("\nBy difficulty (for H2):")
print(by_difficulty)




########################################################
# 4. --- Baselines ---
########################################################
print("\n")
print("\nSTEP 4: BASELINES ---------- \n")

scores = runs.pivot_table(index="task_id", columns="structure", values="score")                 # pivot table; make data have a row per question; columns are the teams (each cell is going to be that team's score on that question)
tokens = runs.pivot_table(index="task_id", columns="structure", values="total_tokens")          # same thing, but tokens instead of score
task_type = runs.groupby("task_id")["type"].first()                                             # remember which type each of the questions are


### -------------------------------------------------------------------------- ###
### ------------- add in train/test split so the numbers are fair ------------ ###
### ------------- make the baselines score only on test questions ------------ ###
### -------------------------------------------------------------------------- ### 
question_part = runs.groupby("task_id")["part"].first()                 # train or test, per question
train_ids = question_part[question_part == "train"].index               # questions used to PICK teams
test_ids = question_part[question_part == "test"].index                 # questions used to SCORE them

### -------------------------------------------------------------------------- ###




print("\nScore per question (rows) and team (columns):")
print(scores.head())                                                                            # just print first 5 rows to check



# --- first 2 baselines: every baseline is just a different way of choosing ---

# give it a name and a team choice -- do this for every question
# returns the accuracy + average tokens for the choices
def summarize(name, picks):
    """picks = which team gets used for each question."""
    # acc = [scores.loc[t, picks[t]] for t in scores.index]         # change to fit for train/test
    # tok = [tokens.loc[t, picks[t]] for t in scores.index]         # change to fit for train/test
    acc = [scores.loc[t, picks[t]] for t in test_ids]               # fixed once train/test implmented
    tok = [tokens.loc[t, picks[t]] for t in test_ids]               # fixed once train/test implmented

    return {
        "baseline": name,
        "accuracy": round(sum(acc) / len(acc), 3),
        "avg_tokens": round(sum(tok) / len(tok), 1),
    }


# find most accurate team on a set of question 
# if two tie --> cheaper one wins 
def best_team(question_ids):
    """Most accurate team on these questions (ties -> fewer tokens)."""
    acc = scores.loc[question_ids].mean()
    tok = tokens.loc[question_ids].mean()
    ranked = sorted(acc.index, key=lambda team: (-acc[team], tok[team]))
    return ranked[0]


baselines = []

# One agent: always use "single"
baselines.append(summarize("one agent", {t: "single" for t in scores.index}))


### -------------------------------------------------------------------------- ###
### ---------------------- update for train/test split  ---------------------- ###
### ----------- make the baselines choose using train questions only --------- ###
### -------------------------------------------------------------------------- ###
# Best fixed team: the one team that's best overall, used for everything
fixed = best_team(train_ids)   # changed scores.index to train_ids
baselines.append(summarize(f"best fixed ({fixed})", {t: fixed for t in scores.index}))



# Best team per type: pick the best team separately for each task type
# for each type (gsm8k, hotpotqa, humaneval), it finds that type's best team
per_type = {}
for typ in task_type.unique():
    # ids = task_type[task_type == typ].index
    ids = [t for t in train_ids if task_type[t] == typ]             # change for train/test implementation
    per_type[typ] = best_team(ids)
baselines.append(summarize("best per type", {t: per_type[task_type[t]] for t in scores.index}))

# Random pick: average over all teams (what you'd expect picking blindly)
# instead of rolling a dice, take average over all 5 teams
# random baseline = for each question, the average of the 5 teams' scores
# !! this is the floor -- our planner has to beat this. if it can't do better than picking blindly, it isn't actually learning anything
baselines.append({
    "baseline": "random pick",
    "accuracy": round(scores.loc[test_ids].mean(axis=1).mean(), 3),           # add .loc[test_ids] to inplement train/test
    "avg_tokens": round(tokens.loc[test_ids].mean(axis=1).mean(), 1),         # add .loc[test_ids] to inplement train/test
})

# Oracle: for each question, the best team in hindsight (ties -> fewer tokens)
# looks at the answers and picks the best team -- chooses the cheapest one if there is a tie
# this is the ceiling -- no planner can beat it
oracle = {}
for t in scores.index:
    best_score = scores.loc[t].max()
    tied = scores.columns[scores.loc[t] == best_score]
    oracle[t] = tokens.loc[t, tied].idxmin()
baselines.append(summarize("oracle", oracle))

print("\nBest team per type:", per_type)


print("\nBaselines:")
print(pd.DataFrame(baselines))




########################################################
# --- 5. Save the tables ---
########################################################
print("\n")
print("\nSTEP 5: SAVE THE TABLES ----------")

from pathlib import Path

OUT_DIR = Path("results/eval") / MODEL          # each model gets its own folder, e.g. results/eval/gpt-4o
OUT_DIR.mkdir(parents=True, exist_ok=True)

team_scores.to_csv(OUT_DIR / "team_scores.csv", index=False)                # team scores
pd.DataFrame(baselines).to_csv(OUT_DIR / "baselines.csv", index=False)      # baselines

by_domain.to_csv(OUT_DIR / "by_domain.csv", index=False)                    # by domain 
by_difficulty.to_csv(OUT_DIR / "by_difficulty.csv", index=False)            # by difficuly

print(f"Saved tables to {OUT_DIR}/")
print("\n")