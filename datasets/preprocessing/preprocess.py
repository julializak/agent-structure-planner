# scripts/preprocess.py
import json, os
from datasets import load_dataset

def row(id, domain, difficulty, source, question, answer, eval_type):
    return dict(id=id, domain=domain, difficulty=difficulty, source=source,
                question=question, answer=answer, eval_type=eval_type)

# ---- one converter per benchmark ----
def gsm8k(ex, i):
    return row(f"gsm8k-{i:04d}", "math", "easy", "gsm8k",
               ex["question"], ex["answer"].split("####")[-1].strip().replace(",",""), "exact_match")

def math500(ex, i):
    return row(f"math500-{i:04d}", "math", "medium", "math500",
               ex["problem"], ex["answer"], "exact_match")

def hotpotqa(ex, i):
    return row(f"hotpotqa-{i:04d}", "qa", "medium", "hotpotqa",
               ex["question"], [ex["answer"]], "exact_match")

def ifeval(ex, i):
    return row(f"ifeval-{i:04d}", "instruction_following", "easy", "ifeval",
               ex["prompt"], {"ids": ex["instruction_id_list"], "kwargs": ex["kwargs"]},
               "ifeval_checker")

def humanevalplus(ex, i):
    return row(f"humanevalplus-{i:04d}", "coding", "easy", "humaneval_plus",
               ex["prompt"], {"test": ex["test"], "entry_point": ex["entry_point"]},
               "code_exec")

def nq_open(ex, i):
    return row(f"nq_open-{i:04d}", "qa", "easy", "nq_open",
               ex["question"], ex["answer"], "exact_match")

def mbppplus(ex, i):
    return row(f"mbpp_plus-{i:04d}", "coding", "medium", "mbpp_plus",
               ex["prompt"], {"test": ex["test"], "reference": ex["code"]},
               "code_exec")

def aime(source):
    def convert(ex, i):
        return row(f"{source}-{i:04d}", "math", "hard", source,
                   ex["problem"], str(ex["answer"]), "exact_match")
    return convert

def bigcodebench(ex, i):
    return row(f"bigcodebench_hard-{i:04d}", "coding", "hard", "bigcodebench_hard",
               ex["instruct_prompt"],
               {"test": ex["test"], "entry_point": ex["entry_point"],
                "reference": ex["canonical_solution"]},
               "code_exec")

def gpqa(ex, i):
    import random
    opts = [ex["Correct Answer"], ex["Incorrect Answer 1"],
            ex["Incorrect Answer 2"], ex["Incorrect Answer 3"]]
    opts = [o.strip() for o in opts]
    correct = opts[0]
    random.Random(f"42:{i}").shuffle(opts)
    letters = "ABCD"
    choices = " ".join(f"({l}) {o}" for l, o in zip(letters, opts))
    return row(f"gpqa_diamond-{i:04d}", "science", "hard", "gpqa_diamond",
               f'{ex["Question"].strip()} {choices}',
               letters[opts.index(correct)], "mcq")

def ifbench(ex, i):
    return row(f"ifbench-{i:04d}", "instruction_following", "hard", "ifbench",
               ex["prompt"], {"ids": ex["instruction_id_list"], "kwargs": ex["kwargs"]},
                              "ifeval_checker")

def musique(ex, i):
    return row(f"musique-{i:04d}", "qa", "hard", "musique",
               ex["question"], [ex["answer"]] + ex["answer_aliases"],
               "exact_match")

def followbench(ex, i):
    return row(f"followbench-{i:04d}", "instruction_following", "medium", "followbench",
               ex["instruction"],
               {"level": ex["level"], "category": ex["category"], "target": ex["target"]},
               "llm_judge")

def arc(difficulty, source):
    def convert(ex, i):
        opts = " ".join(f"({l}) {t}" for l, t in zip(ex["choices"]["label"], ex["choices"]["text"]))
        return row(f"{source}-{i:04d}", "science", difficulty, source,
                   f'{ex["question"]} {opts}', ex["answerKey"], "mcq")
    return convert

# ---- registry: (hf_path, config, split, converter, out_path) ----
BENCHMARKS = [
    ("openai/gsm8k", "main", "test", gsm8k, "math/easy/gsm8k.jsonl"),
    ("HuggingFaceH4/MATH-500", None, "test", math500, "math/medium/math500.jsonl"),
    ("hotpotqa/hotpot_qa", "distractor", "validation", hotpotqa, "qa/medium/hotpotqa.jsonl"),
    ("google/IFEval", None, "train", ifeval, "instruction_following/easy/ifeval.jsonl"),
    ("evalplus/humanevalplus", None, "test", humanevalplus, "coding/easy/humaneval_plus.jsonl"),
    ("allenai/ai2_arc", "ARC-Easy", "test", arc("easy", "arc_easy"), "science/easy/arc_easy.jsonl"),
    ("allenai/ai2_arc", "ARC-Challenge", "test", arc("medium", "arc_challenge"), "science/medium/arc_challenge.jsonl"),
    ("google-research-datasets/nq_open", None, "validation", nq_open, "qa/easy/nq_open.jsonl"),
    ("evalplus/mbppplus", None, "test", mbppplus, "coding/medium/mbpp_plus.jsonl"),
    ("HuggingFaceH4/aime_2024", None, "train", aime("aime_2024"), "math/hard/aime_2024.jsonl"),
    ("yentinglin/aime_2025", None, "train", aime("aime_2025"), "math/hard/aime_2025.jsonl"),
    ("bigcode/bigcodebench-hard", None, "v0.1.4", bigcodebench, "coding/hard/bigcodebench_hard.jsonl"),
    ("Idavidrein/gpqa", "gpqa_diamond", "train", gpqa, "science/hard/gpqa_diamond.jsonl"),
    ("allenai/IFBench_test", None, "train", ifbench, "instruction_following/hard/ifbench.jsonl"),
    ("data/raw/musique", None, "validation", musique, "qa/hard/musique.jsonl"),
    ("data/raw/followbench_merged", None, "train", followbench, "instruction_following/medium/followbench.jsonl"),

]

for path, config, split, convert, out in BENCHMARKS:
    ds = load_dataset(path, config, split=split)
    if "followbench" in out:
        ds = ds.filter(lambda ex: ex["level"] > 0)
    out = f"data/processed/{out}"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        for i, ex in enumerate(ds):
            f.write(json.dumps(convert(ex, i)) + "\n")
    print(f"{out}: {len(ds)} rows")
