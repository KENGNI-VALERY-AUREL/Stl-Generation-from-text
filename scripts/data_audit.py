"""Audit and cleaning of the CAD-Coder training data (tasks E3 and E4).

Steps:
  1. Describe every JSON file of the dataset (rows, format of the target code, overlap
     with the training split).
  2. Clean the training split: remove duplicate (description, code) pairs and every row
     whose CAD model (model_path) or pair also appears in validation or test.
  3. Check the benchmark for leakage: any training description sharing a numeric word
     5-gram with a benchmark description is removed.
  4. Write the clean rows to data/train_clean.jsonl (not tracked by Git) and the counts
     to results/data_audit.json (to commit).

Usage (from the repository root, e.g. on Colab):
    python scripts/data_audit.py
    python scripts/data_audit.py --skip-files     # skip step 1 (faster)
"""
import argparse
import json
import os
import statistics
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets import load_dataset
from huggingface_hub import hf_hub_download

from src.dataprep import (clean_train, get_text, leaks_benchmark, numeric_shingles,
                          pair_key)
from src.utils import load_config

FILES = ["cad_data_train_all.json", "cad_data_train_cot.json", "cad_data_train_high.json",
         "cad_data_train_middle.json", "cad_data_validation.json", "cad_data_test_cot.json"]

parser = argparse.ArgumentParser()
parser.add_argument("--skip-files", action="store_true", help="skip the per-file description")
args = parser.parse_args()

cfg = load_config()
repo = cfg["data"]["dataset"]
report = {}


def load_rows(path: str) -> list:
    """Read a JSON file (a list of rows) or a JSON-lines file."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a list of rows, got {type(data).__name__}")
    return data


def target_format(rows: list) -> dict:
    """Share of target programs starting with 'import cadquery' or containing code fences."""
    codes = [get_text(r["messages"], "assistant") for r in rows]
    return {
        "starts_with_import_cadquery": sum(c.lstrip().startswith("import cadquery") for c in codes) / len(codes),
        "contains_code_fence": sum("```" in c for c in codes) / len(codes),
        "median_chars": statistics.median(len(c) for c in codes),
    }


# ------------------------------------------------------------------ canonical splits
ds = {s: load_dataset(repo, split=s) for s in ("train", "validation", "test")}
messages = {s: ds[s]["messages"] for s in ds}
paths = {s: ds[s]["model_path"] for s in ds}
train_keys = {pair_key(m) for m in messages["train"]}

# ------------------------------------------------------------------ 1) per-file description
if not args.skip_files:
    print("== Files of the dataset ==")
    report["files"] = {}
    total = 0
    for name in FILES:
        rows = load_rows(hf_hub_download(repo, name, repo_type="dataset"))
        keys = [pair_key(r["messages"]) for r in rows]
        info = {"rows": len(rows), "unique_pairs": len(set(keys)),
                "pairs_in_train_split": sum(k in train_keys for k in set(keys)),
                **target_format(rows)}
        report["files"][name] = info
        if "train" in name:
            total += len(rows)
        print(f"{name:28s} rows {info['rows']:7d} | unique {info['unique_pairs']:7d} | "
              f"in train split {info['pairs_in_train_split']:7d} | "
              f"starts with import {info['starts_with_import_cadquery']:.0%} | "
              f"fences {info['contains_code_fence']:.0%}")
        del rows
    print(f"Sum of the four train files: {total} (train split: {len(messages['train'])})")

# ------------------------------------------------------------------ 2) cleaning
blocked_paths = set(paths["validation"]) | set(paths["test"])
blocked_keys = {pair_key(m) for s in ("validation", "test") for m in messages[s]}
kept, removed = clean_train(messages["train"], paths["train"], blocked_paths, blocked_keys)
kept_paths = Counter(paths["train"][i] for i in kept)
report["train"] = {
    "rows_in_split": len(messages["train"]),
    "removed": removed,
    "rows_after_cleaning": len(kept),
    "unique_model_paths": len(kept_paths),
    "model_paths_with_several_rows": sum(c > 1 for c in kept_paths.values()),
    "max_rows_per_model_path": max(kept_paths.values()),
}
print("\n== Cleaning of the training split ==")
print(json.dumps(report["train"], indent=2))

# ------------------------------------------------------------------ 3) benchmark leakage
bench = []
for path in (cfg["benchmark"]["path"], "benchmark/dev_200.json"):   # frozen test + development set
    if os.path.exists(path):
        with open(path) as f:
            bench += json.load(f)
bench_shingles = set().union(*(numeric_shingles(b["prompt"]) for b in bench))
leaked = [i for i in kept if leaks_benchmark(get_text(messages["train"][i], "user"), bench_shingles)]
report["leakage_vs_benchmark"] = {"benchmark_prompts": len(bench),
                                  "numeric_5grams_checked": len(bench_shingles),
                                  "training_rows_flagged_and_removed": len(leaked)}
print("\n== Leakage check against the benchmark ==")
print(json.dumps(report["leakage_vs_benchmark"], indent=2))
if leaked:
    print("First flagged descriptions (check them by eye):")
    for i in leaked[:3]:
        print("  -", get_text(messages["train"][i], "user")[:200].replace("\n", " "))
leaked = set(leaked)
final = [i for i in kept if i not in leaked]
report["train"]["rows_final"] = len(final)

# ------------------------------------------------------------------ 4) outputs
os.makedirs(cfg["data"]["cache_dir"], exist_ok=True)
out_path = os.path.join(cfg["data"]["cache_dir"], "train_clean.jsonl")
with open(out_path, "w", encoding="utf-8") as f:
    for i in final:
        f.write(json.dumps({"messages": messages["train"][i],
                            "model_path": paths["train"][i]}) + "\n")
os.makedirs(cfg["results_dir"], exist_ok=True)
with open(os.path.join(cfg["results_dir"], "data_audit.json"), "w") as f:
    json.dump(report, f, indent=2)
print(f"\nRows used for training: {len(final)}")
print(f"Wrote {out_path} and {cfg['results_dir']}/data_audit.json")