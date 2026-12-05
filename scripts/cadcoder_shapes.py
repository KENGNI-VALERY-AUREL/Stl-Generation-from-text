"""Estimate which shape families CAD-Coder training programs produce, by running a sample.

Each sampled program is executed with the isolated executor, then its solid is classified
(src/shapes.py). Shares are given over all sampled programs, with 95% confidence intervals.
The share of "plate" tells how many training programs resemble the benchmark family.

Usage (on Colab, from the repository root, after scripts/data_audit.py):
    python scripts/cadcoder_shapes.py --n 600
    python scripts/cadcoder_shapes.py --n 300 --workers 2     # quicker
    python scripts/cadcoder_shapes.py --n 600 --reuse         # reclassify files of a previous run
"""
import argparse
import json
import os
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.executor import run_code
from src.metrics import wilson
from src.shapes import classify_solid
from src.utils import load_config

parser = argparse.ArgumentParser()
parser.add_argument("--path", default="data/train_clean.jsonl")
parser.add_argument("--n", type=int, default=600, help="programs to execute")
parser.add_argument("--workers", type=int, default=4)
parser.add_argument("--reuse", action="store_true",
                    help="reuse the programs already executed in outputs/shapes (same --n as before)")
args = parser.parse_args()

cfg = load_config()

# Sample line numbers first, then read only those lines (low memory)
with open(args.path, encoding="utf-8") as f:
    total = sum(1 for _ in f)
chosen = set(random.Random(cfg["seed"]).sample(range(total), args.n))
samples = []
with open(args.path, encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i in chosen:
            messages = json.loads(line)["messages"]
            samples.append((i, messages[0]["content"], messages[1]["content"]))
print(f"{total} programs in the file, {len(samples)} sampled")


def run(sample):
    i, _, code = sample
    base = f"outputs/shapes/s{i}"
    if args.reuse and os.path.exists(base + ".json"):   # result of a previous execution
        with open(base + ".json") as f:
            res = json.load(f)
        if res["ok"]:
            res["step_path"] = base + ".step"
        return res
    return run_code(code, out_dir="outputs/shapes", name=f"s{i}",
                    timeout_s=cfg["executor"]["timeout_s"])


# Execution in parallel (isolated processes); classification one by one in this process
with ThreadPoolExecutor(max_workers=args.workers) as pool:
    results = list(pool.map(run, samples))

rows = []
for (i, description, _), res in zip(samples, results):
    if not res["ok"]:
        rows.append({"index": i, "category": f"failed: {res['stage']}", "n_holes": None,
                     "thickness_axis": None, "centered": None})
        continue
    try:
        info = classify_solid(res["step_path"])
    except Exception as e:  # keep the survey going; report the problem
        info = {"category": f"classifier error: {type(e).__name__}", "n_holes": None,
                "thickness_axis": None, "centered": None}
    rows.append({"index": i, "category": info["category"], "n_holes": info["n_holes"],
                 "thickness_axis": info["thickness_axis"], "centered": info["centered"],
                 "description": description})

counts = Counter(r["category"] for r in rows)
n = len(rows)
print(f"\nCategories over the {n} sampled programs:")
for cat, c in counts.most_common():
    lo, hi = wilson(c, n)
    print(f"  {cat:34s} {c:4d}  {c / n:6.1%}  (95% CI {lo:.1%} to {hi:.1%})")

plates = [r for r in rows if r["category"] == "plate"]
print(f"\nPlates: {len(plates)} of {n}; holes per plate: "
      f"{dict(sorted(Counter(r['n_holes'] for r in plates).items()))}")
if plates:
    axes = Counter(r["thickness_axis"] for r in plates)
    centered = sum(bool(r["centered"]) for r in plates)
    ours = sum(r["thickness_axis"] == "Z" and bool(r["centered"]) for r in plates)
    print("Thickness axis of the plates:", dict(sorted(axes.items())))
    print(f"Centered on the origin: {centered}/{len(plates)} | "
          f"thickness along Z AND centered (our convention): {ours}/{len(plates)}")
for r in plates[:3]:
    print("  example description:", r["description"][:260].replace("\n", " "))

os.makedirs(cfg["results_dir"], exist_ok=True)
with open(os.path.join(cfg["results_dir"], "cadcoder_shapes.json"), "w") as f:
    json.dump({"n": n, "counts": dict(counts),
               "rows": [{k: v for k, v in r.items() if k != "description"} for r in rows]}, f, indent=2)
print(f"\nSaved {cfg['results_dir']}/cadcoder_shapes.json")
