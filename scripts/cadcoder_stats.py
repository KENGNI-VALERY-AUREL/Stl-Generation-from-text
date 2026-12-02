"""Statistics on CAD-Coder: conventions, execution success and scale of target programs.

Usage (from the repository root):
    python scripts/cadcoder_stats.py --n 60
"""
import argparse
import os
import re
import statistics
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets import load_dataset

from src.executor import run_code
from src.utils import load_config, set_seed

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=60, help="programs to execute")
parser.add_argument("--n-text", type=int, default=3000, help="rows for text statistics")
args = parser.parse_args()

cfg = load_config()
set_seed(cfg["seed"])
ds = load_dataset(cfg["data"]["dataset"], split="train")
sample = ds.shuffle(seed=cfg["seed"]).select(range(args.n_text))

# 1) Text statistics (cheap)
roles, prefixes = Counter(), Counter()
final_r = uses_circle = uses_hole = 0
for row in sample:
    msgs = row["messages"]
    roles[tuple(m["role"] for m in msgs)] += 1
    prefixes[msgs[0]["content"].split("\n")[0][:90]] += 1
    code = msgs[-1]["content"]
    final_r += bool(re.search(r"^r\s*=", code, re.M))
    uses_circle += ".circle(" in code
    uses_hole += ".hole(" in code
n = len(sample)
print(f"Roles: {dict(roles)}")
print(f"Instruction prefixes: {prefixes.most_common(3)}")
print(f"Code assigning 'r': {final_r / n:.1%} | uses circle(): {uses_circle / n:.1%} "
      f"| uses hole(): {uses_hole / n:.1%}")

# 2) Execution of target programs with our executor
def work(i):
    code = sample[i]["messages"][-1]["content"]
    return run_code(code, out_dir="outputs/cadcoder", name=f"s{i}", timeout_s=30)

with ThreadPoolExecutor(max_workers=4) as pool:
    results = list(pool.map(work, range(args.n)))

stages = Counter(r["stage"] for r in results)
print(f"\nExecution of {args.n} target programs: {dict(stages)}")
print(f"Success rate: {stages['success'] / args.n:.1%}")
# Show the first failure message of each stage, to diagnose problems
shown = set()
for r in results:
    if not r["ok"] and r["stage"] not in shown:
        shown.add(r["stage"])
        print(f"  first '{r['stage']}' message: {r['message'][:300]}")

# 3) Scale and orientation of the successful solids
boxes = [r["bbox"] for r in results if r["ok"]]
if boxes:
    largest = [max(b) for b in boxes]
    print(f"Largest dimension: min {min(largest):.4g} | median "
          f"{statistics.median(largest):.4g} | max {max(largest):.4g}")
    axis = Counter("XYZ"[b.index(min(b))] for b in boxes)
    print(f"Axis of the smallest dimension (thickness for plates): {dict(axis)}")