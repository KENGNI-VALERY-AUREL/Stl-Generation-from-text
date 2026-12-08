"""Describe the training subset: shape families, holes per plate, thickness axis (CPU only).

Re-runs the programs of data/train_subset.jsonl through the batch executor and the shape
classifier (about 10 minutes for 10,000 programs), then prints and saves the composition.
Useful for the report: it shows what the model will actually see during training.

Usage (from the repository root, on a CPU runtime):
    python scripts/subset_stats.py
"""
import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.batch_executor import BatchExecutor
from src.metrics import wilson


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", default="data/train_subset.jsonl")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=20)
    parser.add_argument("--task", default="src.select_task:run_program", help=argparse.SUPPRESS)  # for tests
    args = parser.parse_args()

    with open(args.path, encoding="utf-8") as f:
        codes = [json.loads(line)["messages"][1]["content"] for line in f]
    pool = BatchExecutor(args.task, workers=args.workers, timeout_s=args.timeout)
    results = []
    try:
        for start in range(0, len(codes), 500):
            out = pool.map(codes[start:start + 500])
            results += [p if s == "ok" else {"stage": s} for s, p in out]
            print(f"{len(results)}/{len(codes)} classified")
    finally:
        pool.close()

    n = len(codes)
    ok = [r for r in results if r.get("stage") == "success"]
    cats = Counter(r.get("category", r.get("stage")) for r in results)
    plates = [r for r in ok if r["category"] == "plate"]
    stats = {
        "programs": n,
        "categories": dict(cats),
        "plates": len(plates),
        "plates_by_holes": dict(sorted(Counter(r["n_holes"] for r in plates).items())),
        "plates_by_thickness_axis": dict(Counter(r["thickness_axis"] for r in plates)),
        "programs_with_print": sum("print(" in c for c in codes),
    }
    print("\nComposition of the subset:")
    for cat, c in cats.most_common():
        lo, hi = wilson(c, n)
        print(f"  {cat:18s} {c:6d}  {c / n:6.1%}")
    print(f"Plates: {len(plates)} | holes per plate: {stats['plates_by_holes']} | "
          f"thickness axis: {stats['plates_by_thickness_axis']}")
    print(f"Programs that call print(): {stats['programs_with_print']}")
    os.makedirs("results", exist_ok=True)
    with open("results/subset_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print("Saved results/subset_stats.json")


if __name__ == "__main__":
    main()