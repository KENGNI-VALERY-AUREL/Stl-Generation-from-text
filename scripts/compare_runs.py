"""Paired comparison of evaluated runs on the same plates (task J3).

For each metric (valid STL, exact specification) and each run compared with a reference run:
rates, paired difference with a 95% confidence interval (Wald, on the discordant plates) and the
exact McNemar p-value. Only plates where the two runs differ carry information, which makes the
comparison more sensitive than looking at two separate confidence intervals.

Usage (from the repository root):
    python scripts/compare_runs.py --ref dev_baseline_original dev_baseline_example dev_lora_high
    python scripts/compare_runs.py --ref dev_baseline_example dev_lora_high --by-category
"""
import argparse
import json
import math
import sys
from collections import defaultdict

parser = argparse.ArgumentParser()
parser.add_argument("--ref", required=True, help="reference run")
parser.add_argument("runs", nargs="+", help="runs compared with the reference")
parser.add_argument("--by-category", action="store_true", help="also show the plate families")
args = parser.parse_args()


def load(name: str):
    """Per-plate results of a run (by id) and its benchmark hash."""
    with open(f"results/{name}_details.jsonl") as f:
        rows = {r["id"]: r for r in map(json.loads, f)}
    with open(f"results/{name}_summary.json") as f:
        bench = json.load(f)["meta"]["benchmark_sha256"]
    return rows, bench


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


ref_rows, ref_bench = load(args.ref)
for name in args.runs:
    rows, bench = load(name)
    if bench != ref_bench or set(rows) != set(ref_rows):
        sys.exit(f"{name} and {args.ref} were not evaluated on the same benchmark.")
    n = len(rows)
    print(f"\n=== {name} vs reference {args.ref} ({n} plates) ===")
    for metric in ("valid", "exact"):
        ref = {i: bool(ref_rows[i][metric]) for i in ref_rows}
        oth = {i: bool(rows[i][metric]) for i in rows}
        b = sum(oth[i] and not ref[i] for i in ref)      # only the compared run succeeds
        c = sum(ref[i] and not oth[i] for i in ref)      # only the reference succeeds
        diff = (b - c) / n
        se = math.sqrt(max(b + c - (b - c) ** 2 / n, 0)) / n
        label = "valid STL" if metric == "valid" else "exact spec"
        print(f"{label}: reference {sum(ref.values())}/{n} = {sum(ref.values()) / n:.1%} | "
              f"{name} {sum(oth.values())}/{n} = {sum(oth.values()) / n:.1%} | "
              f"difference {diff:+.1%} (95% CI {diff - 1.96 * se:+.1%} to {diff + 1.96 * se:+.1%})")
        print(f"            only {name}: {b} | only reference: {c} | McNemar exact p = {mcnemar_exact(b, c):.4f}")
    if args.by_category:
        print("Exact specification by family (plates / reference / compared / only compared / only reference):")
        cats = defaultdict(list)
        for i, r in rows.items():
            cats[r["category"]].append(i)
        for cat, ids in sorted(cats.items()):
            rs = sum(bool(ref_rows[i]["exact"]) for i in ids)
            os_ = sum(bool(rows[i]["exact"]) for i in ids)
            b = sum(bool(rows[i]["exact"]) and not ref_rows[i]["exact"] for i in ids)
            c = sum(bool(ref_rows[i]["exact"]) and not rows[i]["exact"] for i in ids)
            print(f"  {cat:13s} {len(ids):3d} / {rs:3d} / {os_:3d} / {b:3d} / {c:3d}")
