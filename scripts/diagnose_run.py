"""Why do the valid STL files of a run miss the specification? (failure analysis, task J4)

For the valid files of a run, compares the measured solid with the requested plate:
dimensions (correct, scaled, axes swapped, other) and holes (missing, extra, wrong).

Usage (from the repository root):
    python scripts/diagnose_run.py dev_lora_high
    python scripts/diagnose_run.py dev_baseline_example --show-code 2
    python scripts/diagnose_run.py dev_lora_high --benchmark benchmark/dev_200.json
"""
import argparse
import json
import statistics
from collections import Counter, defaultdict

parser = argparse.ArgumentParser()
parser.add_argument("run")
parser.add_argument("--benchmark", default="benchmark/dev_200.json")
parser.add_argument("--tol", type=float, default=0.1, help="dimension tolerance in mm")
parser.add_argument("--show-code", type=int, default=0, help="print the code of N non-exact files")
args = parser.parse_args()

with open(args.benchmark) as f:
    bench = {r["id"]: r for r in json.load(f)}
with open(f"results/{args.run}_details.jsonl") as f:
    rows = [json.loads(line) for line in f]
valid = [r for r in rows if r["valid"] and r.get("measured")]
wrong = [r for r in valid if not r["exact"]]
print(f"{args.run}: {len(rows)} plates | valid {len(valid)} | exact {sum(r['exact'] for r in rows)} "
      f"| valid but not exact {len(wrong)}")


def dimensions(r):
    """Compare the measured length, width and thickness with the request."""
    s, m = bench[r["id"]]["spec"], r["measured"]
    want = [s["length"], s["width"], s["thickness"]]
    got = [m["length"], m["width"], m["thickness"]]
    if all(abs(a - b) <= args.tol for a, b in zip(got, want)):
        return "correct", None
    ratios = [a / b for a, b in zip(got, want)]
    if max(ratios) / min(ratios) < 1.02:
        return "uniformly scaled", statistics.median(ratios)
    if all(abs(a - b) <= 0.01 * max(want) for a, b in zip(sorted(got), sorted(want))):
        return "right sizes, wrong axes", None
    return "other", None


dims, scales = Counter(), []
for r in valid:
    kind, ratio = dimensions(r)
    dims[kind] += 1
    if ratio is not None:
        scales.append(ratio)
print("\nDimensions of the valid files (length, width, thickness):")
for kind in ("correct", "uniformly scaled", "right sizes, wrong axes", "other"):
    print(f"  {kind:26s} {dims[kind]:4d}")
if scales:
    print(f"  median scale factor of the scaled files: {statistics.median(scales):.4g}")

print("\nHoles found minus holes requested (per plate family, valid files only):")
by_cat = defaultdict(Counter)
for r in valid:
    delta = len(r["measured"]["holes"]) - len(bench[r["id"]]["spec"]["holes"])
    by_cat[r["category"]][delta] += 1
for cat in sorted(by_cat):
    print(f"  {cat:13s} {dict(sorted(by_cat[cat].items()))}")

same = [r for r in valid if bench[r["id"]]["spec"]["holes"]
        and len(r["measured"]["holes"]) == len(bench[r["id"]]["spec"]["holes"])]
print(f"\nValid files with the right number of holes (> 0): {len(same)}")
for prop in ("diameter_ok", "position_ok", "through_ok"):
    print(f"  {prop:12s} {sum(bool(r['checks'].get(prop)) for r in same)}/{len(same)}")

print("\nExamples of valid files that miss the specification (requested vs measured):")
for r in wrong[:4]:
    s, m = bench[r["id"]]["spec"], r["measured"]
    print(f"  {r['id']} [{r['category']}] requested {s['length']}x{s['width']}x{s['thickness']}, "
          f"{len(s['holes'])} hole(s) | measured {m['length']:.4g}x{m['width']:.4g}x{m['thickness']:.4g}, "
          f"{len(m['holes'])} hole(s)")
for r in wrong[:args.show_code]:
    print(f"\n--- code of {r['id']} ---\n" + "\n".join(r["code"].splitlines()[:30]))
