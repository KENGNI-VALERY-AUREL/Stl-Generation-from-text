"""Which CadQuery operations do the CAD-Coder target programs use? (text statistics only)

Counts, over the cleaned training file, the share of programs that use each operation, and
groups programs into broad shape families. No code is executed, so it runs anywhere in a
few seconds.

Usage (from the repository root, after scripts/data_audit.py has written the file):
    python scripts/cadcoder_ops.py
    python scripts/cadcoder_ops.py --path data/train_clean.jsonl --top 25
"""
import argparse
import json
import re
from collections import Counter

parser = argparse.ArgumentParser()
parser.add_argument("--path", default="data/train_clean.jsonl")
parser.add_argument("--top", type=int, default=25, help="number of operations to list")
args = parser.parse_args()

METHOD = re.compile(r"\.([A-Za-z_][A-Za-z0-9_]*)\s*\(")
# Methods that are not shape operations (syntax helpers of the generated programs)
IGNORED = {"Workplane", "append", "format", "join", "items", "keys", "values", "get", "sqrt", "radians",
           "degrees", "cos", "sin", "tan", "atan2", "pi", "print", "split", "strip"}

# Broad families, defined from the operations a program uses (a program can be in several)
FAMILIES = {
    "uses circle (cylinders, discs, round holes)": {"circle"},
    "uses rectangle or box": {"rect", "box"},
    "straight-line sketch (lineTo / polyline)": {"lineTo", "polyline", "line"},
    "uses arcs or splines": {"threePointArc", "radiusArc", "tangentArc", "spline", "ellipse",
                             "ellipseArc", "sagittaArc"},
    "revolved solid": {"revolve"},
    "loft or sweep": {"loft", "sweep"},
    "fillet or chamfer": {"fillet", "chamfer"},
    "boolean cut or union": {"cut", "cutBlind", "cutThruAll", "union", "intersect"},
    "sphere": {"sphere"},
    "polygon (hexagon, ...)": {"polygon"},
    "shell (hollow part)": {"shell"},
}

per_op, per_family, n = Counter(), Counter(), 0
extrusions = Counter()
with open(args.path, encoding="utf-8") as f:
    for line in f:
        code = json.loads(line)["messages"][1]["content"]
        ops = {m for m in METHOD.findall(code)} - IGNORED
        n += 1
        per_op.update(ops)
        for family, names in FAMILIES.items():
            if ops & names:
                per_family[family] += 1
        extrusions[min(len(re.findall(r"\.extrude\s*\(", code)), 5)] += 1

print(f"{n} programs\n")
print("Most frequent operations (share of programs):")
for op, c in per_op.most_common(args.top):
    print(f"  {op:16s} {c:7d}  {c / n:6.1%}")
print("\nBroad families (a program can belong to several):")
for family in FAMILIES:
    print(f"  {family:46s} {per_family[family] / n:6.1%}")
print("\nNumber of extrude calls per program (5 = five or more):")
for k in sorted(extrusions):
    print(f"  {k}: {extrusions[k] / n:6.1%}")
