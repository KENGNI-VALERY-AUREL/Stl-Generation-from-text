"""Comparison table, figure and failure analysis for one or several evaluated runs (task F4).

Reads results/<run>_summary.json and results/<run>_details.jsonl written by run_eval.py.

Usage (from the repository root):
    python scripts/make_report.py baseline_original
    python scripts/make_report.py baseline_original baseline_example lora_v1 --out comparison
"""
import argparse
import csv
import json
import os
import re
import sys
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.metrics import PROPS

parser = argparse.ArgumentParser()
parser.add_argument("runs", nargs="+", help="run names (as passed to run_eval.py --name)")
parser.add_argument("--out", default=None, help="output prefix (default: first run name)")
args = parser.parse_args()
out = args.out or args.runs[0]
R = "results"

summaries, details = {}, {}
for run in args.runs:
    with open(f"{R}/{run}_summary.json") as f:
        summaries[run] = json.load(f)
    with open(f"{R}/{run}_details.jsonl") as f:
        details[run] = [json.loads(line) for line in f]


def pct(r):
    lo, hi = r["ci95"]
    return f"{r['count']}/{r['n']} = {r['rate']:.0%} ({lo:.0%}-{hi:.0%})"


# ------------------------------------------------------------------ table
header = ["run", "valid STL rate", "exact spec rate", "failures by stage",
          "gen time (s)", "tokens/s", "peak GPU (GB)"]
rows = []
for run, s in summaries.items():
    t = s["generation_time"]
    mem = s["meta"]["peak_gpu_mem_gb"]
    rows.append([run, pct(s["valid_stl_rate"]), pct(s["exact_spec_rate"]),
                 ", ".join(f"{k}: {v}" for k, v in s["failure_stages"].items()) or "none",
                 f"{t['mean_s']:.1f}", f"{t['tokens_per_s']:.1f}",
                 "-" if mem is None else f"{mem:.2f}"])
with open(f"{R}/{out}_table.csv", "w", newline="") as f:
    csv.writer(f).writerows([header] + rows)
with open(f"{R}/{out}_table.md", "w") as f:
    f.write("| " + " | ".join(header) + " |\n" + "|---" * len(header) + "|\n")
    for r in rows:
        f.write("| " + " | ".join(r) + " |\n")

# ------------------------------------------------------------------ figure
names = list(summaries)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

ax = axes[0]
width = 0.38
for i, (key, label, color) in enumerate([("valid_stl_rate", "Valid STL", "tab:blue"),
                                         ("exact_spec_rate", "Exact specification", "tab:green")]):
    rates = [summaries[n][key]["rate"] * 100 for n in names]
    err = [[summaries[n][key]["rate"] * 100 - summaries[n][key]["ci95"][0] * 100 for n in names],
           [summaries[n][key]["ci95"][1] * 100 - summaries[n][key]["rate"] * 100 for n in names]]
    xs = [j + (i - 0.5) * width for j in range(len(names))]
    ax.bar(xs, rates, width, yerr=err, capsize=4, label=label, color=color)
    for x, r, hi in zip(xs, rates, err[1]):
        ax.text(x, r + hi + 1.5, f"{r:.0f}%", ha="center", fontsize=9)  # above the error bar
ax.set_xticks(range(len(names)))
ax.set_xticklabels(names, rotation=15)
ax.set_ylabel("Rate over all prompts (%)")
ax.set_ylim(0, 105)
ax.set_title("Pass rates (error bars: 95% confidence interval)")
ax.legend()
ax.grid(axis="y", alpha=0.3)

ax = axes[1]
segments = [("exact", "tab:green"), ("valid, wrong spec", "tab:orange"),
            ("syntax_error", "tab:red"), ("runtime_error", "tab:purple"),
            ("other failure", "tab:gray")]
bottoms = [0] * len(names)
for seg, color in segments:
    vals = []
    for n in names:
        rs = details[n]
        if seg == "exact":
            vals.append(sum(r["exact"] for r in rs))
        elif seg == "valid, wrong spec":
            vals.append(sum(r["valid"] and not r["exact"] for r in rs))
        elif seg == "other failure":
            vals.append(sum((not r["valid"]) and r["stage"] not in ("syntax_error", "runtime_error")
                            for r in rs))
        else:
            vals.append(sum((not r["valid"]) and r["stage"] == seg for r in rs))
    ax.bar(range(len(names)), vals, bottom=bottoms, label=seg, color=color)
    bottoms = [b + v for b, v in zip(bottoms, vals)]
ax.set_xticks(range(len(names)))
ax.set_xticklabels(names, rotation=15)
ax.set_ylabel("Number of prompts")
ax.set_title("Outcome of each prompt")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(f"{R}/{out}_plot.png", dpi=150)

# ------------------------------------------------------------------ failure analysis (console)
def normalize(msg: str) -> str:
    """First line of an error message with numbers masked, to group similar errors."""
    return re.sub(r"\d+(\.\d+)?", "N", msg.strip().splitlines()[0] if msg.strip() else "")[:110]


for run, s in summaries.items():
    print(f"\n===== {run} =====")
    print("Valid STL :", pct(s["valid_stl_rate"]))
    print("Exact spec:", pct(s["exact_spec_rate"]))
    print("\nMost frequent errors:")
    errors = Counter((r["stage"], normalize(r["message"])) for r in details[run] if not r["valid"])
    for (stage, msg), c in errors.most_common(6):
        print(f"  {c:2d} x [{stage}] {msg}")
    if s["property_pass_rate_among_valid"]:
        n_valid = s["valid_stl_rate"]["count"]
        print(f"\nAmong the {n_valid} valid STL, properties that pass:")
        for p in PROPS:
            r = s["property_pass_rate_among_valid"][p]
            print(f"  {p:14s} {r['count']}/{r['n']}")
    print("\nBy category (valid / exact / total):")
    for c, v in s["per_category"].items():
        print(f"  {c:13s} {v['valid']:2d} / {v['exact']:2d} / {v['n']}")

print(f"\nSaved {R}/{out}_table.md, {R}/{out}_table.csv and {R}/{out}_plot.png")