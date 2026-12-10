import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt


MINIMAL_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = MINIMAL_DIR.parent
RESULTS_DIR = MINIMAL_DIR / "results"

BENCHMARK_PATH = REPO_DIR / "benchmark" / "plates_50.json"

RUNS = {
    "Base Qwen 1.5B — FP16": RESULTS_DIR / "baseline_base_1p5b_eval.jsonl",
    "Base Qwen 1.5B — 4-bit": RESULTS_DIR / "baseline_base_1p5b_4bit_eval.jsonl",
    "LoRA — FP16": RESULTS_DIR / "finetuned_lora_1p5b_eval.jsonl",
    "LoRA — 4-bit": RESULTS_DIR / "finetuned_lora_1p5b_4bit_eval.jsonl",
}

PLOT_PATH = RESULTS_DIR / "accuracy_by_hole_count_4models.png"
CSV_PATH = RESULTS_DIR / "accuracy_by_hole_count_4models.csv"


def read_jsonl(path):
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def wilson_interval(successes, total, z=1.96):
    if total == 0:
        return 0.0, 0.0

    rate = successes / total
    denominator = 1 + z**2 / total
    center = (rate + z**2 / (2 * total)) / denominator
    margin = (
        z * math.sqrt(
            rate * (1 - rate) / total + z**2 / (4 * total**2)
        ) / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


with open(BENCHMARK_PATH, encoding="utf-8") as file:
    benchmark = json.load(file)

hole_counts = sorted({
    len(item["spec"]["holes"])
    for item in benchmark
})

summary = []

for model_name, result_path in RUNS.items():
    results = {row["id"]: row for row in read_jsonl(result_path)}

    for item in benchmark:
        item_id = item["id"]
        if item_id not in results:
            raise ValueError(f"{model_name} is missing result for {item_id}")

        result = results[item_id]
        if "exact_spec" in result:
            exact = bool(result["exact_spec"])
        elif "exact" in result:
            exact = bool(result["exact"])
        else:
            raise KeyError(f"No exact-specification field for {item_id}")

        valid_stl = bool(result.get(
            "valid_stl",
            result.get("stage") == "success",
        ))

        summary.append({
            "model": model_name,
            "id": item_id,
            "hole_count": len(item["spec"]["holes"]),
            "exact_spec": exact,
            "valid_stl": valid_stl,
        })


grouped = []
for model_name in RUNS:
    for hole_count in hole_counts:
        rows = [
            row for row in summary
            if row["model"] == model_name
            and row["hole_count"] == hole_count
        ]
        if not rows:
            continue

        n = len(rows)
        exact_count = sum(row["exact_spec"] for row in rows)
        valid_count = sum(row["valid_stl"] for row in rows)
        ci_low, ci_high = wilson_interval(exact_count, n)

        grouped.append({
            "model": model_name,
            "hole_count": hole_count,
            "n": n,
            "exact_count": exact_count,
            "exact_rate": exact_count / n,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "valid_stl_count": valid_count,
            "valid_stl_rate": valid_count / n,
        })


with open(CSV_PATH, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=grouped[0].keys())
    writer.writeheader()
    writer.writerows(grouped)


fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
axes = axes.flatten()

group_sizes = [
    sum(len(item["spec"]["holes"]) == count for item in benchmark)
    for count in hole_counts
]
tick_labels = [
    f"{count}\n(n={n})"
    for count, n in zip(hole_counts, group_sizes)
]

for ax, model_name in zip(axes, RUNS):
    rows = [row for row in grouped if row["model"] == model_name]
    rows.sort(key=lambda row: row["hole_count"])

    xs = [row["hole_count"] for row in rows]
    ys = [row["exact_rate"] for row in rows]
    lower_errors = [
        max(0.0, row["exact_rate"] - row["ci_low"])
        for row in rows
    ]
    upper_errors = [
        max(0.0, row["ci_high"] - row["exact_rate"])
        for row in rows
    ]

    ax.errorbar(
        xs,
        ys,
        yerr=[lower_errors, upper_errors],
        fmt="o-",
        capsize=4,
        linewidth=2,
        markersize=6,
    )
    ax.set_title(model_name)
    ax.set_xticks(hole_counts)
    ax.set_xticklabels(tick_labels)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Number of through-holes")
    ax.set_ylabel("Exact-specification accuracy")
    ax.grid(True, alpha=0.3)

fig.suptitle("Exact accuracy by plate complexity (95% Wilson intervals)")
fig.tight_layout()
fig.savefig(PLOT_PATH, dpi=200, bbox_inches="tight")

print(f"Saved plot: {PLOT_PATH}")
print(f"Saved grouped results: {CSV_PATH}")
print("\nGrouped results:")
for row in grouped:
    print(
        f"{row['model']:24s} holes={row['hole_count']} "
        f"n={row['n']:2d} exact={row['exact_rate']:.1%} "
        f"valid STL={row['valid_stl_rate']:.1%}"
    )