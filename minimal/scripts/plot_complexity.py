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
    "Base Qwen 1.5B": RESULTS_DIR / "baseline_base_1p5b_eval.jsonl",
    "LoRA FP16": RESULTS_DIR / "finetuned_lora_1p5b_eval.jsonl",
    "LoRA 4-bit": RESULTS_DIR / "finetuned_lora_1p5b_4bit_eval.jsonl",
}

PLOT_PATH = RESULTS_DIR / "accuracy_by_hole_count.png"
CSV_PATH = RESULTS_DIR / "accuracy_by_hole_count.csv"


def read_jsonl(path):
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def wilson_interval(successes, total, z=1.96):
    """95% Wilson confidence interval for a proportion."""
    if total == 0:
        return 0.0, 0.0

    p = successes / total
    denominator = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denominator
    margin = (
        z
        * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2))
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


with open(BENCHMARK_PATH, encoding="utf-8") as file:
    benchmark = json.load(file)

benchmark_by_id = {item["id"]: item for item in benchmark}
hole_counts = sorted({
    len(item["spec"]["holes"])
    for item in benchmark
})

all_rows = []
for model_name, result_path in RUNS.items():
    results = {row["id"]: row for row in read_jsonl(result_path)}

    missing = set(benchmark_by_id) - set(results)
    if missing:
        raise ValueError(f"{model_name} is missing benchmark results: {sorted(missing)}")

    for item_id, item in benchmark_by_id.items():
        result = results[item_id]

        if "exact_spec" in result:
            exact = bool(result["exact_spec"])
        elif "exact" in result:
            exact = bool(result["exact"])
        else:
            raise KeyError(f"No exact-specification field found for {item_id}")

        valid_stl = bool(result.get("valid_stl", result.get("stage") == "success"))

        all_rows.append({
            "model": model_name,
            "id": item_id,
            "hole_count": len(item["spec"]["holes"]),
            "valid_stl": valid_stl,
            "exact_spec": exact,
        })


summary = []
for model_name in RUNS:
    for hole_count in hole_counts:
        group = [
            row for row in all_rows
            if row["model"] == model_name and row["hole_count"] == hole_count
        ]
        total = len(group)
        if total == 0:
            continue

        valid_count = sum(row["valid_stl"] for row in group)
        exact_count = sum(row["exact_spec"] for row in group)
        valid_low, valid_high = wilson_interval(valid_count, total)
        exact_low, exact_high = wilson_interval(exact_count, total)

        summary.append({
            "model": model_name,
            "hole_count": hole_count,
            "n": total,
            "valid_stl_rate": valid_count / total,
            "valid_ci_low": valid_low,
            "valid_ci_high": valid_high,
            "exact_spec_rate": exact_count / total,
            "exact_ci_low": exact_low,
            "exact_ci_high": exact_high,
        })


with open(CSV_PATH, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=summary[0].keys())
    writer.writeheader()
    writer.writerows(summary)


fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

for ax, metric, low_key, high_key, title in [
    (axes[0], "exact_spec_rate", "exact_ci_low", "exact_ci_high",
     "Exact specification accuracy"),
    (axes[1], "valid_stl_rate", "valid_ci_low", "valid_ci_high",
     "Valid STL rate"),
]:
    for model_name in RUNS:
        model_rows = [
            row for row in summary
            if row["model"] == model_name
        ]
        model_rows.sort(key=lambda row: row["hole_count"])

        xs = [row["hole_count"] for row in model_rows]
        ys = [row[metric] for row in model_rows]
        lower_errors = [
            max(0.0, y - row[low_key])
            for y, row in zip(ys, model_rows)
        ]
        upper_errors = [
            max(0.0, row[high_key] - y)
            for y, row in zip(ys, model_rows)
        ]

        ax.errorbar(
            xs,
            ys,
            yerr=[lower_errors, upper_errors],
            marker="o",
            capsize=3,
            linewidth=2,
            label=model_name,
        )

    ax.set_title(title)
    ax.set_xlabel("Number of through-holes")
    ax.set_xticks(hole_counts)
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel("Accuracy / rate")
    ax.grid(True, alpha=0.3)
    ax.legend()

# Include the number of prompts in each hole-count group in the figure.
group_sizes = [
    sum(len(item["spec"]["holes"]) == count for item in benchmark)
    for count in hole_counts
]
axes[0].set_xticklabels([
    f"{count}\n(n={size})"
    for count, size in zip(hole_counts, group_sizes)
])
axes[1].set_xticklabels([
    f"{count}\n(n={size})"
    for count, size in zip(hole_counts, group_sizes)
])

fig.suptitle("Plate benchmark performance by task complexity")
fig.tight_layout()
fig.savefig(PLOT_PATH, dpi=200, bbox_inches="tight")

print(f"Saved plot: {PLOT_PATH}")
print(f"Saved grouped results: {CSV_PATH}")
print("\nGrouped results:")
for row in summary:
    print(
        f"{row['model']:16s} holes={row['hole_count']} "
        f"n={row['n']:2d} exact={row['exact_spec_rate']:.1%} "
        f"valid={row['valid_stl_rate']:.1%}"
    )