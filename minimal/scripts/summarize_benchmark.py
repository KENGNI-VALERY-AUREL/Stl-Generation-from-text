"""Build the overall four-variant benchmark table from saved JSONL files."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

RUNS = {
    "Base FP16": ("baseline_base_1p5b_memory.jsonl", "baseline_base_1p5b_memory_eval.jsonl"),
    "Base 4-bit": ("baseline_base_1p5b_4bit.jsonl", "baseline_base_1p5b_4bit_eval.jsonl"),
    "LoRA FP16": ("finetuned_lora_1p5b.jsonl", "finetuned_lora_1p5b_eval.jsonl"),
    "LoRA 4-bit": ("finetuned_lora_1p5b_4bit.jsonl", "finetuned_lora_1p5b_4bit_eval.jsonl"),
}
EXACT_KEYS = ("exact", "exact_spec", "exact_specification", "exact_match",
              "specification_match", "matches_specification")
VALID_KEYS = ("valid", "valid_stl", "stl_valid", "valid_solid")


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return {row["id"]: row for row in map(json.loads, stream)}


def as_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "1", "success", "exact"}
    raise ValueError(f"Cannot interpret {value!r} as a boolean")


def flag(row, keys, label, path):
    for key in keys:
        if key in row:
            return as_bool(row[key])
    raise KeyError(f"No {label} field found in {path}; available fields: {sorted(row)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("minimal/results"))
    args = parser.parse_args()
    records = []

    for variant, (generation_name, evaluation_name) in RUNS.items():
        generation_path = args.results_dir / generation_name
        evaluation_path = args.results_dir / evaluation_name
        generation = read_jsonl(generation_path)
        evaluation = read_jsonl(evaluation_path)
        if generation.keys() != evaluation.keys():
            raise ValueError(f"Mismatched prompt IDs for {variant}")

        exact = sum(flag(row, EXACT_KEYS, "exact-specification", evaluation_path)
                    for row in evaluation.values())
        valid = sum(flag(row, VALID_KEYS, "valid-STL", evaluation_path)
                    for row in evaluation.values())
        times = [float(row["generation_time_seconds"]) for row in generation.values()]
        memories = [float(row["peak_gpu_memory_gb"]) for row in generation.values()
                    if row.get("peak_gpu_memory_gb") is not None]
        if not times or not memories:
            raise ValueError(f"Missing timing or GPU-memory values for {variant}")

        records.append({
            "variant": variant,
            "prompts": len(generation),
            "valid_stl": f"{valid}/{len(generation)}",
            "exact_specifications": f"{exact}/{len(generation)}",
            "mean_seconds": round(mean(times), 2),
            "median_seconds": round(median(times), 2),
            "peak_memory_gb": round(max(memories), 3),
        })

    csv_path = args.results_dir / "overall_benchmark_summary.csv"
    md_path = args.results_dir / "overall_benchmark_summary.md"
    fields = list(records[0])
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

    headers = ["Variant", "Prompts", "Valid STL", "Exact specs", "Mean (s)",
               "Median (s)", "Peak memory (GB)"]
    keys = fields
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    lines.extend("| " + " | ".join(str(row[key]) for key in keys) + " |"
                 for row in records)
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Saved {csv_path}")
    print(f"Saved {md_path}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
