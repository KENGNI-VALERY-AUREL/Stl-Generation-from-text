"""Evaluate a model on the frozen 50-plate benchmark (tasks F1 and F2).

One attempt per description, same prompt template and decoding settings for every model.
Works for the original Qwen and for a LoRA-tuned model (--adapter).

Outputs:
    results/<name>_details.jsonl   one line per prompt: raw answer, code, stage, checks, times
    results/<name>_summary.json    valid STL rate, exact specification rate, failures, time, memory
    outputs/<name>/                generated code, STL and STEP files (not tracked by Git)

Usage (from the repository root, on a GPU runtime):
    python run_eval.py --name baseline_original
    python run_eval.py --name lora_v1 --adapter adapters/lora_v1
    python run_eval.py --name quick_test --limit 5
    python run_eval.py --name dev_check --benchmark benchmark/dev_200.json   # development set
    python run_eval.py --name baseline_example --example   # original model, prompt with an example
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import torch

from src.checker import check_spec
from src.executor import run_code
from src.metrics import PROPS, summarize
from src.model import generate_one, load_model
from src.prompt import (add_convention, build_messages, build_messages_with_example,
                        extract_code, prompt_fingerprint)
from src.utils import get_device, load_config, set_seed

parser = argparse.ArgumentParser()
parser.add_argument("--name", default="baseline_original", help="run name (output files)")
parser.add_argument("--adapter", default=None, help="path of a LoRA adapter (default: none)")
parser.add_argument("--merge", action="store_true",
                    help="merge the adapter into the model before generating (faster; outputs may differ slightly)")
parser.add_argument("--benchmark", default="benchmark/plates_50.json",
                    help="benchmark file (its .sha256 hash file must sit next to it); "
                         "benchmark/dev_200.json is the development set")
parser.add_argument("--limit", type=int, default=None, help="use only the first N prompts")
parser.add_argument("--workers", type=int, default=4, help="parallel code executions")
parser.add_argument("--example", action="store_true",
                    help="put one example of valid CadQuery code in the prompt (configuration B)")
parser.add_argument("--allow-cpu", action="store_true", help="run without a GPU (very slow)")
args = parser.parse_args()
BENCH = args.benchmark
BENCH_HASH = os.path.splitext(BENCH)[0] + ".sha256"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def library_versions() -> dict:
    """Versions of the libraries that can change the results."""
    from importlib import metadata
    out = {}
    for name in ("torch", "transformers", "cadquery", "peft", "trimesh"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


# The benchmark must be exactly the frozen one
with open(BENCH, "rb") as f:
    bench_hash = sha256_bytes(f.read())
with open(BENCH_HASH) as f:
    if f.read().strip() != bench_hash:
        sys.exit("ERROR: the benchmark was modified after it was frozen.")

cfg = load_config()
set_seed(cfg["seed"])
device = get_device()
if device != "cuda" and not args.allow_cpu:
    sys.exit("No GPU found: switch the Colab runtime to a T4 (or pass --allow-cpu).")

with open(BENCH) as f:
    records = json.load(f)
if args.limit:
    records = records[:args.limit]

prefix = cfg["prompt"]["prefix"]
build = build_messages_with_example if args.example else build_messages
model, tokenizer = load_model(cfg["model"]["name"], device, args.adapter, merge=args.merge)

# Warm-up on a prompt that is not in the benchmark, so GPU initialization is not timed
warm = build_messages("Make a 20 x 20 x 2 mm rectangular plate without holes.", prefix)
generate_one(model, tokenizer, warm, cfg["generation"], device)
if device == "cuda":
    torch.cuda.reset_peak_memory_stats()

# Phase 1: generation, one prompt at a time (clean timings, nothing else running)
rows = []
for i, rec in enumerate(records, 1):
    messages = build(add_convention(rec["prompt"], bool(rec["spec"]["holes"])), prefix)
    gen = generate_one(model, tokenizer, messages, cfg["generation"], device)
    rows.append({"id": rec["id"], "category": rec["category"], "raw": gen["text"],
                 "gen_time_s": gen["gen_time_s"], "n_new_tokens": gen["n_new_tokens"]})
    if i % 10 == 0 or i == len(records):
        print(f"generated {i}/{len(records)}")
peak_mem = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else None


# Phase 2: execution and specification check, in parallel
def execute(pair):
    """Run the generated code, then compare the solid with the specification."""
    row, rec = pair
    code = extract_code(row["raw"])
    res = run_code(code, out_dir=f"outputs/{args.name}", name=rec["id"],
                   timeout_s=cfg["executor"]["timeout_s"])
    row.update(code=code, valid=res["ok"], stage=res["stage"], message=res["message"],
               exec_time_s=res["time_s"], checks={}, exact=False)
    if res["ok"]:
        try:
            chk = check_spec(res["step_path"], rec["spec"], cfg["checker"]["tol_mm"])
            row["checks"] = {p: bool(chk[p]) for p in PROPS}
            row["exact"] = bool(chk["exact"])
            row["measured"] = chk["measured"]
        except Exception as e:  # a checker failure counts as not exact
            row["message"] = f"checker error: {type(e).__name__}: {e}"
    return row


with ThreadPoolExecutor(max_workers=args.workers) as pool:
    rows = list(pool.map(execute, zip(rows, records)))

# Results
summary = summarize(rows)
try:
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
except Exception:
    commit = ""
summary["meta"] = {
    "name": args.name,
    "model": cfg["model"]["name"],
    "adapter": args.adapter,
    "adapter_merged": bool(args.adapter and args.merge),
    "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
    "dtype": "float16" if device == "cuda" else "float32",
    "versions": library_versions(),
    "generation": cfg["generation"],
    "prompt_variant": "with_example" if args.example else "standard",
    "prompt_fingerprint": prompt_fingerprint(prefix, with_example=args.example),
    "benchmark": BENCH,
    "benchmark_sha256": bench_hash,
    "git_commit": commit,
    # Two runs with identical settings must give the same hash (greedy decoding)
    "outputs_hash": sha256_bytes("\n".join(r["raw"] for r in rows).encode())[:16],
    "peak_gpu_mem_gb": peak_mem,
}

os.makedirs(cfg["results_dir"], exist_ok=True)
with open(f"{cfg['results_dir']}/{args.name}_details.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
with open(f"{cfg['results_dir']}/{args.name}_summary.json", "w") as f:
    json.dump(summary, f, indent=2)


def show(label, r):
    lo, hi = r["ci95"]
    print(f"{label}: {r['count']}/{r['n']} = {r['rate']:.1%}  (95% CI {lo:.1%} to {hi:.1%})")


print(f"\n=== {args.name} ===")
show("Valid STL rate     ", summary["valid_stl_rate"])
show("Exact spec rate    ", summary["exact_spec_rate"])
print("Failure stages     :", summary["failure_stages"])
t = summary["generation_time"]
print(f"Generation time    : mean {t['mean_s']:.1f} s | median {t['median_s']:.1f} s | "
      f"{t['tokens_per_s']:.1f} tokens/s")
print("Peak GPU memory    :", None if peak_mem is None else f"{peak_mem:.2f} GB")
print("Outputs hash       :", summary["meta"]["outputs_hash"])
print(f"Saved results/{args.name}_summary.json and results/{args.name}_details.jsonl")