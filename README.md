# Text-to-CAD: Plate Generation

This project turns a natural-language plate description into CadQuery Python code, validates and executes the code in an isolated worker, exports an STL, and compares the resulting geometry with the requested dimensions and through-holes. It uses Qwen2.5-Coder-1.5B-Instruct, with a LoRA adapter for task-specific generation.

## Reported experiment

The results in the report use a **synthetic plate dataset**: 500 training examples and 100 validation examples. The held-out test set is `benchmark/plates_50.json` (50 prompts). The reported comparison includes the base model and the LoRA-adapted model, each evaluated in FP16 and 4-bit NF4. The separate CAD-Coder high-quality-subset training run is not part of these results; its adapter was not evaluated on this benchmark. Its logged run summary and training log are available in the repository's `results/` directory: [`lora_high_train_summary.json`](https://github.com/KENGNI-VALERY-AUREL/Stl-Generation-from-text/blob/main/results/lora_high_train_summary.json) and [`lora_high_train_log.csv`](https://github.com/KENGNI-VALERY-AUREL/Stl-Generation-from-text/blob/main/results/lora_high_train_log.csv). These files document training only, not benchmark performance.

| Variant | Exact specifications | Mean latency | Median latency | Peak allocated GPU memory |
|---|---:|---:|---:|---:|
| Base Qwen 1.5B, FP16 | 43/50 (86%) | 2.15 s | 2.20 s | 2.938 GB |
| Base Qwen 1.5B, 4-bit | 41/50 (82%) | 6.52 s | 6.79 s | 1.144 GB |
| LoRA, FP16 | 50/50 (100%) | 2.51 s | 2.58 s | 2.942 GB |
| LoRA, 4-bit | 50/50 (100%) | 3.90 s | 4.00 s | 1.148 GB |

For these runs, valid-STL and exact-specification counts were identical. Four-bit quantization reduced peak allocated memory by about 61%, but increased latency on this setup; it is a memory optimization here, not a speedup. The results apply to this 50-prompt plate benchmark and do not establish performance on other CAD tasks.

## Repository layout

- `minimal/configs/experiment.yaml` — model, prompt, and generation settings.
- `minimal/scripts/make_plate_sft.py` — generates the synthetic training and validation splits.
- `minimal/scripts/train_lora.py` — trains the LoRA adapter.
- `minimal/scripts/run_benchmark.py` — FP16 benchmark generation; model/adapter and output path are configured in the script.
- `minimal/scripts/run_benchmark_base_4bit.py` — base-model 4-bit generation.
- `minimal/scripts/run_benchmark_4bit.py` — LoRA 4-bit generation.
- `minimal/scripts/evaluate_benchmark.py` and `minimal/scripts/evaluate_base_4bit.py` — execute generated CadQuery and assess STL validity and geometry.
- `minimal/scripts/plot_complexity.py` — groups benchmark results by through-hole count and creates the plot and CSV.
- `minimal/scripts/summarize_benchmark.py` — combines the four saved evaluation JSONL files and generation timing/memory records into an overall Markdown and CSV table.
- `minimal/data/` — generated local data files (created by the data script).
- `minimal/adapters/qwen_plate_lora/` — trained LoRA adapter.
- `minimal/results/` — saved generations, evaluation records, summaries, and figures for the plate experiments.
- `benchmark/plates_50.json` — fixed 50-prompt benchmark, with each prompt paired with its target specification. The benchmark records are stored directly in this JSON file and were used as the fixed held-out test set; the SFT data-generation script does not create or modify this benchmark. No separate builder script for `plates_50.json` is included in this minimal workflow.
- `results/` — team-level experiment records, including the separate CAD-Coder training summary and log. These are distinct from `minimal/results/`.

## Environment

The experiments were run on Windows with Python 3.12.10 and an NVIDIA GeForce RTX 5050 Laptop GPU (8 GB reported GPU memory). The generation and training environment used PyTorch 2.11.0+cu128, Transformers 5.25.1, PEFT 0.22.0, Accelerate 1.16.0, and bitsandbytes 0.50.2 for 4-bit runs. CadQuery evaluation used CadQuery 2.8.0 in a separate Python environment. Dependency snapshots are provided in `minimal/requirements-gpu.txt` and `minimal/requirements-cadquery.txt`.

Install the GPU packages in a CUDA 12.8 environment:

```powershell
python -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
python -m pip install transformers==5.25.1 peft==0.22.0 accelerate==1.16.0 bitsandbytes==0.50.2 pyyaml datasets
```

On the reported Windows setup, set `USE_HUB_KERNELS=0` before training because the Hub-kernel path tried to load a Triton kernel that was unavailable:

```powershell
$env:USE_HUB_KERNELS = "0"
## Reproduction commands

Run these from the repository root. The evaluator commands pass input, output, and STL paths explicitly, so each variant has separate files and cannot overwrite another evaluation. The generation runners still have their model/adapter and output settings in the script; the commands below assume those settings match the named generation files.

```powershell
# Generate the synthetic training and validation data
python .\minimal\scripts\make_plate_sft.py

# Train LoRA
$env:USE_HUB_KERNELS = "0"
python .\minimal\scripts\train_lora.py

# Base FP16: configure base model, no adapter, and baseline_base_1p5b_memory.jsonl
python .\minimal\scripts\run_benchmark.py

# LoRA FP16: configure the LoRA adapter and finetuned_lora_1p5b.jsonl
python .\minimal\scripts\run_benchmark.py

# Base 4-bit
python .\minimal\scripts\run_benchmark_base_4bit.py

# LoRA 4-bit
python .\minimal\scripts\run_benchmark_4bit.py

# Evaluate Base FP16
python .\minimal\scripts\evaluate_benchmark.py `
  --input .\minimal\results\baseline_base_1p5b_memory.jsonl `
  --output .\minimal\results\baseline_base_1p5b_memory_eval.jsonl `
  --stl-dir .\minimal\results\stl\base_fp16

# Evaluate Base 4-bit
python .\minimal\scripts\evaluate_base_4bit.py `
  --input .\minimal\results\baseline_base_1p5b_4bit.jsonl `
  --output .\minimal\results\baseline_base_1p5b_4bit_eval.jsonl `
  --stl-dir .\minimal\results\stl\base_4bit

# Evaluate LoRA FP16
python .\minimal\scripts\evaluate_benchmark.py `
  --input .\minimal\results\finetuned_lora_1p5b.jsonl `
  --output .\minimal\results\finetuned_lora_1p5b_eval.jsonl `
  --stl-dir .\minimal\results\stl\lora_fp16

# Evaluate LoRA 4-bit
python .\minimal\scripts\evaluate_benchmark.py `
  --input .\minimal\results\finetuned_lora_1p5b_4bit.jsonl `
  --output .\minimal\results\finetuned_lora_1p5b_4bit_eval.jsonl `
  --stl-dir .\minimal\results\stl\lora_4bit

# Rebuild overall and per-hole-count summaries
python .\minimal\scripts\summarize_benchmark.py --results-dir .\minimal\results
python .\minimal\scripts\plot_complexity.py
```

The geometry evaluator used `benchmark/plates_50.json`, a 0.1 mm tolerance, and a 30-second worker timeout. Generation used greedy decoding and a maximum of 512 new tokens. The 50-prompt benchmark contains 0-, 1-, 2-, 3-, 4-, and 6-hole plates.

### Evaluator-to-output mapping

Both evaluator scripts use the same geometry checks. `evaluate_base_4bit.py` is retained as a separate entry point for the Base 4-bit run, while `evaluate_benchmark.py` handles the other three variants. The separate script was originally created with Base 4-bit-specific defaults; the evaluation criteria are the same. Both scripts now accept `--input`, `--output`, `--stl-dir`, and optional `--prompts` arguments, so path constants can be overridden for each run.

| Variant | Generation input | Evaluation output | Evaluator | STL directory |
|---|---|---|---|---|
| Base FP16 | `baseline_base_1p5b_memory.jsonl` | `baseline_base_1p5b_memory_eval.jsonl` | `evaluate_benchmark.py` | `minimal/results/stl/base_fp16/` |
| Base 4-bit | `baseline_base_1p5b_4bit.jsonl` | `baseline_base_1p5b_4bit_eval.jsonl` | `evaluate_base_4bit.py` | `minimal/results/stl/base_4bit/` |
| LoRA FP16 | `finetuned_lora_1p5b.jsonl` | `finetuned_lora_1p5b_eval.jsonl` | `evaluate_benchmark.py` | `minimal/results/stl/lora_fp16/` |
| LoRA 4-bit | `finetuned_lora_1p5b_4bit.jsonl` | `finetuned_lora_1p5b_4bit_eval.jsonl` | `evaluate_benchmark.py` | `minimal/results/stl/lora_4bit/` |

`summarize_benchmark.py` reads the four generation/evaluation file pairs above. It writes `overall_benchmark_summary.md` and `overall_benchmark_summary.csv` with valid-STL count, exact-specification count, mean and median generation time, and peak GPU memory. Table 1 reports the median and mean from this generated summary.

## Limitations

- The reported test set has 50 prompts and covers rectangular plates with through-holes.
- Training and test prompts use similar plate structures and code templates, despite disjoint normalized specifications.
- Each prompt used one greedy generation; the experiment does not estimate variability across sampling runs or random seeds.
- No separate paraphrased or more geometrically complex benchmark was evaluated.
- Four-bit NF4 reduced memory but increased generation latency in the measured setup.
- The separate CAD-Coder adapter was not evaluated on the fixed benchmark and is excluded from the results table.

## Team contributions

- **Farah Bouzrara:** Prepared the synthetic plate training and validation splits, checked specification overlap with the held-out benchmark, trained the LoRA adapter, ran the four benchmark variants, collected latency and GPU-memory measurements, and analyzed performance by hole count.
- **Youssef:** Add a short description of the work actually completed by Youssef.
- **Valery:** Add a short description of the work actually completed by Valery.

Replace the two contribution prompts with statements confirmed by those team members before submission.
