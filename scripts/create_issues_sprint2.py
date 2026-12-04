"""Create the Sprint 2 labels, milestone and issues on GitHub (requires GitHub CLI).

Run it from the repository root. Issues whose title already exists are skipped,
so running the script twice does not create duplicates.

Usage:
    python scripts/create_issues_sprint2.py --dry-run   # preview only
    python scripts/create_issues_sprint2.py             # create everything
"""
import json
import subprocess
import sys

DRY_RUN = "--dry-run" in sys.argv
MILESTONE = "Sprint 2"

LABELS = {
    "sprint-2": ("0E8A16", "Sprint 2 task"),
    "H-data": ("FBCA04", "Training data and decisions"),
    "I-training": ("5319E7", "LoRA training"),
    "J-evaluation": ("D93F0B", "Evaluation and comparison"),
    "K-efficiency": ("1D76DB", "Efficiency study"),
    "L-extension": ("C5DEF5", "Optional extension"),
    "M-deliverables": ("006B75", "Deliverables"),
}

# (id, label, title, description, done when, depends on)
TASKS = [
    ("H1", "H-data", "Discuss the B result and the Sprint 2 plan with the professor and the team",
     "One code example lifts the original model from 6% to 84% exact. Decide: training subset size and quality tier, max sequence length, LoRA search budget, extended benchmark yes/no. Rule: the benchmark is never used to tune or to select a checkpoint (validation split only).",
     "The decisions are written in the README.", "-"),
    ("H2", "H-data", "Tag the origin of training rows and exclude fenced targets",
     "Mark each row as train_high, train_middle or other (from the 3 source files) before deduplication; exclude targets containing code fences (the 1,503 cot rows).",
     "Counts per origin and the number of excluded rows are recorded.", "-"),
    ("H3", "H-data", "Build a fast batch executor",
     "One process runs many programs, each with a time limit, instead of one process per program.",
     "1,000 CAD-Coder programs run much faster than with the Sprint 1 executor, and a 100-program check gives the same stages.", "-"),
    ("H4", "H-data", "Filter non-executable targets on the selected subset",
     "About 8% of the targets of a 60-program sample did not give a valid solid.",
     "The execution success rate and the number of kept rows are recorded.", "H2, H3, I2"),
    ("H5", "H-data", "Build the final training and validation files",
     "Chat-template formatting, length filter, fixed validation subset; re-run the leakage check against the benchmark.",
     "Files are written, counts recorded, and no benchmark leakage is found.", "H4, I2"),

    ("I1", "I-training", "Write the LoRA training script",
     "peft, loss on the assistant answer only (src/sft_data.py), fp16 on a T4, gradient checkpointing, checkpoints saved to Google Drive, resume after an interruption.",
     "It runs on 100 examples and resumes correctly after an interruption.", "-"),
    ("I2", "I-training", "Run the pipeline on train_high and measure the throughput",
     "8,103 usable examples (2,048 tokens max). The measured speed decides the size of the final subset.",
     "Tokens per second, peak memory and total time are logged.", "I1"),
    ("I3", "I-training", "Choose the LoRA hyperparameters on the validation loss",
     "Rank, alpha, dropout, learning rate, epochs, within a small budget.",
     "The chosen configuration and the comparison table are saved.", "I2"),
    ("I4", "I-training", "Run the main training",
     "On the final subset, with the chosen hyperparameters.",
     "Training and validation curves are saved and the checkpoint with the lowest validation loss is kept.", "H5, I3"),
    ("I5", "I-training", "Save the adapter and the training settings",
     "Adapter, YAML settings, seed, data counts and commit hash.",
     "They are stored (Drive, with the link in the README) and the adapter reloads correctly.", "I4"),

    ("J1", "J-evaluation", "Evaluate configuration C (LoRA, standard prompt)",
     "python run_eval.py --name lora_standard --adapter <path>",
     "Results are saved.", "I5, L1"),
    ("J2", "J-evaluation", "Evaluate configuration D (LoRA, prompt with the code example)",
     "python run_eval.py --name lora_example --adapter <path> --example",
     "Results are saved.", "I5, L1"),
    ("J3", "J-evaluation", "Write the paired comparison",
     "Exact McNemar test and confidence interval of the difference for A vs C, B vs C and B vs D, from the per-plate results.",
     "P-values and tables are exported.", "J1, J2"),
    ("J4", "J-evaluation", "Analyze the failures",
     "Failures by stage, by property and by family; check whether B copies the example's holes on plates without holes; choose one success and one failure for the presentation, with their STL files.",
     "The analysis note and the two STL examples are in the repository.", "J1, J2"),
    ("J5", "J-evaluation", "Measure the variability across training seeds",
     "Repeat the main training with 2 more seeds if time allows.",
     "Mean and spread of the exact rate over seeds are reported, or the task is documented as infeasible.", "I4"),

    ("K1", "K-efficiency", "Measure time and memory: original vs LoRA",
     "LoRA adapter loaded separately and merged into the model.",
     "Generation time and peak memory are logged for each case.", "I5"),
    ("K2", "K-efficiency", "Evaluate quantized models",
     "8-bit or 4-bit quantization of the original and of the LoRA model, evaluated on the 50 plates.",
     "A table gives quality, memory and time for each variant.", "J1, K1"),
    ("K3", "K-efficiency", "Optional: larger model",
     "Qwen2.5-Coder-3B, baselines A and B only, if the hardware allows.",
     "Results are saved, or the task is documented as infeasible.", "-"),

    ("L1", "L-extension", "Optional: extended benchmark of 200 plates",
     "Generated with another seed and more varied layouts, verified with reference solutions, frozen with a hash, used as a second test set. Must be frozen before any evaluation of the fine-tuned model.",
     "The file, its hash and the verification result are committed.", "-"),

    ("M1", "M-deliverables", "Produce the Sprint 2 results table and figures",
     "A, B, C, D and the efficiency study, with confidence intervals.",
     "Tables and figures are exported.", "J3, K2"),
    ("M2", "M-deliverables", "Draft the method and results sections of the report",
     "ICML format, using the Sprint 1 report as a base.",
     "A draft of both sections exists.", "M1"),
    ("M3", "M-deliverables", "Update the README and the Colab notebook for Sprint 2",
     "Commands to reproduce training, evaluation and the efficiency study.",
     "An outsider can rerun the Sprint 2 results.", "M1"),
]


def run(cmd, check=True):
    """Run a gh command (or only print it in dry-run mode) and return its output."""
    print("->", " ".join(cmd[:6]), "...")
    if DRY_RUN:
        return ""
    result = subprocess.run(cmd, capture_output=True, text=True)
    if check and result.returncode != 0:
        sys.exit(f"Command failed:\n{result.stderr}")
    return result.stdout.strip()


def existing_titles():
    """Return the titles of all issues already in the repository."""
    out = subprocess.run(
        ["gh", "issue", "list", "--state", "all", "--limit", "500", "--json", "title"],
        capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit(f"Cannot list issues:\n{out.stderr}")
    return {i["title"] for i in json.loads(out.stdout)}


def main():
    existing = existing_titles()
    for name, (color, desc) in LABELS.items():
        run(["gh", "label", "create", name, "--color", color, "--description", desc, "--force"])
    # May fail harmlessly if the milestone already exists
    run(["gh", "api", "repos/{owner}/{repo}/milestones", "-f", f"title={MILESTONE}",
         "-f", "description=LoRA fine-tuning, comparison and efficiency"], check=False)

    for tid, label, title, desc, done_when, depends in TASKS:
        full_title = f"[{tid}] {title}"
        if full_title in existing:
            print(f"skip (already exists): {full_title}")
            continue
        body = f"{desc}\n\n**Done when:** {done_when}\n\n**Depends on:** {depends}"
        run(["gh", "issue", "create", "--title", full_title, "--body", body,
             "--label", f"sprint-2,{label}", "--milestone", MILESTONE])
    print("Done.")


if __name__ == "__main__":
    main()
