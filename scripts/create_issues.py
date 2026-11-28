"""Create the Sprint 1 labels, milestone and issues on GitHub (requires GitHub CLI).

Run it from the repository root. Issues whose title already exists are skipped,
so running the script twice does not create duplicates.

Usage:
    python scripts/create_issues.py --dry-run   # preview only
    python scripts/create_issues.py             # create everything
"""
import json
import subprocess
import sys

DRY_RUN = "--dry-run" in sys.argv
MILESTONE = "Sprint 1"
# Tasks already completed: their issues are created and then closed
DONE = {"A1"}

LABELS = {
    "sprint-1": ("0E8A16", "Sprint 1 task"),
    "A-setup": ("1D76DB", "Setup and organization"),
    "B-pipeline": ("5319E7", "Execution and validation pipeline"),
    "C-model": ("FBCA04", "Model and prompting"),
    "D-benchmark": ("D93F0B", "Benchmark"),
    "E-dataset": ("0052CC", "CAD-Coder dataset"),
    "F-baseline": ("B60205", "Baseline"),
    "G-deliverables": ("006B75", "Deliverables"),
}

# (id, label, title, description, done when, depends on)
TASKS = [
    ("A1", "A-setup", "Create the repository and structure",
     "src/, configs/, benchmark/, results/, notebooks/, scripts/, .gitignore, README.",
     "All members can clone and push.", "-"),
    ("A2", "A-setup", "Set up a reproducible environment",
     "Dependencies: cadquery, trimesh, transformers, peft, datasets, accelerate. Pin versions once everything runs on Colab.",
     "CadQuery imports and builds a box on every member's setup (local or Colab).", "A1"),
    ("A3", "A-setup", "Fix seeds, config and logging",
     "set_seed(), YAML config, CSV logger (reusable from the previous project).",
     "Two identical runs give the same results.", "A2"),
    ("A4", "A-setup", "Write working conventions in the README",
     "Branches, pull requests, issue naming.",
     "The convention is written in the README.", "A1"),
    ("A5", "A-setup", "Choose and document the compute platform",
     "Colab T4 setup, how to run the scripts, how to push results (token or download).",
     "Everyone can run a test script.", "A2"),

    ("B1", "B-pipeline", "Prove the export works",
     "Write one plate by hand, export it with CadQuery, open the STL in a viewer.",
     "The STL opens and the holes are visible.", "A2"),
    ("B2", "B-pipeline", "Build the isolated executor",
     "Run generated code in a separate worker process with a time limit.",
     "An infinite loop or a crash is stopped and reported without breaking the main program.", "B1"),
    ("B3", "B-pipeline", "Record failures by stage",
     "Stages: syntax error, runtime error, timeout, no solid, invalid solid, export failure.",
     "Each failure type is logged with its stage.", "B2"),
    ("B4", "B-pipeline", "Implement validity checks",
     "One solid, positive volume, exported STL is non-empty and watertight.",
     "The check returns pass or fail with a reason.", "B2"),
    ("B5", "B-pipeline", "Implement the specification checker",
     "Bounding box (length, width, thickness), hole count, diameter, position, through-hole depth, tolerance +-0.1 mm.",
     "It returns per-property results for any solid.", "B4"),
    ("B6", "B-pipeline", "Unit-test the checker",
     "Known good plates and known bad plates (wrong diameter, blind hole, shifted hole).",
     "A plate with the wrong diameter exports fine but fails the specification check.", "B5"),

    ("C1", "C-model", "Load Qwen2.5-Coder-1.5B-Instruct",
     "With its chat template and a generation function.",
     "The model generates text on a T4.", "A2, A5"),
    ("C2", "C-model", "Freeze the prompt template and decoding settings",
     "System prompt, greedy decoding, max tokens. Identical for the original and the fine-tuned model.",
     "The settings are in the config and will not change.", "C1"),
    ("C3", "C-model", "Extract code from the model output",
     "Strip markdown fences and surrounding text.",
     "Runnable code is obtained from typical outputs.", "C1"),
    ("C4", "C-model", "Test the workflow on 3 to 5 practice descriptions",
     "Description to STL, end to end. These are not the final test set.",
     "At least one STL is produced and the failures are understood.", "B2, B4, C3"),

    ("D1", "D-benchmark", "Define the benchmark format",
     "One record per plate: prompt, length, width, thickness, list of holes (diameter, center).",
     "The schema is documented.", "B5"),
    ("D2", "D-benchmark", "Write 50 plate descriptions",
     "Vary length, width, thickness, hole count, diameter and position, with a mix of phrasings.",
     "50 descriptions have exact specifications.", "D1"),
    ("D3", "D-benchmark", "Validate the benchmark with reference solutions",
     "A hand-written CadQuery solution for each description, checked by the specification checker.",
     "All 50 references pass.", "D2, B6"),
    ("D4", "D-benchmark", "Freeze the benchmark",
     "Commit it and record a file hash.",
     "It is versioned and no longer changes.", "D3"),

    ("E1", "E-dataset", "Load CAD-Coder and inspect it",
     "Splits, schema, message format.",
     "Train, validation and test sizes match the published ones (233,168 / 8,817 / 8,046).", "A2"),
    ("E2", "E-dataset", "Check representative target programs",
     "Run a sample across part types through the executor.",
     "The execution success rate on the sample is recorded.", "E1, B2"),
    ("E3", "E-dataset", "Deduplicate and group by model_path",
     "Keep one copy of each prompt-code pair and group by model_path.",
     "The number of rows kept after filtering is recorded.", "E1"),
    ("E4", "E-dataset", "Check for leakage",
     "Compare the 50 benchmark prompts and their geometry against the training data.",
     "No benchmark item matches training data, or matches are removed.", "D4, E3"),
    ("E5", "E-dataset", "Test the pipeline on the 8,177-example high-quality file",
     "Load and format with the chat template.",
     "The data loads and formats without error.", "E1, C1"),

    ("F1", "F-baseline", "Write the evaluation script",
     "One attempt per prompt; save the generated code, the stage reached and pass/fail per property.",
     "It runs on any model or adapter.", "B3, B4, B5, C3"),
    ("F2", "F-baseline", "Measure generation time and memory",
     "Per prompt time and peak GPU memory.",
     "Both are logged.", "F1"),
    ("F3", "F-baseline", "Run the baseline (original Qwen)",
     "50 prompts, same prompt template and decoding settings as the fine-tuned model will use.",
     "Raw results are saved.", "C2, D4, F1, F2"),
    ("F4", "F-baseline", "Produce the baseline table",
     "Valid STL rate, exact specification rate (over all 50 prompts), failure breakdown by stage, time, memory, confidence intervals.",
     "Table and figure are exported.", "F3"),

    ("G1", "G-deliverables", "Write the Sprint 1 technical report",
     "Setup, pipeline, benchmark, baseline results, limits.",
     "The document is ready for the meeting.", "F4"),
    ("G2", "G-deliverables", "Update the README to reproduce Sprint 1",
     "Install and run commands for every Sprint 1 step.",
     "An outsider can rerun the baseline.", "F3"),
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
        ["gh", "issue", "list", "--state", "all", "--limit", "500",
         "--json", "title"], capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit(f"Cannot list issues:\n{out.stderr}")
    return {i["title"] for i in json.loads(out.stdout)}


def main():
    existing = existing_titles()

    for name, (color, desc) in LABELS.items():
        run(["gh", "label", "create", name, "--color", color,
             "--description", desc, "--force"])

    # May fail harmlessly if the milestone already exists
    run(["gh", "api", "repos/{owner}/{repo}/milestones",
         "-f", f"title={MILESTONE}",
         "-f", "description=Pipeline, benchmark and baseline"], check=False)

    for tid, label, title, desc, done_when, depends in TASKS:
        full_title = f"[{tid}] {title}"
        if full_title in existing:
            print(f"skip (already exists): {full_title}")
            continue
        body = f"{desc}\n\n**Done when:** {done_when}\n\n**Depends on:** {depends}"
        url = run(["gh", "issue", "create", "--title", full_title,
                   "--body", body, "--label", f"sprint-1,{label}",
                   "--milestone", MILESTONE])
        if tid in DONE:
            run(["gh", "issue", "close", url, "--reason", "completed"])

    print("Done.")


if __name__ == "__main__":
    main()