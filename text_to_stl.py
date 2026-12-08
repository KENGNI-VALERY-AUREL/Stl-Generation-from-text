"""Command-line tool: English description of a plate -> STL file, or a clear error message.

Pipeline: prompt -> Qwen (optionally with a LoRA adapter) -> CadQuery code -> isolated
execution -> validity checks -> STL (and STEP). The tool does not check the result against
a specification: it only reports whether a valid solid was produced and its size.

Usage (on a GPU runtime, from the repository root):
    python text_to_stl.py "Make a 60 x 30 x 5 mm rectangular plate with two 6 mm through-holes. Put the hole centers at (-15, 0) and (15, 0) mm relative to the center of the plate." --example
    python text_to_stl.py "Make an 80 x 40 x 10 mm rectangular plate without holes." --out outputs/plain.stl
    python text_to_stl.py "..." --adapter adapters/lora_high/best --merge
Exit code: 0 if an STL was written, 1 otherwise.
"""
import argparse
import os
import re
import shutil
import sys

from src.executor import run_code
from src.model import generate_one, load_model
from src.prompt import (add_convention, build_messages, build_messages_with_example,
                        extract_code)
from src.utils import get_device, load_config, set_seed

# What each failure stage means, in plain words
EXPLANATIONS = {
    "syntax_error": "the model's answer is not valid Python code",
    "runtime_error": "the generated code failed when CadQuery ran it",
    "timeout": "the generated code took too long to run",
    "worker_crash": "the CAD kernel crashed while running the generated code",
    "no_solid": "the code did not leave a shape in the variable r",
    "invalid_solid": "the code did not build exactly one valid solid with a positive volume",
    "export_failure": "the solid could not be exported",
    "mesh_invalid": "the exported STL is empty or not watertight",
}


def mentions_holes(description: str) -> bool:
    """True if the description asks for holes (decides which convention sentences are added)."""
    text = description.lower()
    if re.search(r"\b(no|without|zero)\b[^.]{0,30}\bholes?\b", text):
        return False
    return "hole" in text


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("description", help="English description of the plate")
    parser.add_argument("--out", default="outputs/plate.stl", help="STL file to write")
    parser.add_argument("--adapter", default=None, help="LoRA adapter folder (default: original model)")
    parser.add_argument("--merge", action="store_true", help="merge the adapter into the model (faster)")
    parser.add_argument("--example", action="store_true", help="put one code example in the prompt")
    parser.add_argument("--keep-code", action="store_true", help="also write the generated code next to the STL")
    parser.add_argument("--allow-cpu", action="store_true", help="run without a GPU (very slow)")
    args = parser.parse_args()

    cfg = load_config()
    set_seed(cfg["seed"])
    device = get_device()
    if device != "cuda" and not args.allow_cpu:
        sys.exit("No GPU found: use a GPU runtime (or --allow-cpu, which takes minutes per plate).")

    print("Loading the model...")
    model, tokenizer = load_model(cfg["model"]["name"], device, args.adapter, merge=args.merge)
    build = build_messages_with_example if args.example else build_messages
    prompt_text = add_convention(args.description, mentions_holes(args.description))
    messages = build(prompt_text, cfg["prompt"]["prefix"])

    print("Generating the CadQuery code...")
    gen = generate_one(model, tokenizer, messages, cfg["generation"], device)
    code = extract_code(gen["text"])
    print(f"  {gen['n_new_tokens']} tokens in {gen['gen_time_s']:.1f} s")

    print("Running the code and checking the solid...")
    res = run_code(code, out_dir="outputs/cli", name="part", timeout_s=cfg["executor"]["timeout_s"])

    out_dir = os.path.dirname(args.out) or "."
    os.makedirs(out_dir, exist_ok=True)
    if args.keep_code:
        with open(os.path.splitext(args.out)[0] + ".py", "w") as f:
            f.write(code + "\n")

    if res["ok"]:
        shutil.copy(res["stl_path"], args.out)
        x, y, z = res["bbox"]
        print(f"\nSTL written: {args.out}")
        print(f"  size: {x:.2f} x {y:.2f} x {z:.2f} mm (X, Y, Z) | volume: {res['volume']:.1f} mm^3")
        print("  (the tool does not verify that the shape matches your request: open the file to check it)")
        return 0
    print(f"\nNo STL produced. Stage: {res['stage']}: {EXPLANATIONS.get(res['stage'], 'unknown failure')}.")
    print(f"  detail: {res['message'][:300]}")
    return 1


if __name__ == "__main__":
    sys.exit(main())