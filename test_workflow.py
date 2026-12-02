import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from src.checker import check_spec
from src.executor import run_code
from src.model import generate_one, load_model
from src.prompt import add_convention, build_messages, extract_code
from src.utils import get_device, load_config, set_seed

# Practice examples (NOT the final benchmark): (description, specification)
PRACTICE = [
    ("Make a 60 x 30 x 5 mm rectangular plate with two 6 mm through-holes. "
     "Put the hole centers at (-15, 0) and (15, 0) mm relative to the center of the plate.",
     {"length": 60, "width": 30, "thickness": 5,
      "holes": [{"diameter": 6, "center": [-15, 0]}, {"diameter": 6, "center": [15, 0]}]}),
    ("Make an 80 x 40 x 10 mm rectangular plate without holes.",
     {"length": 80, "width": 40, "thickness": 10, "holes": []}),
    ("Make a 50 x 50 x 6 mm rectangular plate with one 8 mm through-hole at its center.",
     {"length": 50, "width": 50, "thickness": 6,
      "holes": [{"diameter": 8, "center": [0, 0]}]}),
    ("Make a 100 x 60 x 4 mm rectangular plate with four 5 mm through-holes. "
     "Put the hole centers at (-40, -20), (40, -20), (-40, 20) and (40, 20) mm "
     "relative to the center of the plate.",
     {"length": 100, "width": 60, "thickness": 4,
      "holes": [{"diameter": 5, "center": [x, y]} for x in (-40, 40) for y in (-20, 20)]}),
]

cfg = load_config()
set_seed(cfg["seed"])
device = get_device()
print("Device:", device)
assert device == "cuda", "Switch the Colab runtime to a T4 GPU (generation is far too slow on CPU)"
model, tokenizer = load_model(cfg["model"]["name"], device)
os.makedirs("outputs/practice", exist_ok=True)

for i, (description, spec) in enumerate(PRACTICE):
    messages = build_messages(add_convention(description, bool(spec["holes"])), cfg["prompt"]["prefix"])
    gen = generate_one(model, tokenizer, messages, cfg["generation"], device)
    with open(f"outputs/practice/p{i}_raw.txt", "w") as f:
        f.write(gen["text"])

    code = extract_code(gen["text"])
    res = run_code(code, out_dir="outputs/practice", name=f"p{i}",
                   timeout_s=cfg["executor"]["timeout_s"])
    line = (f"[{i}] generation {gen['gen_time_s']:.1f}s ({gen['n_new_tokens']} tokens) "
            f"| stage: {res['stage']}")
    if res["ok"]:
        chk = check_spec(res["step_path"], spec, cfg["checker"]["tol_mm"])
        failed = [k for k, v in chk.items() if k.endswith("_ok") and v is False]
        line += f" | exact: {chk['exact']} | failed: {failed}"
        if not chk["exact"]:
            line += f"\n     measured: {chk['measured']}"
    else:
        line += f" | {res['message'][:150]}"
    print(line)

if device == "cuda":
    print(f"\nPeak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")