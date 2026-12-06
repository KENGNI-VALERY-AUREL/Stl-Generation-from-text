"""Verify the benchmark with its reference solutions (task D3) and record its hash (task D4).

Every reference program is run through the isolated executor and the specification
checker: all 50 must pass. If they do, the SHA-256 hash of the benchmark file is written
to benchmark/plates_50.sha256. Later, `--check-hash` confirms the file was not modified.

Usage (from the repository root, on a machine where CadQuery is installed, e.g. Colab):
    python scripts/check_benchmark.py              # verify references, then write the hash
    python scripts/check_benchmark.py --check-hash # only compare the file with the stored hash
    python scripts/check_benchmark.py --path benchmark/dev_200.json   # same for the development set
"""
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.checker import check_spec
from src.executor import run_code
from src.utils import load_config

def option(name: str, default: str) -> str:
    """Value following a command-line option such as --path."""
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


PATH = option("--path", "benchmark/plates_50.json")
HASH_PATH = os.path.splitext(PATH)[0] + ".sha256"
STEM = os.path.splitext(os.path.basename(PATH))[0]


def file_hash() -> str:
    with open(PATH, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


if "--check-hash" in sys.argv:
    with open(HASH_PATH) as f:
        stored = f.read().strip()
    if stored == file_hash():
        print("OK: the benchmark matches the frozen hash.")
        sys.exit(0)
    sys.exit("ERROR: the benchmark was modified after it was frozen.")

cfg = load_config()
with open(PATH) as f:
    records = json.load(f)


def verify(rec):
    """Run the reference solution of one plate and check it against its specification."""
    res = run_code(rec["reference"], out_dir=f"outputs/benchmark_refs/{STEM}", name=rec["id"],
                   timeout_s=cfg["executor"]["timeout_s"])
    if not res["ok"]:
        return rec["id"], False, f"{res['stage']}: {res['message'][:100]}"
    chk = check_spec(res["step_path"], rec["spec"], cfg["checker"]["tol_mm"])
    failed = [k for k, v in chk.items() if k.endswith("_ok") and v is False]
    return rec["id"], chk["exact"], failed


with ThreadPoolExecutor(max_workers=4) as pool:
    results = list(pool.map(verify, records))

failures = [(i, why) for i, ok, why in results if not ok]
print(f"Reference solutions passing the checker: {len(results) - len(failures)}/{len(results)}")
for pid, why in failures:
    print(f"  FAIL {pid}: {why}")
if failures:
    sys.exit("Fix the benchmark before freezing it.")

digest = file_hash()
with open(HASH_PATH, "w") as f:
    f.write(digest + "\n")
print(f"All references pass. SHA-256 of {PATH}:\n{digest}")
