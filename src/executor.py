import json
import os
import subprocess
import sys
import time

WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py")


def run_code(code: str, out_dir: str = "outputs/tmp", name: str = "part",
             timeout_s: int = 30) -> dict:
    """Run generated code in a separate process with a time limit.

    Returns a dictionary with: ok, stage, message, time_s, stl_path, step_path
    (and volume, bbox on success). A failure always carries the stage where it occurred.
    """
    os.makedirs(out_dir, exist_ok=True)
    paths = {ext: os.path.join(out_dir, f"{name}.{ext}")
             for ext in ("py", "json", "stl", "step")}
    for ext in ("json", "stl", "step"):  # remove stale files from a previous run
        if os.path.exists(paths[ext]):
            os.remove(paths[ext])
    with open(paths["py"], "w") as f:
        f.write(code)

    start = time.time()
    try:
        proc = subprocess.run(
            [sys.executable, WORKER, paths["py"], paths["json"],
             paths["stl"], paths["step"]],
            capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return {"ok": False, "stage": "timeout",
                "message": f"exceeded {timeout_s} s", "time_s": time.time() - start}
    elapsed = time.time() - start

    if not os.path.exists(paths["json"]):
        # The worker died without reporting (e.g. native crash in the CAD kernel)
        return {"ok": False, "stage": "worker_crash", "time_s": elapsed,
                "message": f"exit code {proc.returncode}: {proc.stderr[-300:]}"}

    with open(paths["json"]) as f:
        result = json.load(f)
    result["time_s"] = elapsed
    if result["ok"]:
        result["stl_path"], result["step_path"] = paths["stl"], paths["step"]
    return result