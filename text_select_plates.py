"""Orchestration test of scripts/select_plates.py with a fake task (no CadQuery needed)."""
import json
import os
import random
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HEAD = "import cadquery as cq\n"
rng = random.Random(1)
rows = []
for i in range(600):
    kind = rng.choice(["hole_z", "hole_x", "plain", "other", "broken"])
    code = {"hole_z": HEAD + "# ZAXIS\nr = cq.Workplane().rect(2,1).extrude(1).faces('>Z').workplane().circle(.1).cutThruAll()",
            "hole_x": HEAD + "r = cq.Workplane().rect(2,1).extrude(1).faces('>Z').workplane().circle(.1).cutThruAll()",
            "plain": HEAD + "r = cq.Workplane().rect(2,1).extrude(1)",
            "other": HEAD + "r = cq.Workplane().circle(2).extrude(1)",
            "broken": HEAD + "# BROKEN\nr = cq.Workplane().circle(2).extrude(1)"}[kind]
    rows.append({"messages": [{"role": "user", "content": f"d{i}"}, {"role": "assistant", "content": code}],
                 "model_path": f"m{i}"})

with tempfile.TemporaryDirectory() as tmp:
    data, out = os.path.join(tmp, "clean.jsonl"), os.path.join(tmp, "subset.jsonl")
    with open(data, "w") as f:
        f.write("\n".join(json.dumps(r) for r in rows))
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "tests") + os.pathsep + ROOT)
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "select_plates.py"), "--path", data, "--out", out,
           "--mode", "plates", "--total", "200", "--n-nohole", "30", "--workers", "2", "--timeout", "10",
           "--task", "fake_select_task:run_program"]
    run = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env=env)
    assert run.returncode == 0, run.stdout[-1500:] + run.stderr[-1500:]
    chosen = [json.loads(l) for l in open(out)]
    codes = [r["messages"][1]["content"] for r in chosen]
    n_hole_z = sum("ZAXIS" in c and ".circle(.1)" in c for c in codes)
    n_hole_x = sum("ZAXIS" not in c and ".circle(.1)" in c for c in codes)
    n_broken = sum("BROKEN" in c for c in codes)
    all_hole_z = sum(1 for r in rows if "ZAXIS" in r["messages"][1]["content"] and ".circle(.1)" in r["messages"][1]["content"])
    assert len(chosen) == 200, len(chosen)
    assert n_hole_z == all_hole_z, (n_hole_z, all_hole_z)          # every Z-thin plate with holes is kept
    assert n_hole_x == 0, "plates whose thickness is not along Z must be excluded by default"
    assert n_broken == 0, "programs that fail must never be selected"
    assert len({json.dumps(r) for r in chosen}) == 200, "no duplicates"
    report = json.load(open(os.path.join(ROOT, "results", "subset_report.json")))
    print("selected:", report["selected"], "| total", report["selected_total"], "| unverified", report["unverified_filler"])
    os.remove(os.path.join(ROOT, "results", "subset_report.json"))
print("Selection orchestration test passed.")
