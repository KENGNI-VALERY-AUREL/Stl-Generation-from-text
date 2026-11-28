"""Assign Sprint 1 issues to team members (requires GitHub CLI).

Usage:
    python scripts/assign_issues.py --dry-run
    python scripts/assign_issues.py
"""
import json
import subprocess
import sys

DRY_RUN = "--dry-run" in sys.argv

ASSIGNMENT = {
    "ValeryKen": ["A1", "A3", "B2", "B5", "C2", "D2", "E1", "F2", "F4", "G2"],
    "Ferah79":   ["A2", "A5", "B1", "B3", "C1", "D1", "D4", "E3", "F1", "G1"],
    "Youchib":   ["A4", "B4", "B6", "C3", "C4", "D3", "E2", "E4", "E5", "F3"],
}

# Map task id (e.g. "B5") to issue number using the "[B5] ..." title prefix
out = subprocess.run(
    ["gh", "issue", "list", "--state", "all", "--limit", "200",
     "--json", "number,title"], capture_output=True, text=True, check=True)
numbers = {i["title"].split("]")[0].lstrip("["): i["number"]
           for i in json.loads(out.stdout)}

for user, tasks in ASSIGNMENT.items():
    for tid in tasks:
        num = numbers.get(tid)
        if num is None:
            print(f"issue {tid} not found")
            continue
        print(f"#{num} [{tid}] -> {user}")
        if not DRY_RUN:
            res = subprocess.run(
                ["gh", "issue", "edit", str(num), "--add-assignee", user],
                capture_output=True, text=True)
            if res.returncode != 0:
                print("   failed (invitation not accepted yet?):", res.stderr.strip())