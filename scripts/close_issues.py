"""Close issues by task id.

Usage:
    python scripts/close_issues.py B2 B3 B4
"""
import json
import subprocess
import sys

out = subprocess.run(
    ["gh", "issue", "list", "--state", "open", "--limit", "200",
     "--json", "number,title"], capture_output=True, text=True, check=True)
# Map task id (e.g. "B2") to issue number using the "[B2] ..." title prefix
numbers = {i["title"].split("]")[0].lstrip("["): i["number"]
           for i in json.loads(out.stdout)}

for tid in sys.argv[1:]:
    num = numbers.get(tid)
    if num is None:
        print(f"{tid}: no open issue found")
        continue
    subprocess.run(["gh", "issue", "close", str(num), "--reason", "completed"])
    print(f"closed #{num} [{tid}]")