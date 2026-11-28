from src.executor import run_code

PLATE = """
import cadquery as cq
r = (cq.Workplane("XY").box(60, 30, 5)
     .faces(">Z").workplane().pushPoints([(-15, 0), (15, 0)]).hole(6))
"""

CASES = {
    "good plate": (PLATE, "success"),
    "syntax error": ("r = (", "syntax_error"),
    "runtime error": ("import cadquery as cq\nr = 1 / 0", "runtime_error"),
    "infinite loop": ("while True:\n    pass", "timeout"),
    "no result variable": ("import cadquery as cq\nx = cq.Workplane('XY').box(1, 1, 1)", "no_solid"),
    "wrong type": ("r = 42", "no_solid"),
    "two solids": ("import cadquery as cq\n"
                   "a = cq.Workplane('XY').box(10, 10, 10)\n"
                   "r = a.union(a.translate((50, 0, 0)))", "invalid_solid"),
    # Exports fine: the specification checker (B5) must catch it, not the executor
    "wrong diameter": (PLATE.replace("hole(6)", "hole(9)"), "success"),
}

failures = 0
for name, (code, expected) in CASES.items():
    res = run_code(code, name=name.replace(" ", "_"), timeout_s=10)
    status = "OK " if res["stage"] == expected else "BAD"
    failures += res["stage"] != expected
    print(f"{status} {name:20s} -> {res['stage']:14s} ({res['time_s']:.1f}s) {res['message'][:50]}")

print("\nAll cases behave as expected." if failures == 0 else f"\n{failures} case(s) differ.")