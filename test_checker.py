import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.checker import check_spec
from src.executor import run_code

SPEC = {"length": 60, "width": 30, "thickness": 5,
        "holes": [{"diameter": 6, "center": [-15, 0]},
                  {"diameter": 6, "center": [15, 0]}]}


def plate(length=60, width=30, thickness=5, points="[(-15, 0), (15, 0)]", hole="hole(6)"):
    """Build CadQuery code for a plate (all parameters can be made wrong on purpose)."""
    return (f"import cadquery as cq\n"
            f"r = (cq.Workplane('XY').box({length}, {width}, {thickness})"
            f".faces('>Z').workplane().pushPoints({points}).{hole})\n")


# (name, code, expected exact, property expected to fail)
CASES = [
    ("good plate", plate(), True, None),
    ("wrong diameter", plate(hole="hole(9)"), False, "diameter_ok"),
    ("blind hole", plate(hole="hole(6, 2)"), False, "through_ok"),
    ("shifted hole", plate(points="[(-15, 3), (15, 0)]"), False, "position_ok"),
    ("missing hole", plate(points="[(-15, 0)]"), False, "hole_count_ok"),
    ("wrong thickness", plate(thickness=8), False, "thickness_ok"),
    ("wrong length", plate(length=70), False, "length_ok"),
]

bad = 0
for name, code, want_exact, failing in CASES:
    out = run_code(code, name="chk_" + name.replace(" ", "_"), timeout_s=30)
    assert out["ok"], f"{name}: export failed ({out['stage']}: {out['message']})"
    res = check_spec(out["step_path"], SPEC)
    ok = res["exact"] == want_exact and (failing is None or res[failing] is False)
    bad += not ok
    print(f"{'OK ' if ok else 'BAD'} {name:16s} exact={res['exact']!s:5s} failing={failing}")

print("\nChecker behaves as expected." if bad == 0 else f"\n{bad} case(s) differ.")