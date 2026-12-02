"""Build the frozen benchmark of 50 rectangular plates (tasks D1 and D2).

Schema (one record per plate in benchmark/plates_50.json):
    id          "p01" ... "p50"
    category    layout family, used to report results per family
    prompt      natural-language description (the conventions are appended later by
                src/prompt.py, identically for every model)
    spec        {"length", "width", "thickness" (mm),
                 "holes": [{"diameter": mm, "center": [x, y]}]}
                Centers are relative to the center of the plate. Length is along X,
                width along Y, thickness along Z. All holes of a plate share one diameter
                and go through the whole plate.
    reference   hand-checkable CadQuery program that satisfies the spec (task D3)

The generator is deterministic (seed 42): running it again gives the same file.

Usage (from the repository root):
    python scripts/build_benchmark.py
"""
import json
import math
import os
import random

SEED = 42
MARGIN = 3.0   # min distance between a hole edge and the plate edge (mm)
GAP = 2.0      # min distance between two hole edges (mm)
THICKNESSES = [2, 3, 4, 5, 6, 8, 10, 12]
DIAMETERS = [3, 4, 4.5, 5, 6, 6.5, 8, 10, 12]

# (category, number of plates): 50 in total
PLAN = [("no_holes", 6), ("one_center", 4), ("one_offset", 8), ("two_x", 8),
        ("two_y", 6), ("three_row", 6), ("four_corners", 8), ("six_grid", 4)]

# The 4 practice examples of tests/test_workflow.py must not appear in the benchmark
PRACTICE = [
    (60, 30, 5, ((-15, 0), (15, 0)), 6),
    (80, 40, 10, (), None),
    (50, 50, 6, ((0, 0),), 8),
    (100, 60, 4, ((-40, -20), (40, -20), (-40, 20), (40, 20)), 5),
]


def fmt(v):
    """Format a number without a useless '.0'."""
    return str(int(v)) if float(v).is_integer() else str(v)


def pt(c):
    return f"({fmt(c[0])}, {fmt(c[1])})"


def join(items):
    """'a', 'a and b', 'a, b and c'."""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def room(half_size, d):
    """Largest integer |coordinate| keeping the hole margin from the edge."""
    return math.floor(half_size - MARGIN - d / 2)


def layout(kind, L, W, d, rng):
    """Return a list of hole centers for this layout family, or None if it does not fit."""
    xm, ym = room(L / 2, d), room(W / 2, d)
    need = math.ceil(d + GAP)          # min center-to-center distance
    if kind == "no_holes":
        return []
    if xm < 1 or ym < 1:
        return None
    if kind == "one_center":
        return [(0, 0)]
    if kind == "one_offset":
        for _ in range(50):
            c = (rng.randint(-xm, xm), rng.randint(-ym, ym))
            if c != (0, 0):
                return [c]
        return None
    if kind == "two_x":                # two holes on a line parallel to X
        y = 0 if rng.random() < 0.5 else rng.randint(-ym, ym)
        for _ in range(100):
            x1, x2 = sorted((rng.randint(-xm, xm), rng.randint(-xm, xm)))
            if x2 - x1 >= need:
                return [(x1, y), (x2, y)]
        return None
    if kind == "two_y":                # two holes on a line parallel to Y
        x = 0 if rng.random() < 0.5 else rng.randint(-xm, xm)
        for _ in range(100):
            y1, y2 = sorted((rng.randint(-ym, ym), rng.randint(-ym, ym)))
            if y2 - y1 >= need:
                return [(x, y1), (x, y2)]
        return None
    if kind == "three_row":            # centered row of three holes along X
        for s in range(need, xm + 1):
            if rng.random() < 0.5 or s == xm:
                return [(-s, 0), (0, 0), (s, 0)]
        return None
    if kind == "four_corners":         # symmetric rectangle of four holes
        if xm < math.ceil(need / 2) or ym < math.ceil(need / 2):
            return None
        a = rng.randint(math.ceil(need / 2), xm)
        b = rng.randint(math.ceil(need / 2), ym)
        return [(-a, -b), (a, -b), (-a, b), (a, b)]
    if kind == "six_grid":             # 3 columns x 2 rows
        if xm < need or ym < math.ceil(need / 2):
            return None
        s = rng.randint(need, xm)
        b = rng.randint(math.ceil(need / 2), ym)
        return [(x, y) for y in (-b, b) for x in (-s, 0, s)]
    raise ValueError(kind)


INTRO = [
    "Make a {L} x {W} x {T} mm rectangular plate",
    "Create a rectangular plate that is {L} mm long, {W} mm wide and {T} mm thick",
    "I need a flat rectangular plate that is {L} mm by {W} mm and {T} mm thick",
    "Design a {T} mm thick rectangular plate, {L} mm in length and {W} mm in width",
]
NO_HOLES = ["without holes.", "with no holes.", "with no holes at all."]


def describe(L, W, T, d, centers, rng):
    """Write a natural-language description with exact numbers."""
    text = rng.choice(INTRO).format(L=fmt(L), W=fmt(W), T=fmt(T))
    n = len(centers)
    if n == 0:
        return f"{text} {rng.choice(NO_HOLES)}"
    dia = fmt(d)
    if n == 1 and centers[0] == (0, 0):
        return f"{text} with one {dia} mm through-hole at its center."
    if n == 1:
        return (f"{text} with one {dia} mm through-hole. "
                f"Put the hole center at {pt(centers[0])} mm relative to the center of the plate.")
    holes = rng.choice([f"{n} through-holes of {dia} mm diameter",
                        f"{n} through-holes, each {dia} mm in diameter",
                        f"{n} holes of {dia} mm diameter drilled all the way through"])
    where = rng.choice(["Put the hole centers at {} mm relative to the center of the plate.",
                        "The hole centers are located at {} mm, measured from the center of the plate."])
    return f"{text} with {holes}. " + where.format(join([pt(c) for c in centers]))


def reference_code(L, W, T, d, centers):
    """CadQuery program that satisfies the spec."""
    code = f'import cadquery as cq\n\nr = cq.Workplane("XY").box({fmt(L)}, {fmt(W)}, {fmt(T)})\n'
    if centers:
        pts = ", ".join(pt(c) for c in centers)
        code += f'r = r.faces(">Z").workplane().pushPoints([{pts}]).hole({fmt(d)})\n'
    return code


def main():
    rng = random.Random(SEED)
    practice = {(L, W, T, tuple(cs), d) for L, W, T, cs, d in PRACTICE}
    seen, records = set(), []

    for kind, count in PLAN:
        made = 0
        while made < count:
            L = rng.randint(40, 120)
            W = rng.randint(20, min(L, 80))
            T = rng.choice(THICKNESSES)
            d = rng.choice(DIAMETERS)
            centers = layout(kind, L, W, d, rng)
            if centers is None:
                continue
            key = (L, W, T, tuple(centers), d if centers else None)
            if key in seen or key in practice:
                continue
            seen.add(key)
            made += 1
            records.append({
                "category": kind,
                "prompt": describe(L, W, T, d, centers, rng),
                "spec": {"length": L, "width": W, "thickness": T,
                         "holes": [{"diameter": d, "center": list(c)} for c in centers]},
                "reference": reference_code(L, W, T, d, centers),
            })

    rng.shuffle(records)               # mix the categories
    for i, rec in enumerate(records, 1):
        rec["id"] = f"p{i:02d}"
        records[i - 1] = {k: rec[k] for k in ("id", "category", "prompt", "spec", "reference")}

    os.makedirs("benchmark", exist_ok=True)
    with open("benchmark/plates_50.json", "w") as f:
        json.dump(records, f, indent=2)
    print(f"Wrote {len(records)} plates to benchmark/plates_50.json")
    for kind, count in PLAN:
        print(f"  {kind:13s} {sum(r['category'] == kind for r in records)}")
    print("\nExamples:")
    for rec in records[:4]:
        print(f"  {rec['id']} [{rec['category']}] {rec['prompt']}")


if __name__ == "__main__":
    main()