"""Build the 200-plate development set (task L1).

Same families, dimension ranges and phrasings as the frozen 50-plate benchmark, but another
random seed and four times more plates. Plates identical to a benchmark plate or to a practice
example are excluded. Records have the same schema as benchmark/plates_50.json (ids d001...).

Use it to compare training choices (data composition, learning rate, epochs) with feedback on
the real task. The frozen 50-plate benchmark is never used for such decisions.

Generate it ONCE, then commit the file and its hash (scripts/check_benchmark.py --path ...).

Usage (from the repository root):
    python scripts/build_dev_set.py
"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_benchmark as bb          # reuses the layouts, phrasings and reference programs

SEED = 7                              # different from the benchmark seed (42)
SCALE = 4                             # 4 x 50 = 200 plates
FROZEN = "benchmark/plates_50.json"
OUT = "benchmark/dev_200.json"


def key(L, W, T, centers, d):
    """Identity of a plate: dimensions, hole centers and hole diameter."""
    return (L, W, T, tuple(tuple(c) for c in centers), d if centers else None)


def main():
    rng = random.Random(SEED)
    with open(FROZEN) as f:
        frozen = json.load(f)
    excluded = {key(r["spec"]["length"], r["spec"]["width"], r["spec"]["thickness"],
                    [h["center"] for h in r["spec"]["holes"]],
                    r["spec"]["holes"][0]["diameter"] if r["spec"]["holes"] else None)
                for r in frozen}
    excluded |= {key(L, W, T, cs, d) for L, W, T, cs, d in bb.PRACTICE}

    seen, records = set(excluded), []
    for kind, count in bb.PLAN:
        made = 0
        while made < count * SCALE:
            L = rng.randint(40, 120)
            W = rng.randint(20, min(L, 80))
            T = rng.choice(bb.THICKNESSES)
            d = rng.choice(bb.DIAMETERS)
            centers = bb.layout(kind, L, W, d, rng)
            if centers is None:
                continue
            k = key(L, W, T, centers, d)
            if k in seen:
                continue
            seen.add(k)
            made += 1
            records.append({
                "category": kind,
                "prompt": bb.describe(L, W, T, d, centers, rng),
                "spec": {"length": L, "width": W, "thickness": T,
                         "holes": [{"diameter": d, "center": list(c)} for c in centers]},
                "reference": bb.reference_code(L, W, T, d, centers),
            })

    rng.shuffle(records)
    records = [{"id": f"d{i:03d}", **rec} for i, rec in enumerate(records, 1)]
    with open(OUT, "w") as f:
        json.dump(records, f, indent=2)
    print(f"Wrote {len(records)} plates to {OUT}")
    for kind, count in bb.PLAN:
        print(f"  {kind:13s} {sum(r['category'] == kind for r in records)}")


if __name__ == "__main__":
    main()
