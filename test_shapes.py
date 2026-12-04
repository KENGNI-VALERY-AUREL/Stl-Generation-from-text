"""Check the shape classifier on solids whose family is known (run on Colab, needs CadQuery)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cadquery as cq

from src.shapes import classify_solid

OUT = "outputs/shapes_test"
os.makedirs(OUT, exist_ok=True)


def holes(r, points, diameter, *args):
    return r.faces(">Z").workplane().pushPoints(points).hole(diameter, *args)


CASES = {
    "plate, two holes": (holes(cq.Workplane("XY").box(60, 30, 5), [(-15, 0), (15, 0)], 6), "plate", 2),
    "plate, no hole": (cq.Workplane("XY").box(80, 40, 10), "plate", 0),
    "plate, six holes": (holes(cq.Workplane("XY").box(100, 60, 4),
                               [(x, y) for x in (-30, 0, 30) for y in (-15, 15)], 5), "plate", 6),
    "thick block": (cq.Workplane("XY").box(20, 20, 20), "block", 0),
    "cylinder": (cq.Workplane("XY").circle(5).extrude(10), "round_part", None),
    "washer": (cq.Workplane("XY").circle(10).circle(4).extrude(2), "round_part", None),
    "L bracket": (cq.Workplane("XY").polyline([(0, 0), (20, 0), (20, 5), (5, 5), (5, 20), (0, 20)])
                  .close().extrude(10), "other_prismatic", None),
    "plate, blind hole": (holes(cq.Workplane("XY").box(60, 30, 5), [(0, 0)], 6, 2), "other_prismatic", None),
    "plate, rounded corners": (cq.Workplane("XY").box(60, 30, 5).edges("|Z").fillet(3),
                               "other_prismatic", None),
    "sphere": (cq.Workplane("XY").sphere(5), "curved", None),
    "cone": (cq.Workplane("XY").add(cq.Solid.makeCone(5, 2, 10)), "curved", None),
}

bad = 0
for name, (obj, want_cat, want_holes) in CASES.items():
    path = os.path.join(OUT, name.replace(" ", "_").replace(",", "") + ".step")
    cq.exporters.export(obj, path)
    got = classify_solid(path)
    ok = got["category"] == want_cat and (want_holes is None or got["n_holes"] == want_holes)
    bad += not ok
    print(f"{'OK ' if ok else 'BAD'} {name:24s} -> {got['category']:16s} holes={got['n_holes']} {got['face_types']}")

print("\nClassifier behaves as expected." if bad == 0 else f"\n{bad} case(s) differ.")
