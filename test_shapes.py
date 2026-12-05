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


# name: (solid, category, number of holes or None, thickness axis or None, centered or None)
CASES = {
    "plate, two holes": (holes(cq.Workplane("XY").box(60, 30, 5), [(-15, 0), (15, 0)], 6), "plate", 2, "Z", True),
    "plate, no hole": (cq.Workplane("XY").box(80, 40, 10), "plate", 0, "Z", True),
    "plate, six holes": (holes(cq.Workplane("XY").box(100, 60, 4),
                               [(x, y) for x in (-30, 0, 30) for y in (-15, 15)], 5), "plate", 6, "Z", True),
    "thick block": (cq.Workplane("XY").box(20, 20, 20), "block", 0, None, None),
    "cylinder": (cq.Workplane("XY").circle(5).extrude(10), "round_part", None, None, None),
    "washer": (cq.Workplane("XY").circle(10).circle(4).extrude(2), "round_part", None, None, None),
    "L bracket": (cq.Workplane("XY").polyline([(0, 0), (20, 0), (20, 5), (5, 5), (5, 20), (0, 20)])
                  .close().extrude(10), "other_prismatic", None, None, None),
    "plate, blind hole": (holes(cq.Workplane("XY").box(60, 30, 5), [(0, 0)], 6, 2), "other_prismatic", None, None, None),
    "plate, rounded corners": (cq.Workplane("XY").box(60, 30, 5).edges("|Z").fillet(3),
                               "other_prismatic", None, None, None),
    "plate, shifted from the origin": (cq.Workplane("XY").box(60, 30, 5).translate((100, 0, 0)),
                                       "plate", 0, "Z", False),
    "plate, thickness along Y": (cq.Workplane("XY").box(60, 5, 30), "plate", 0, "Y", True),
    "sphere": (cq.Workplane("XY").sphere(5), "curved", None, None, None),
    "cone": (cq.Workplane("XY").add(cq.Solid.makeCone(5, 2, 10)), "curved", None, None, None),
}

bad = 0
for name, (obj, want_cat, want_holes, want_axis, want_centered) in CASES.items():
    path = os.path.join(OUT, name.replace(" ", "_").replace(",", "") + ".step")
    cq.exporters.export(obj, path)
    got = classify_solid(path)
    ok = (got["category"] == want_cat
          and (want_holes is None or got["n_holes"] == want_holes)
          and (want_axis is None or got["thickness_axis"] == want_axis)
          and (want_centered is None or got["centered"] == want_centered))
    bad += not ok
    print(f"{'OK ' if ok else 'BAD'} {name:24s} -> {got['category']:16s} holes={got['n_holes']} axis={got['thickness_axis']} centered={got['centered']}")

print("\nClassifier behaves as expected." if bad == 0 else f"\n{bad} case(s) differ.")