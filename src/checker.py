"""Specification checker: compare a generated solid (STEP file) to the requested plate."""
import itertools

import cadquery as cq
from OCP.BRepAdaptor import BRepAdaptor_Surface


def extract_features(step_path: str) -> dict:
    """Measure the plate: bounding box and cylindrical holes parallel to Z."""
    shape = cq.importers.importStep(step_path).val()
    bb = shape.BoundingBox()
    cx0, cy0 = (bb.xmin + bb.xmax) / 2, (bb.ymin + bb.ymax) / 2  # plate center

    holes = {}
    for face in shape.Faces():
        if face.geomType() != "CYLINDER":
            continue
        cyl = BRepAdaptor_Surface(face.wrapped).Cylinder()
        axis = cyl.Axis()
        if abs(abs(axis.Direction().Z()) - 1.0) > 1e-6:
            continue  # keep only holes whose axis is parallel to Z
        fb = face.BoundingBox()
        key = (round(axis.Location().X(), 3), round(axis.Location().Y(), 3),
               round(cyl.Radius(), 3))
        if key in holes:  # a hole may be split into several faces: merge them
            holes[key]["zmin"] = min(holes[key]["zmin"], fb.zmin)
            holes[key]["zmax"] = max(holes[key]["zmax"], fb.zmax)
        else:
            holes[key] = {"zmin": fb.zmin, "zmax": fb.zmax}

    return {
        "length": bb.xlen, "width": bb.ylen, "thickness": bb.zlen,
        "holes": [
            {"diameter": 2 * r, "center": (x - cx0, y - cy0),
             "depth": h["zmax"] - h["zmin"]}
            for (x, y, r), h in holes.items()
        ],
    }


def _match(found, expected):
    """Pair measured holes with expected holes (minimal total center distance)."""
    def dist2(a, b):
        return (a["center"][0] - b["center"][0]) ** 2 + (a["center"][1] - b["center"][1]) ** 2

    if len(found) <= 6:
        best = min(itertools.permutations(range(len(found))),
                   key=lambda p: sum(dist2(found[i], expected[j]) for j, i in enumerate(p)))
        return [(found[i], expected[j]) for j, i in enumerate(best)]
    pairs, free = [], list(found)  # greedy fallback for many holes
    for e in expected:
        f = min(free, key=lambda h: dist2(h, e))
        free.remove(f)
        pairs.append((f, e))
    return pairs


def check_spec(step_path: str, spec: dict, tol: float = 0.1) -> dict:
    """Return the result of every property check and an overall `exact` flag.

    spec = {"length": 60, "width": 30, "thickness": 5,
            "holes": [{"diameter": 6, "center": [-15, 0]}, ...]}
    """
    f = extract_features(step_path)
    exp_holes = spec["holes"]
    res = {
        "length_ok": abs(f["length"] - spec["length"]) <= tol,
        "width_ok": abs(f["width"] - spec["width"]) <= tol,
        "thickness_ok": abs(f["thickness"] - spec["thickness"]) <= tol,
        "hole_count_ok": len(f["holes"]) == len(exp_holes),
        "diameter_ok": False, "position_ok": False, "through_ok": False,
        "measured": f,
    }
    if res["hole_count_ok"]:
        pairs = _match(f["holes"], exp_holes)
        res["diameter_ok"] = all(abs(a["diameter"] - e["diameter"]) <= tol for a, e in pairs)
        res["position_ok"] = all(abs(a["center"][0] - e["center"][0]) <= tol and
                                 abs(a["center"][1] - e["center"][1]) <= tol for a, e in pairs)
        res["through_ok"] = all(a["depth"] >= f["thickness"] - tol for a, _ in pairs)
    checks = ("length_ok", "width_ok", "thickness_ok", "hole_count_ok",
              "diameter_ok", "position_ok", "through_ok")
    res["exact"] = all(res[k] for k in checks)
    return res