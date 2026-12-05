"""Geometric classification of a solid (STEP file) into broad families. Needs CadQuery.

Categories:
    plate            axis-aligned rectangular prism, thin (thickness <= 0.5 x smaller side),
                     with zero or more circular holes that go through it
    block            same, but thick
    round_part       two flat faces and cylindrical faces only (cylinder, disc, washer, tube)
    other_prismatic  only flat and cylindrical faces, but none of the above
                     (L-brackets, steps, blind holes, rounded corners, ...)
    curved           at least one cone, sphere, torus, B-spline or other curved face
    invalid          not exactly one solid
"""
import math
from collections import Counter

import cadquery as cq
from OCP.BRepAdaptor import BRepAdaptor_Surface

PLATE_MAX_RATIO = 0.5   # thickness / smaller side: above this a rectangular prism is a "block"


def _cylinder(face):
    """Axis direction, a point of the axis and the radius of a cylindrical face."""
    cyl = BRepAdaptor_Surface(face.wrapped).Cylinder()
    axis = cyl.Axis()
    d, p = axis.Direction(), axis.Location()
    return (d.X(), d.Y(), d.Z()), (p.X(), p.Y(), p.Z()), cyl.Radius()


def classify_solid(step_path: str) -> dict:
    """Return {"category", "n_holes", "dims", "face_types", "thickness_axis", "centered"}
    for the solid of a STEP file."""
    shape = cq.importers.importStep(step_path).val()
    if len(shape.Solids()) != 1:
        return {"category": "invalid", "n_holes": None, "dims": None, "face_types": {},
                "thickness_axis": None, "centered": None}

    bb = shape.BoundingBox()
    dims = [bb.xlen, bb.ylen, bb.zlen]
    ax = dims.index(min(dims))          # candidate thickness axis
    t, scale = dims[ax], max(dims)
    center = [(bb.xmin + bb.xmax) / 2, (bb.ymin + bb.ymax) / 2, (bb.zmin + bb.zmax) / 2]
    faces = shape.Faces()
    types = Counter(f.geomType() for f in faces)
    info = {"category": None, "n_holes": None, "dims": dims, "face_types": dict(types),
            # Smallest dimension axis, and whether the box is centered on the origin (1% of size)
            "thickness_axis": "XYZ"[ax],
            "centered": all(abs(c) <= 0.01 * scale for c in center)}

    if set(types) - {"PLANE", "CYLINDER"}:
        info["category"] = "curved"
        return info
    cylinders = [f for f in faces if f.geomType() == "CYLINDER"]

    # Cylinder, disc, washer, tube: two flat end faces and parallel cylindrical faces
    if types["PLANE"] == 2 and cylinders:
        dirs = [_cylinder(f)[0] for f in cylinders]
        if all(abs(abs(sum(a * b for a, b in zip(dirs[0], d))) - 1) < 1e-6 for d in dirs):
            info["category"] = "round_part"
            return info

    # Rectangular prism (6 flat faces) whose only other faces are through-holes along the thickness
    if types["PLANE"] == 6:
        holes, ok = {}, True
        for f in cylinders:
            d, p, r = _cylinder(f)
            fb = f.BoundingBox()
            extent = [fb.xlen, fb.ylen, fb.zlen][ax]
            if abs(abs(d[ax]) - 1) > 1e-6 or extent < 0.99 * t:
                ok = False              # not parallel to the thickness, or a blind hole
                break
            key = tuple(round(c / scale, 4) for i, c in enumerate(p) if i != ax)
            holes[key + (round(r / scale, 4),)] = r
        if ok:
            vol_box = dims[0] * dims[1] * dims[2]
            expected = vol_box - sum(math.pi * r * r * t for r in holes.values())
            # The volume must equal "box minus full through-cylinders" (rules out rounded
            # corners, notches and holes cut by an edge)
            if abs(shape.Volume() - expected) <= 2e-3 * vol_box:
                other = [dims[i] for i in range(3) if i != ax]
                info["category"] = "plate" if t / min(other) <= PLATE_MAX_RATIO else "block"
                info["n_holes"] = len(holes)
                return info

    info["category"] = "other_prismatic"
    return info
