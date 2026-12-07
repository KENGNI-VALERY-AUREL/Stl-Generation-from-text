"""Task run inside the batch-executor workers: execute one program and classify its solid.

Needs CadQuery. Mirrors the checks of src/worker.py (one valid solid with positive volume)
without writing STL files, then classifies the solid with src/shapes.py.
"""
import os
import tempfile

import cadquery as cq

from src.shapes import classify_solid


def run_program(code: str) -> dict:
    """Return {"stage": ..., and for a valid solid: category, n_holes, thickness_axis}."""
    namespace = {"__name__": "__generated__"}
    exec(compile(code, "<generated>", "exec"), namespace)      # errors are reported by the worker
    obj = namespace.get("r", namespace.get("result"))
    if obj is None:
        return {"stage": "no_solid"}
    if isinstance(obj, cq.Workplane):
        solids = obj.solids().vals()
    elif isinstance(obj, cq.Shape):
        solids = obj.Solids()
    else:
        return {"stage": "no_solid"}
    if len(solids) != 1:
        return {"stage": "invalid_solid"}
    solid = solids[0]
    if not solid.isValid() or solid.Volume() <= 0:
        return {"stage": "invalid_solid"}
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "solid.step")
        cq.exporters.export(solid, path)
        info = classify_solid(path)
    return {"stage": "success", "category": info["category"], "n_holes": info["n_holes"],
            "thickness_axis": info["thickness_axis"]}