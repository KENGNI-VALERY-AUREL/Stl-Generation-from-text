"""Worker: run generated CadQuery code in an isolated process and report the result.

Usage: python worker.py <code.py> <result.json> <out.stl> <out.step>
The worker never raises: every outcome is written to <result.json> with a stage name.
"""
import json
import sys

# The generated code must leave its final shape in one of these variables
RESULT_NAMES = ("r", "result")


def write(path, payload):
    """Write the result dictionary as JSON."""
    with open(path, "w") as f:
        json.dump(payload, f)


def fail(path, stage, message):
    write(path, {"ok": False, "stage": stage, "message": message})


def main():
    code_path, json_path, stl_path, step_path = sys.argv[1:5]
    with open(code_path) as f:
        source = f.read()

    import cadquery as cq

    # Stage 1: syntax
    try:
        compiled = compile(source, "<generated>", "exec")
    except SyntaxError as e:
        return fail(json_path, "syntax_error", str(e))

    # Stage 2: execution of the generated program
    namespace = {"__name__": "__generated__"}
    try:
        exec(compiled, namespace)
    except BaseException as e:  # also catches SystemExit raised by generated code
        return fail(json_path, "runtime_error", f"{type(e).__name__}: {e}")

    # Stage 3: find the resulting shape
    obj = next((namespace[n] for n in RESULT_NAMES if n in namespace), None)
    if obj is None:
        return fail(json_path, "no_solid", f"no variable named {RESULT_NAMES}")
    try:
        if isinstance(obj, cq.Workplane):
            solids = obj.solids().vals()
        elif isinstance(obj, cq.Shape):
            solids = obj.Solids()
        else:
            return fail(json_path, "no_solid", f"unsupported type {type(obj).__name__}")
    except Exception as e:
        return fail(json_path, "no_solid", f"{type(e).__name__}: {e}")
    if len(solids) == 0:
        return fail(json_path, "no_solid", "the result contains no solid")

    # Stage 4: validity (exactly one valid solid with positive volume)
    if len(solids) > 1:
        return fail(json_path, "invalid_solid", f"{len(solids)} solids instead of one")
    solid = solids[0]
    if not solid.isValid():
        return fail(json_path, "invalid_solid", "solid is not valid")
    volume = solid.Volume()
    if volume <= 0:
        return fail(json_path, "invalid_solid", f"non-positive volume {volume}")

    # Stage 5: export
    try:
        cq.exporters.export(solid, stl_path)
        cq.exporters.export(solid, step_path)
    except Exception as e:
        return fail(json_path, "export_failure", f"{type(e).__name__}: {e}")

    # Stage 6: the exported STL must be a non-empty, watertight mesh
    try:
        import trimesh
        mesh = trimesh.load(stl_path)
        if len(mesh.faces) == 0:
            return fail(json_path, "mesh_invalid", "empty mesh")
        if not mesh.is_watertight:
            return fail(json_path, "mesh_invalid", "mesh is not watertight")
    except Exception as e:
        return fail(json_path, "mesh_invalid", f"{type(e).__name__}: {e}")

    bb = solid.BoundingBox()
    write(json_path, {
        "ok": True, "stage": "success", "message": "",
        "volume": volume, "bbox": [bb.xlen, bb.ylen, bb.zlen],
    })


if __name__ == "__main__":
    main()