from pathlib import Path

import cadquery as cq


MINIMAL_DIR = Path(__file__).resolve().parents[1]
output_path = MINIMAL_DIR / "results" / "dev_01_from_qwen.stl"
output_path.parent.mkdir(parents=True, exist_ok=True)

# Qwen's generated dev_01 geometry
r = cq.Workplane("XY").box(73, 31, 4)

# The pipeline exports the geometry; Qwen does not need to write files.
cq.exporters.export(r, str(output_path))

shape = r.val()
bounds = shape.BoundingBox()

print(f"STL saved: {output_path}")
print(f"File size: {output_path.stat().st_size} bytes")
print(f"Solid count: {len(r.solids().vals())}")
print(f"Solid valid: {shape.isValid()}")
print(f"Dimensions: {bounds.xlen:.1f} x {bounds.ylen:.1f} x {bounds.zlen:.1f} mm")