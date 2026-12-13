from pathlib import Path

import cadquery as cq


MINIMAL_DIR = Path(__file__).resolve().parents[1]
output_path = MINIMAL_DIR / "results" / "reference_plate.stl"
output_path.parent.mkdir(parents=True, exist_ok=True)

r = (
    cq.Workplane("XY")
    .box(60, 30, 5)
    .faces(">Z")
    .workplane()
    .pushPoints([(-15, 0), (15, 0)])
    .hole(6)
)

cq.exporters.export(r, str(output_path))

print(f"STL saved: {output_path}")
print(f"File size: {output_path.stat().st_size} bytes")
print(f"Solid count: {len(r.solids().vals())}")
print(f"Solid valid: {r.val().isValid()}")
