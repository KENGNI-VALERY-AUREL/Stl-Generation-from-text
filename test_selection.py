"""Unit tests of the text pre-selection rules (no CadQuery needed)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.selection import basic_ok, features, is_hole_candidate, is_nohole_candidate

HEAD = "import cadquery as cq\n"
plate_holes = HEAD + "r = cq.Workplane('XY').rect(2, 1).extrude(0.1).faces('>Z').workplane().circle(0.1).cutThruAll()"
plate_plain = HEAD + "r = cq.Workplane('XY').moveTo(0,0).lineTo(1,0).lineTo(1,1).lineTo(0,1).close().extrude(0.1)"
cylinder = HEAD + "r = cq.Workplane('XY').circle(1).extrude(2)"
exporting = HEAD + "r = cq.Workplane('XY').box(1,1,1)\ncq.exporters.export(r, 'a.stl')"
fenced = "Sure:\n```python\nimport cadquery as cq\n```"

inner_loop = HEAD + "r = cq.Workplane('XY').moveTo(0,0).lineTo(1,0).lineTo(1,1).lineTo(0,1).close().circle(0.1).extrude(0.1)"
assert is_hole_candidate(inner_loop), "holes drawn as inner loops (no cut) must be candidates"
assert not is_hole_candidate(inner_loop, "v0_cut_required"), "the first rule missed them"
assert basic_ok(plate_holes) and basic_ok(plate_plain) and basic_ok(cylinder)
assert not basic_ok(exporting) and not basic_ok(fenced)
assert is_hole_candidate(plate_holes) and not is_hole_candidate(plate_plain) and not is_hole_candidate(cylinder)
assert is_nohole_candidate(plate_plain) and not is_nohole_candidate(plate_holes) and not is_nohole_candidate(cylinder)
assert features(plate_plain)["rect"] and features(plate_plain)["n_extrude"] == 1
print("All selection-rule tests passed.")