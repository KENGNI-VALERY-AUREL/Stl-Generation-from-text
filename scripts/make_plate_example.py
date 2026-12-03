"""Write the hand-made example plate (task B1) to examples/plate.stl."""
import os

import cadquery as cq

os.makedirs("examples", exist_ok=True)
r = (cq.Workplane("XY").box(60, 30, 5)
     .faces(">Z").workplane().pushPoints([(-15, 0), (15, 0)]).hole(6))
cq.exporters.export(r, "examples/plate.stl")
print("Volume:", round(r.val().Volume(), 2), "mm^3")