import json
import random
from pathlib import Path

MINIMAL_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = MINIMAL_DIR.parent
DATA_DIR = MINIMAL_DIR / "data"
BENCHMARK_PATH = REPO_DIR / "benchmark" / "plates_50.json"

SEED = 42
TRAIN_COUNT = 500
VALIDATION_COUNT = 100
rng = random.Random(SEED)


def signature(length, width, thickness, holes):
    hole_signature = tuple(sorted(
        (
            round(float(hole["center"][0]), 2),
            round(float(hole["center"][1]), 2),
            round(float(hole["diameter"]), 2),
        )
        for hole in holes
    ))
    return (
        round(float(length), 2),
        round(float(width), 2),
        round(float(thickness), 2),
        hole_signature,
    )


def fmt(value):
    value = float(value)
    return str(int(value)) if value.is_integer() else f"{value:g}"


with open(BENCHMARK_PATH, encoding="utf-8") as file:
    benchmark = json.load(file)

used_signatures = set()
for item in benchmark:
    spec = item["spec"]
    used_signatures.add(signature(
        spec["length"],
        spec["width"],
        spec["thickness"],
        spec["holes"],
    ))


def make_example(example_id):
    while True:
        length = rng.randint(45, 120)
        width = rng.randint(25, 75)
        thickness = rng.choice([2, 3, 4, 5, 6, 8, 10, 12])
        hole_count = rng.choice([0, 1, 2, 3, 4, 6])
        diameter = rng.choice([3, 4, 4.5, 5, 6, 8, 10])

        qx = max(6, length // 4)
        qy = max(6, width // 4)

        if hole_count == 0:
            centers = []
        elif hole_count == 1:
            centers = rng.choice([
                [(0, 0)],
                [(qx, 0)],
                [(-qx, qy)],
            ])
        elif hole_count == 2:
            centers = rng.choice([
                [(-qx, 0), (qx, 0)],
                [(0, -qy), (0, qy)],
            ])
        elif hole_count == 3:
            centers = [(-qx, 0), (0, 0), (qx, 0)]
        elif hole_count == 4:
            centers = [(-qx, -qy), (-qx, qy), (qx, -qy), (qx, qy)]
        else:
            centers = [
                (-qx, -qy), (0, -qy), (qx, -qy),
                (-qx, qy), (0, qy), (qx, qy),
            ]

        holes = [
            {"center": [x, y], "diameter": diameter}
            for x, y in centers
        ]

        current_signature = signature(length, width, thickness, holes)
        if current_signature not in used_signatures:
            used_signatures.add(current_signature)
            break

    prompt_starts = [
        f"Create a rectangular plate {length} mm long, {width} mm wide, and {thickness} mm thick",
        f"Make a flat rectangular plate measuring {length} mm by {width} mm and {thickness} mm thick",
        f"Generate a plate with length {length} mm, width {width} mm, and thickness {thickness} mm",
    ]
    prompt = rng.choice(prompt_starts)

    code_lines = [
        "import cadquery as cq",
        "r = cq.Workplane(\"XY\").box("
        f"{length}, {width}, {thickness})",
    ]

    if hole_count == 0:
        prompt += " with no holes."
    else:
        if hole_count == 1 and centers[0] == (0, 0):
            prompt += f" with one {fmt(diameter)} mm through-hole at the center."
            code_lines = [
                "import cadquery as cq",
                "r = (",
                '    cq.Workplane("XY")',
                f"    .box({length}, {width}, {thickness})",
                '    .faces(">Z").workplane()',
                f"    .hole({fmt(diameter)})",
                ")",
            ]
        else:
            locations = ", ".join(
                f"({x}, {y})" for x, y in centers
            )
            prompt += (
                f" with {hole_count} through-holes of diameter "
                f"{fmt(diameter)} mm at {locations} mm, measured from "
                "the plate center."
            )
            code_lines = [
                "import cadquery as cq",
                "r = (",
                '    cq.Workplane("XY")',
                f"    .box({length}, {width}, {thickness})",
                '    .faces(">Z").workplane()',
                f"    .pushPoints([{locations}])",
                f"    .hole({fmt(diameter)})",
                ")",
            ]

    return {
        "id": example_id,
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": "\n".join(code_lines)},
        ],
        "spec": {
            "length": length,
            "width": width,
            "thickness": thickness,
            "holes": holes,
        },
    }


def save_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


DATA_DIR.mkdir(parents=True, exist_ok=True)

train_records = [
    make_example(f"train_{i:04d}")
    for i in range(1, TRAIN_COUNT + 1)
]
validation_records = [
    make_example(f"val_{i:04d}")
    for i in range(1, VALIDATION_COUNT + 1)
]

save_jsonl(DATA_DIR / "plate_sft_train.jsonl", train_records)
save_jsonl(DATA_DIR / "plate_sft_validation.jsonl", validation_records)

print(f"Training examples: {len(train_records)}")
print(f"Validation examples: {len(validation_records)}")
print(f"Benchmark shapes excluded: {len(benchmark)}")
print(f"Saved files in: {DATA_DIR}")