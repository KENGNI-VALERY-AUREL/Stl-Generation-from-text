import argparse
import ast
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path


MINIMAL_DIR = Path(__file__).resolve().parents[1]
INPUT_PATH = MINIMAL_DIR / "results" / "finetuned_lora_1p5b_4bit.jsonl"
PROMPTS_PATH = MINIMAL_DIR.parent / "benchmark" / "plates_50.json"
TOLERANCE_MM = 0.1
RESULTS_DIR = MINIMAL_DIR / "results"
STL_DIR = MINIMAL_DIR / "results" / "finetuned_lora_1p5b_4bit_stl"
OUTPUT_PATH = MINIMAL_DIR / "results" / "finetuned_lora_1p5b_4bit_eval.jsonl"
WORKER_TIMEOUT_SECONDS = 30

ALLOWED_NODES = (
    ast.Module,
    ast.Import,
    ast.alias,
    ast.Assign,
    ast.Name,
    ast.Attribute,
    ast.Call,
    ast.Constant,
    ast.List,
    ast.Tuple,
    ast.Load,
    ast.Store,
    ast.UnaryOp,
    ast.USub,
)

ALLOWED_ATTRIBUTES = {
    "Workplane",
    "box",
    "faces",
    "workplane",
    "pushPoints",
    "hole",
    "center",
    "pushPoint",
}


def remove_markdown_fences(code):
    lines = code.strip().splitlines()

    if lines and lines[0].strip().startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]

    return "\n".join(lines).strip()


def validate_code(code):
    tree = ast.parse(code, mode="exec")
    saw_cadquery_import = False
    saw_result_assignment = False

    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_NODES):
            raise ValueError(f"Unsupported Python syntax: {type(node).__name__}")

        if isinstance(node, ast.Import):
            if (
                len(node.names) != 1
                or node.names[0].name != "cadquery"
                or node.names[0].asname != "cq"
            ):
                raise ValueError("Only 'import cadquery as cq' is allowed.")
            saw_cadquery_import = True

        if isinstance(node, ast.Assign):
            if (
                len(node.targets) != 1
                or not isinstance(node.targets[0], ast.Name)
                or node.targets[0].id != "r"
            ):
                raise ValueError("Assign the finished shape to variable 'r'.")
            saw_result_assignment = True

        if isinstance(node, ast.Name) and node.id not in {"cq", "r"}:
            raise ValueError(f"Unsupported variable name: {node.id}")

        if isinstance(node, ast.Attribute) and node.attr not in ALLOWED_ATTRIBUTES:
            raise ValueError(f"Unsupported CadQuery operation: {node.attr}")

        if isinstance(node, ast.Call) and not isinstance(node.func, ast.Attribute):
            raise ValueError("Only approved CadQuery method calls are allowed.")

        if isinstance(node, ast.Constant):
            value = node.value
            if isinstance(value, (int, float)) and abs(value) > 1000:
                raise ValueError("Numeric values over 1000 are not allowed.")

    if not saw_cadquery_import:
        raise ValueError("Missing 'import cadquery as cq'.")
    if not saw_result_assignment:
        raise ValueError("Missing assignment to 'r'.")

    return tree


def run_worker(code_path, stl_path):
    import cadquery as cq

    try:
        code = Path(code_path).read_text(encoding="utf-8")
        tree = validate_code(code)

        def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name != "cadquery" or level != 0:
                raise ImportError(f"Import not allowed: {name}")
            return cq

        namespace = {"__builtins__": {"__import__": safe_import}}
        exec(compile(tree, str(code_path), "exec"), namespace, namespace)

        shape = namespace.get("r")
        if not isinstance(shape, cq.Workplane):
            raise TypeError("'r' must be a CadQuery Workplane.")

        solids = shape.solids().vals()
        if len(solids) != 1:
            raise ValueError(f"Expected one solid; found {len(solids)}.")

        solid = solids[0]
        if not solid.isValid() or solid.Volume() <= 0:
            raise ValueError("The generated solid is invalid or has no volume.")

        Path(stl_path).parent.mkdir(parents=True, exist_ok=True)
        cq.exporters.export(shape, str(stl_path))

        bounds = solid.BoundingBox()
        # Find circular edges on the top face. These represent the plate holes.
        top_z = bounds.zmax
        top_faces = [
            face for face in solid.Faces()
            if face.geomType() == "PLANE"
            and abs(face.Center().z - top_z) < 0.01
        ]

        hole_features = []
        for face in top_faces:
            for edge in face.Edges():
                if edge.geomType() == "CIRCLE":
                    center = edge.Center()
                    hole_features.append({
                        "x": round(center.x, 3),
                        "y": round(center.y, 3),
                        "diameter": round(2 * edge.radius(), 3),
                    })
        result = {
            "hole_features": hole_features,
            "stage": "success",
            "valid_stl": Path(stl_path).is_file() and Path(stl_path).stat().st_size > 0,
            "solid_count": len(solids),
            "solid_valid": solid.isValid(),
            "volume_mm3": round(solid.Volume(), 3),
            "dimensions_mm": [
                round(bounds.xlen, 3),
                round(bounds.ylen, 3),
                round(bounds.zlen, 3),
            ],
            "stl_bytes": Path(stl_path).stat().st_size,
            "message": "Export completed.",
        }

    except SyntaxError as error:
        result = {"stage": "syntax_error", "valid_stl": False, "message": str(error)}
    except ValueError as error:
        result = {"stage": "rejected_or_invalid", "valid_stl": False, "message": str(error)}
    except Exception as error:
        result = {
            "stage": "runtime_error",
            "valid_stl": False,
            "message": f"{type(error).__name__}: {error}",
        }

    print(json.dumps(result))
    return 0 if result["stage"] == "success" else 1

def compare_spec(result, spec):
    expected = spec["dimensions_mm"]
    actual = result.get("dimensions_mm", [])

    dimension_checks = {
        axis: (
            len(actual) == 3
            and abs(actual[index] - expected[axis]) <= TOLERANCE_MM
        )
        for index, axis in enumerate(("x", "y", "z"))
    }

    expected_holes = spec["holes"]
    remaining_holes = list(result.get("hole_features", []))
    matched_holes = True

    for expected_hole in expected_holes:
        match_index = next(
            (
                index for index, actual_hole in enumerate(remaining_holes)
                if all(
                    abs(actual_hole[key] - expected_hole[key]) <= TOLERANCE_MM
                    for key in ("x", "y", "diameter")
                )
            ),
            None,
        )

        if match_index is None:
            matched_holes = False
            break

        remaining_holes.pop(match_index)

    hole_checks = {
        "count": len(result.get("hole_features", [])) == len(expected_holes),
        "positions_and_diameters": matched_holes and not remaining_holes,
    }

    checks = {
        "dimensions": dimension_checks,
        "holes": hole_checks,
    }
    exact = all(dimension_checks.values()) and all(hole_checks.values())
    return checks, exact
def run_pilot(input_path=INPUT_PATH, output_path=OUTPUT_PATH,
              stl_dir=STL_DIR, prompts_path=PROMPTS_PATH):
    if not input_path.is_file():
        raise FileNotFoundError(f"Generation output not found: {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    stl_dir.mkdir(parents=True, exist_ok=True)

    records = [
        json.loads(line)
        for line in input_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    prompt_records = json.loads(prompts_path.read_text(encoding="utf-8"))
    specs_by_id = {}
    for item in prompt_records:
        raw = item["spec"]
        specs_by_id[item["id"]] = {
            "dimensions_mm": {
                "x": raw["length"],
                "y": raw["width"],
                "z": raw["thickness"],
            },
            "holes": [
                {
                    "x": hole["center"][0],
                    "y": hole["center"][1],
                    "diameter": hole["diameter"],
                }
                for hole in raw["holes"]
            ],
        }

    results = []
    with tempfile.TemporaryDirectory(prefix="cad_pilot_") as temporary_folder:
        temporary_folder = Path(temporary_folder)

        for record in records:
            case_id = record["id"]
            code = remove_markdown_fences(record["generated_code"])
            code_path = temporary_folder / f"{case_id}.py"
            stl_path = stl_dir / f"{case_id}.stl"
            code_path.write_text(code, encoding="utf-8")

            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                str(code_path),
                str(stl_path),
            ]

            started = time.perf_counter()
            try:
                process = subprocess.run(
                    command,
                    capture_output=True,
                    text=True,
                    timeout=WORKER_TIMEOUT_SECONDS,
                )
                worker_seconds = round(time.perf_counter() - started, 2)

                if process.stdout.strip():
                    result = json.loads(process.stdout.strip().splitlines()[-1])
                else:
                    result = {
                        "stage": "worker_error",
                        "valid_stl": False,
                        "message": process.stderr[-500:],
                    }

            except subprocess.TimeoutExpired:
                worker_seconds = WORKER_TIMEOUT_SECONDS
                result = {
                    "stage": "timeout",
                    "valid_stl": False,
                    "message": f"Worker exceeded {WORKER_TIMEOUT_SECONDS} seconds.",
                }
            if result.get("stage") == "success":
                checks, exact = compare_spec(result, specs_by_id[case_id])
                result["checks"] = checks
                result["exact_spec"] = exact
            else:
                result["checks"] = {}
                result["exact_spec"] = False
            result.update({
                "id": case_id,
                "generation_time_seconds": record.get("generation_time_seconds"),
                "worker_time_seconds": worker_seconds,
                "stl_path": str(stl_path) if result.get("valid_stl") else None,
            })
            results.append(result)
            print(f"{case_id}: {result['stage']} — {result['message']}")

    with open(output_path, "w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result) + "\n")

    passed = sum(result["stage"] == "success" for result in results)
    print(f"\nPilot results: {passed}/{len(results)} exported successfully.")
    exact_count = sum(result.get("exact_spec", False) for result in results)
    print(f"Exact specifications: {exact_count}/{len(results)}")
    print(f"Details saved to: {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate generated CadQuery code against the plate benchmark."
    )
    parser.add_argument("--input", type=Path, default=INPUT_PATH,
                        help="generation JSONL file")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH,
                        help="evaluation details JSONL file")
    parser.add_argument("--stl-dir", type=Path, default=STL_DIR,
                        help="directory for exported STL files")
    parser.add_argument("--prompts", type=Path, default=PROMPTS_PATH,
                        help="benchmark JSON file")
    return parser.parse_args()


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        raise SystemExit(run_worker(sys.argv[2], sys.argv[3]))
    args = parse_args()
    run_pilot(args.input, args.output, args.stl_dir, args.prompts)