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
