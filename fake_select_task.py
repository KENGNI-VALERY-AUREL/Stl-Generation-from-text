"""Fake classifier used to test the orchestration of scripts/select_plates.py (no CadQuery)."""


def run_program(code):
    if "BROKEN" in code:
        raise ValueError("broken program")
    if ".circle(" in code and ".rect(" in code:
        return {"stage": "success", "category": "plate", "n_holes": 2, "thickness_axis": "Z" if "ZAXIS" in code else "X"}
    if ".rect(" in code:
        return {"stage": "success", "category": "plate", "n_holes": 0, "thickness_axis": "Z"}
    return {"stage": "success", "category": "other_prismatic", "n_holes": None, "thickness_axis": "Z"}
