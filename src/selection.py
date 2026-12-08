"""Text rules to pre-select CAD-Coder programs likely to build plates (no code is executed)."""

ALLOWED_START = ("import cadquery", "from cadquery")


def basic_ok(code: str) -> bool:
    """Programs usable as SFT targets: plain code, no fences, no file export."""
    return code.lstrip().startswith(ALLOWED_START) and "```" not in code and "export(" not in code


def features(code: str) -> dict:
    """Cheap features of a program, from its text only."""
    return {
        "n_extrude": code.count(".extrude("),
        "circle": ".circle(" in code,
        "cut": any(k in code for k in (".cutThruAll(", ".cut(", ".cutBlind(", ".hole(")),
        "rect": ".rect(" in code or ".box(" in code
                or (code.count(".lineTo(") >= 3 and ".close()" in code),
        "union": ".union(" in code,
    }


# Rules for "might build a rectangular plate with round holes". Several variants are compared
# by `scripts/select_plates.py --calibrate`; the default is DEFAULT_RULE.
HOLE_RULES = {
    # first version: needs an explicit cut (misses holes drawn as inner loops of the sketch)
    "v0_cut_required": lambda f: f["circle"] and f["cut"] and f["rect"] and 1 <= f["n_extrude"] <= 3,
    # circle + rectangle, one or two extrusions, no union; a cut is optional
    "v1_circle_rect_no_union": lambda f: f["circle"] and f["rect"] and not f["union"] and 1 <= f["n_extrude"] <= 2,
    # the same, with a single extrusion only
    "v2_single_extrude": lambda f: f["circle"] and f["rect"] and not f["union"] and f["n_extrude"] == 1,
    # no rectangle test: a circle and one extrusion, no union
    "v3_circle_single_extrude": lambda f: f["circle"] and not f["union"] and f["n_extrude"] == 1,
}
DEFAULT_RULE = "v1_circle_rect_no_union"


def is_hole_candidate(code: str, rule: str = None) -> bool:
    """Might build a rectangular plate with round holes."""
    return bool(HOLE_RULES[rule or DEFAULT_RULE](features(code)))


def is_nohole_candidate(code: str) -> bool:
    """Might build a plain rectangular plate."""
    f = features(code)
    return f["rect"] and not f["circle"] and not f["cut"] and not f["union"] and f["n_extrude"] == 1