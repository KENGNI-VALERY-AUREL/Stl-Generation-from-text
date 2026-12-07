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


def is_hole_candidate(code: str) -> bool:
    """Might build a rectangular plate with round holes."""
    f = features(code)
    return f["circle"] and f["cut"] and f["rect"] and 1 <= f["n_extrude"] <= 3


def is_nohole_candidate(code: str) -> bool:
    """Might build a plain rectangular plate."""
    f = features(code)
    return f["rect"] and not f["circle"] and not f["cut"] and not f["union"] and f["n_extrude"] == 1