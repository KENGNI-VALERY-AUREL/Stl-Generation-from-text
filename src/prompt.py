import re
import hashlib


# Proposal, to be confirmed in task C2: appended to every benchmark description so that
# the checker's conventions are stated identically for both models.
# Proposal, to be confirmed in task C2: stated identically for both models
ORIENTATION = (
    "Use millimeters. The plate is centered at the origin, with its length along the X "
    "axis, its width along the Y axis and its thickness along the Z axis. "
    "Assign the final shape to a variable named r."
)
HOLES = "Hole centers are given relative to the center of the plate."


def add_convention(description: str, has_holes: bool) -> str:
    """Append the conventions; the hole sentence only when the plate has holes."""
    return f"{description} {ORIENTATION}" + (f" {HOLES}" if has_holes else "")

# Matches a fenced code block with any language tag; also accepts one cut off by the token limit
FENCE = re.compile(r"```[\w+-]*[ \t]*\n(.*?)(?:```|\Z)", re.DOTALL)

def build_messages(description: str, prefix: str) -> list:
    """Chat messages for one description (no system message, as in CAD-Coder)."""
    return [{"role": "user", "content": f"{prefix}\n{description}"}]


def extract_code(text: str) -> str:
    """Return the Python code of a model answer (fenced block if any, else raw text)."""
    blocks = FENCE.findall(text)
    if not blocks:
        return text.strip()
    for block in blocks:
        if "cadquery" in block:
            return block.strip()
    return blocks[0].strip()


def prompt_fingerprint(prefix: str) -> str:
    """Short hash of every frozen prompt string, stored with the results."""
    return hashlib.sha256((prefix + ORIENTATION + HOLES).encode()).hexdigest()[:12]