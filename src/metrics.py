"""Metrics shared by every evaluation: confidence intervals and the results summary."""
import math
import statistics
from collections import Counter

# Properties checked by src/checker.py (all must pass for an exact match)
PROPS = ("length_ok", "width_ok", "thickness_ok", "hole_count_ok",
         "diameter_ok", "position_ok", "through_ok")


def wilson(k: int, n: int, z: float = 1.96):
    """95% Wilson confidence interval for the proportion k / n."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def rate(k: int, n: int) -> dict:
    """A proportion with its count and its 95% confidence interval."""
    lo, hi = wilson(k, n)
    return {"count": k, "n": n, "rate": k / n if n else 0.0, "ci95": [lo, hi]}


def summarize(rows: list) -> dict:
    """Aggregate per-prompt rows into the metrics of the project.

    Each row needs: category, valid (bool), exact (bool), stage, checks (dict of
    property -> bool, empty if invalid), gen_time_s and n_new_tokens.
    """
    n = len(rows)
    valid = [r for r in rows if r["valid"]]
    times = [r["gen_time_s"] for r in rows]
    tokens = [r["n_new_tokens"] for r in rows]
    return {
        "n_prompts": n,
        # Both rates are computed over ALL prompts, as required by the project brief
        "valid_stl_rate": rate(len(valid), n),
        "exact_spec_rate": rate(sum(r["exact"] for r in rows), n),
        "failure_stages": dict(Counter(r["stage"] for r in rows if not r["valid"])),
        "property_pass_rate_among_valid": {
            p: rate(sum(bool(r["checks"].get(p)) for r in valid), len(valid))
            for p in PROPS} if valid else {},
        "per_category": {
            c: {"n": sum(r["category"] == c for r in rows),
                "valid": sum(r["valid"] for r in rows if r["category"] == c),
                "exact": sum(r["exact"] for r in rows if r["category"] == c)}
            for c in sorted({r["category"] for r in rows})},
        "generation_time": {
            "mean_s": statistics.mean(times), "median_s": statistics.median(times),
            "mean_new_tokens": statistics.mean(tokens),
            "tokens_per_s": sum(tokens) / sum(times)},
    }
