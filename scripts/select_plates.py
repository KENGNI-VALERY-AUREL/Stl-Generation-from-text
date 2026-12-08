"""Build the SFT training subset from the cleaned CAD-Coder programs (tasks H2, H3, H4, H5).

Programs are executed in a few long-lived worker processes (src/batch_executor.py), their solids
are classified (src/shapes.py), and only programs that give one valid solid are kept.

Mode "plates" (recommended, decision H1): every plate with round through-holes that can be found
(thickness along Z), a sample of plain plates, and a random filler of other valid programs, up to
--total examples. Mode "random": only the random, validated filler.

Outputs: data/train_subset.jsonl (not tracked by Git) and results/subset_report.json.
Needs CadQuery and data/train_clean.jsonl (written by scripts/data_audit.py). Runs on a CPU
runtime (no GPU needed).

Usage (from the repository root):
    python scripts/select_plates.py --calibrate              # fast: how good are the text rules?
    python scripts/select_plates.py --calibrate --show-missed 2   # also print plates the rule misses
    python scripts/select_plates.py --mode plates --total 10000 --max-minutes 60
    python scripts/select_plates.py --mode random --total 10000
"""
import argparse
import json
import os
import random
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.batch_executor import BatchExecutor
from src.metrics import wilson
from src.selection import (DEFAULT_RULE, HOLE_RULES, basic_ok, is_hole_candidate,
                           is_nohole_candidate)
from src.utils import load_config


def read_codes(path: str) -> list:
    """Target program of every line of the cleaned file (index = line number)."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line)["messages"][1]["content"] for line in f]


def calibrate(codes: list, survey_path: str, show_missed: int = 0) -> None:
    """Compare the text rules with the plates found by the earlier 600-program survey."""
    ok = [i for i, c in enumerate(codes) if basic_ok(c)]
    n_plain = sum(is_nohole_candidate(codes[i]) for i in ok)
    print(f"{len(codes)} programs | usable after basic filters: {len(ok)}")
    print("Candidates in the whole file by rule (plates with holes):")
    for name in HOLE_RULES:
        print(f"  {name:28s} {sum(is_hole_candidate(codes[i], name) for i in ok):7d}")
    print(f"Candidates (plain plates): {n_plain}")
    if not os.path.exists(survey_path):
        return
    with open(survey_path) as f:
        rows = json.load(f)["rows"]

    def report(label, rule, wanted):
        positives = {r["index"] for r in rows if wanted(r)}
        picked = {r["index"] for r in rows if basic_ok(codes[r["index"]]) and rule(codes[r["index"]])}
        hit = len(positives & picked)
        lo, hi = wilson(hit, len(positives)) if positives else (0, 0)
        print(f"{label}: {len(positives)} in the survey | rule keeps {hit} "
              f"(recall {hit / max(len(positives), 1):.0%}, 95% CI {lo:.0%}-{hi:.0%}) | "
              f"precision {hit / max(len(picked), 1):.0%} ({len(picked)} candidates in the survey)")
        return positives - picked

    is_hole_plate = lambda r: r["category"] == "plate" and (r["n_holes"] or 0) >= 1
    print("\nPlates with holes, by rule:")
    missed = None
    for name in HOLE_RULES:
        left = report(f"  {name}", lambda c, n=name: is_hole_candidate(c, n), is_hole_plate)
        if name == DEFAULT_RULE:
            missed = left
    print("\nPlain plates:")
    report("  plain rule", is_nohole_candidate, lambda r: r["category"] == "plate" and r["n_holes"] == 0)
    for i in sorted(missed or [])[:show_missed]:
        print(f"\n--- plate with holes missed by the default rule (program {i}) ---")
        print("\n".join(codes[i].splitlines()[:40]))


def run_chunked(pool, codes, indices, deadline, label, stop_when=None, chunk=200):
    """Execute programs chunk by chunk until the deadline; returns {index: result dict}."""
    results, start = {}, time.time()
    for s in range(0, len(indices), chunk):
        if time.time() > deadline:
            print(f"[{label}] time limit reached after {len(results)} programs")
            break
        part = indices[s:s + chunk]
        for i, (status, payload) in zip(part, pool.map([codes[i] for i in part])):
            results[i] = payload if status == "ok" else {"stage": status}
        rate = len(results) / (time.time() - start)
        print(f"[{label}] {len(results)}/{len(indices)} executed ({rate:.1f} programs/s)")
        if stop_when and stop_when(results):
            break
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["plates", "random"], default="plates")
    parser.add_argument("--path", default="data/train_clean.jsonl")
    parser.add_argument("--out", default="data/train_subset.jsonl")
    parser.add_argument("--total", type=int, default=10000)
    parser.add_argument("--n-nohole", type=int, default=1500, help="plain plates to include")
    parser.add_argument("--max-candidates", type=int, default=15000, help="plates-with-holes candidates to execute")
    parser.add_argument("--max-minutes", type=float, default=60, help="overall time limit of the executions")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=20, help="seconds per program")
    parser.add_argument("--any-axis", action="store_true", help="keep plates whose thickness is not along Z")
    parser.add_argument("--no-verify-filler", action="store_true", help="do not execute the filler programs")
    parser.add_argument("--calibrate", action="store_true", help="compare the text rules with the survey, then stop")
    parser.add_argument("--show-missed", type=int, default=0,
                        help="with --calibrate: print N plates with holes that the default rule misses")
    parser.add_argument("--task", default="src.select_task:run_program", help=argparse.SUPPRESS)  # for tests
    args = parser.parse_args()

    cfg = load_config()
    rng = random.Random(cfg["seed"])
    codes = read_codes(args.path)
    if args.calibrate:
        return calibrate(codes, os.path.join(cfg["results_dir"], "cadcoder_shapes.json"), args.show_missed)

    t0 = time.time()
    deadline = t0 + 60 * args.max_minutes
    usable = [i for i, c in enumerate(codes) if basic_ok(c)]
    report = {"programs": len(codes), "usable_after_basic_filters": len(usable), "mode": args.mode,
              "args": {k: v for k, v in vars(args).items() if k != "task"}}
    chosen, groups = [], {}
    pool = BatchExecutor(args.task, workers=args.workers, timeout_s=args.timeout)
    try:
        if args.mode == "plates":
            hole_c = [i for i in usable if is_hole_candidate(codes[i])]
            plain_c = [i for i in usable if is_nohole_candidate(codes[i])]
            rng.shuffle(hole_c)
            rng.shuffle(plain_c)
            report["hole_candidates"], report["plain_candidates"] = len(hole_c), len(plain_c)
            print(f"{len(usable)} usable programs | hole-plate candidates {len(hole_c)} | plain-plate candidates {len(plain_c)}")

            def good(res, holes):
                return (res.get("stage") == "success" and res.get("category") == "plate"
                        and ((res["n_holes"] or 0) >= 1 if holes else res["n_holes"] == 0)
                        and (args.any_axis or res.get("thickness_axis") == "Z"))

            res_h = run_chunked(pool, codes, hole_c[:args.max_candidates], t0 + 0.6 * (deadline - t0), "holes")
            holes = [i for i, r in res_h.items() if good(r, True)]
            res_p = run_chunked(pool, codes, plain_c[:args.n_nohole * 3], t0 + 0.75 * (deadline - t0), "plain",
                                stop_when=lambda rs: sum(good(r, False) for r in rs.values()) >= args.n_nohole)
            plain = [i for i, r in res_p.items() if good(r, False)][:args.n_nohole]
            groups = {"plates_with_holes": holes, "plain_plates": plain}
            report["executed"] = {"hole_candidates": len(res_h), "plain_candidates": len(res_p)}
            report["hole_candidates_outcome"] = dict(Counter(r.get("category", r.get("stage")) for r in res_h.values()))
            chosen = holes + plain
            taken = set(hole_c) | set(plain_c)
        else:
            taken = set()

        # Random filler: other programs, validated by execution unless --no-verify-filler
        need = max(args.total - len(chosen), 0)
        pool_ids = [i for i in usable if i not in taken]
        rng.shuffle(pool_ids)
        if args.no_verify_filler:
            filler, unverified = pool_ids[:need], need
        else:
            res_f = run_chunked(pool, codes, pool_ids[:int(need * 1.4) + 200], deadline, "filler",
                                stop_when=lambda rs: sum(r.get("stage") == "success" for r in rs.values()) >= need)
            filler = [i for i, r in res_f.items() if r.get("stage") == "success"][:need]
            unverified = 0
            if len(filler) < need:                       # time ran out: complete without verification
                extra = [i for i in pool_ids if i not in res_f][:need - len(filler)]
                filler, unverified = filler + extra, len(extra)
            report["filler_outcome"] = dict(Counter(r.get("stage") for r in res_f.values()))
        groups["filler"] = filler
        chosen += filler
    finally:
        pool.close()

    rng.shuffle(chosen)
    keep = set(chosen)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.path, encoding="utf-8") as src, open(args.out, "w", encoding="utf-8") as dst:
        for i, line in enumerate(src):
            if i in keep:
                dst.write(line)
    report["selected"] = {k: len(v) for k, v in groups.items()}
    report["selected_total"] = len(chosen)
    report["unverified_filler"] = unverified
    report["elapsed_min"] = round((time.time() - t0) / 60, 1)
    os.makedirs(cfg["results_dir"], exist_ok=True)
    with open(os.path.join(cfg["results_dir"], "subset_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("\n" + json.dumps({k: report[k] for k in ("selected", "selected_total", "unverified_filler", "elapsed_min")}, indent=2))
    print(f"Wrote {args.out} and {cfg['results_dir']}/subset_report.json")


if __name__ == "__main__":
    main()