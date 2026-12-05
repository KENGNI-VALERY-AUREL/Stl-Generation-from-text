"""Unit tests of the training helpers (no GPU, no model needed)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.train_utils import lr_factor, make_batches, make_groups

lengths = [100, 900, 450, 2000, 300, 1200, 50, 700, 640, 1500] * 30     # 300 examples
batches = make_batches(lengths, token_budget=4096, seed=42, epoch=0)

flat = [i for b in batches for i in b]
assert sorted(flat) == list(range(len(lengths))), "every example must appear exactly once"
for b in batches:
    assert len(b) * max(lengths[i] for i in b) <= 4096 or len(b) == 1, "token budget exceeded"
assert batches == make_batches(lengths, 4096, 42, 0), "batches must be deterministic"
assert batches != make_batches(lengths, 4096, 42, 1), "each epoch must reshuffle"

groups = make_groups(batches, accum=4)
assert [b for g in groups for b in g] == batches and all(len(g) <= 4 for g in groups)

total, warm = 100, 10
f = [lr_factor(s, total, warm) for s in range(total)]
assert abs(f[0] - 0.1) < 1e-9 and abs(f[warm - 1] - 1.0) < 1e-9, "linear warmup to the peak"
assert all(f[i] >= f[i + 1] - 1e-12 for i in range(warm, total - 1)), "decay must not increase"
assert abs(f[-1] - 0.1) < 0.01, "decay ends near min_ratio"

print(f"{len(batches)} micro-batches, {len(groups)} optimizer steps. All training-helper tests passed.")
