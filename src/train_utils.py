"""Pure helpers for LoRA training: length-bucketed batches, accumulation groups, LR schedule."""
import math
import random


def make_batches(lengths: list, token_budget: int, seed: int, epoch: int, chunk: int = 256) -> list:
    """Split example indices into micro-batches of similar length.

    Examples are shuffled (deterministically from seed and epoch), sorted by length inside
    chunks to limit padding, and grouped so that len(batch) x longest <= token_budget
    (an example longer than the budget gets a batch of its own). Batches are then shuffled.
    """
    rng = random.Random(seed * 1000 + epoch)
    idx = list(range(len(lengths)))
    rng.shuffle(idx)
    batches = []
    for start in range(0, len(idx), chunk):
        part = sorted(idx[start:start + chunk], key=lambda i: lengths[i])
        cur, cur_max = [], 0
        for i in part:
            new_max = max(cur_max, lengths[i])
            if cur and new_max * (len(cur) + 1) > token_budget:
                batches.append(cur)
                cur, new_max = [], lengths[i]
            cur.append(i)
            cur_max = new_max
        if cur:
            batches.append(cur)
    rng.shuffle(batches)
    return batches


def make_groups(batches: list, accum: int) -> list:
    """Group micro-batches into optimizer steps (gradient accumulation)."""
    return [batches[i:i + accum] for i in range(0, len(batches), accum)]


def lr_factor(step: int, total: int, warmup: int, min_ratio: float = 0.1) -> float:
    """Linear warmup, then cosine decay down to min_ratio of the peak learning rate."""
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
