"""Pure helpers for cleaning the CAD-Coder training data (tasks E3 and E4). No heavy dependency."""
import hashlib
import re
from collections import Counter

TOKEN = re.compile(r"[a-z]+|\d+(?:\.\d+)?")


def get_text(messages: list, role: str) -> str:
    """Content of the first message with the given role ('' if there is none)."""
    return next((m["content"] for m in messages if m["role"] == role), "")


def pair_key(messages: list) -> str:
    """Hash of the (description, code) pair, used to detect duplicate examples."""
    raw = get_text(messages, "user") + "\x00" + get_text(messages, "assistant")
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def clean_train(messages_list: list, paths: list, blocked_paths: set, blocked_keys: set):
    """Return (indices of the rows to keep, counts of removed rows by reason).

    A row is removed if (in this order of precedence):
      1. its (description, code) pair also appears in validation or test,
      2. its model_path (the CAD model) also appears in validation or test,
      3. it repeats an earlier (description, code) pair of the training data.
    """
    seen, kept, removed = set(), [], Counter()
    for i, (messages, path) in enumerate(zip(messages_list, paths)):
        key = pair_key(messages)
        if key in blocked_keys:
            removed["same_pair_as_validation_or_test"] += 1
        elif path in blocked_paths:
            removed["same_model_as_validation_or_test"] += 1
        elif key in seen:
            removed["duplicate_pair"] += 1
        else:
            seen.add(key)
            kept.append(i)
    return kept, dict(removed)


def numeric_shingles(text: str, n: int = 5) -> set:
    """Word n-grams of a text that contain at least one number (dimensions, positions)."""
    toks = TOKEN.findall(text.lower())
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)
            if any(t[0].isdigit() for t in toks[i:i + n])}


def leaks_benchmark(text: str, bench_shingles: set, n: int = 5) -> bool:
    """True if the text shares a numeric n-gram with a benchmark description."""
    toks = TOKEN.findall(text.lower())
    for i in range(len(toks) - n + 1):
        gram = tuple(toks[i:i + n])
        if gram in bench_shingles:
            return True
    return False