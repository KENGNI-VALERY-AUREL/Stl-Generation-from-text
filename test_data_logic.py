"""Unit tests of the data helpers (no GPU, no CadQuery, no download needed)."""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataprep import clean_train, leaks_benchmark, numeric_shingles, pair_key
from src.sft_data import length_stats, pad_batch, tokenize_example


def ex(user, code):
    return [{"role": "user", "content": user}, {"role": "assistant", "content": code}]


# ---- cleaning: duplicates and leakage with validation/test
train = [ex("d1", "c1"), ex("d1", "c1"), ex("d2", "c2"), ex("d3", "c3"), ex("d4", "c4")]
paths = ["m1", "m1", "m2", "m3", "m4"]
val = [ex("d3", "c3")]                        # same pair as train row 3
blocked_keys = {pair_key(m) for m in val}
blocked_paths = {"m4"}                        # same CAD model as train row 4
kept, removed = clean_train(train, paths, blocked_paths, blocked_keys)
assert kept == [0, 2], kept
assert removed == {"duplicate_pair": 1, "same_pair_as_validation_or_test": 1,
                   "same_model_as_validation_or_test": 1}, removed

# ---- benchmark leakage: numeric word n-grams
bench = numeric_shingles("Make a 51 x 23 x 3 mm rectangular plate with two holes")
assert leaks_benchmark("please make a 51 x 23 x 3 mm rectangular plate now", bench)
assert not leaks_benchmark("the sketch has lines from 0.75 to 0.0597 in the plane", bench)
assert not leaks_benchmark("make a rectangular plate with two holes", bench)  # no number

# ---- SFT formatting with a fake tokenizer that mimics Qwen's chat template
SPECIAL = re.compile(r"<\|im_start\|>|<\|im_end\|>")


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        for m in messages:
            text += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
        return text + ("<|im_start|>assistant\n" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        ids, pos = [], 0
        for m in SPECIAL.finditer(text):
            ids += [ord(c) for c in text[pos:m.start()]]
            ids.append(1000 if m.group() == "<|im_start|>" else 1001)
            pos = m.end()
        ids += [ord(c) for c in text[pos:]]
        return {"input_ids": ids}


tok = FakeTokenizer()
ids, labels, reason = tokenize_example(tok, ex("make a plate", "import cadquery as cq"), max_len=500)
assert reason is None
supervised = [i for i, l in zip(ids, labels) if l != -100]
assert "".join(chr(i) for i in supervised[:-1]) == "import cadquery as cq", "loss must start at the code"
assert supervised[-1] == 1001, "the answer must end with the end-of-turn token"
assert labels[:5] == [-100] * 5 and len(ids) == len(labels)
assert tokenize_example(tok, ex("make a plate", "x" * 600), max_len=500)[2] == "too_long"

batch = pad_batch([([1, 2, 3], [-100, 2, 3]), ([4, 5], [-100, 5])], pad_id=0)
assert batch["input_ids"] == [[1, 2, 3], [4, 5, 0]]
assert batch["attention_mask"] == [[1, 1, 1], [1, 1, 0]]
assert batch["labels"] == [[-100, 2, 3], [-100, 5, -100]]
assert length_stats(list(range(1, 101)))["p90"] == 91

print("All data-logic tests passed.")