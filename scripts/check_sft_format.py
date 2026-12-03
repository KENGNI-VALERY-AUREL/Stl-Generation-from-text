"""Test the SFT data pipeline on the high-quality training file (task E5).

Checks that the examples load, are formatted with Qwen's chat template, that the loss
covers only the assistant answer, and reports the token lengths.

Usage (from the repository root):
    python scripts/check_sft_format.py
    python scripts/check_sft_format.py --max-len 2048
"""
import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from src.sft_data import length_stats, pad_batch, tokenize_example
from src.utils import load_config

parser = argparse.ArgumentParser()
parser.add_argument("--file", default="cad_data_train_high.json")
parser.add_argument("--max-len", type=int, default=2048)
args = parser.parse_args()

cfg = load_config()
tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["name"])
path = hf_hub_download(cfg["data"]["dataset"], args.file, repo_type="dataset")
with open(path, encoding="utf-8") as f:
    text = f.read()
try:
    rows = json.loads(text)
except json.JSONDecodeError:
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
print(f"{args.file}: {len(rows)} examples (the project brief announces 8,177)")

lengths, reasons, usable = [], Counter(), []
for r in rows:
    ids, labels, reason = tokenize_example(tokenizer, r["messages"], args.max_len)
    if ids is not None:
        lengths.append(len(ids))
    if reason is None:
        usable.append((ids, labels))
    else:
        reasons[reason] += 1
print(f"Usable: {len(usable)} | rejected: {dict(reasons)}")
print("Token lengths:", length_stats(lengths))
for limit in (512, 1024, 2048, 4096):
    print(f"  longer than {limit}: {sum(n > limit for n in lengths)}")

# Visual check on the first usable example
ids, labels = usable[0]
prompt_part = tokenizer.decode([i for i, l in zip(ids, labels) if l == -100])
answer_part = tokenizer.decode([i for i, l in zip(ids, labels) if l != -100])
print("\n--- start of the prompt (no loss) ---\n" + prompt_part[:350])
print("\n--- start of the supervised answer ---\n" + answer_part[:200])
print("\n--- end of the supervised answer ---\n" + repr(answer_part[-60:]))

batch = pad_batch(usable[:4], tokenizer.pad_token_id)
print("\nBatch of 4 padded to length", len(batch["input_ids"][0]),
      "| supervised tokens per example:",
      [sum(l != -100 for l in labs) for labs in batch["labels"]])