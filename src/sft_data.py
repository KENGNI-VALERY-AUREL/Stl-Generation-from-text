"""Formatting of CAD-Coder examples for SFT with Qwen's chat template. No heavy dependency."""
import statistics


def tokenize_example(tokenizer, messages: list, max_len: int = None):
    """Tokenize one (user, assistant) example; the loss covers the assistant answer only.

    Returns (input_ids, labels, reason). `reason` is None when the example is usable,
    otherwise "template" (unexpected template behaviour), "boundary" (prompt tokens are not
    a prefix of the full tokens) or "too_long" (ids and labels are still returned so that
    lengths can be counted). The prompt part is built exactly as at inference time
    (apply_chat_template with add_generation_prompt=True), so training and evaluation
    prompts are identical.
    """
    prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False,
                                           add_generation_prompt=True)
    # The template ends the answer with "<|im_end|>\n": drop the final newline
    full = tokenizer.apply_chat_template(messages, tokenize=False).rstrip("\n")
    if not full.startswith(prompt):
        return None, None, "template"
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    if full_ids[:len(prompt_ids)] != prompt_ids:
        return None, None, "boundary"
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    reason = "too_long" if max_len is not None and len(full_ids) > max_len else None
    return full_ids, labels, reason


def pad_batch(examples: list, pad_id: int) -> dict:
    """Right-pad a list of (input_ids, labels) pairs; returns plain Python lists."""
    longest = max(len(ids) for ids, _ in examples)
    out = {"input_ids": [], "attention_mask": [], "labels": []}
    for ids, labels in examples:
        pad = longest - len(ids)
        out["input_ids"].append(ids + [pad_id] * pad)
        out["attention_mask"].append([1] * len(ids) + [0] * pad)
        out["labels"].append(labels + [-100] * pad)
    return out


def length_stats(lengths: list) -> dict:
    """Median, 90th and 99th percentile and maximum of a list of token counts."""
    s = sorted(lengths)
    pick = lambda q: s[min(len(s) - 1, int(q * len(s)))]
    return {"median": statistics.median(s), "p90": pick(0.90), "p99": pick(0.99), "max": s[-1]}