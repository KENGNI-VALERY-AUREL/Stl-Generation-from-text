import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model(name: str, device: str = "cuda", adapter_path: str = None, merge: bool = False):
    """Load Qwen (and optionally a LoRA adapter, merged into the weights if merge=True)."""
    tokenizer = AutoTokenizer.from_pretrained(name)
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)
        if merge:
            model = model.merge_and_unload()     # no adapter overhead at generation time
    model.to(device)
    model.eval()
    return model, tokenizer

def generate_one(model, tokenizer, messages: list, gen_cfg: dict, device: str) -> dict:
    """Generate one answer (batch size 1, so the time is the time of one prompt)."""
    prompt = tokenizer.apply_chat_template(messages, tokenize=False,
                                           add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.time()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=gen_cfg["max_new_tokens"],
            do_sample=gen_cfg["do_sample"],
            temperature=None, top_p=None, top_k=None,  # ignore Qwen's sampling defaults
            repetition_penalty=gen_cfg["repetition_penalty"],
        )
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.time() - start
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return {"text": tokenizer.decode(new_tokens, skip_special_tokens=True),
            "gen_time_s": elapsed, "n_new_tokens": len(new_tokens)}