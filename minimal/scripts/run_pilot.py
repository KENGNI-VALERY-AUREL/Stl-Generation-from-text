import json
import time
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer


MINIMAL_DIR = Path(__file__).resolve().parents[1]

with open(MINIMAL_DIR / "configs" / "experiment.yaml", encoding="utf-8") as file:
    config = yaml.safe_load(file)

with open(MINIMAL_DIR / "data" / "dev_prompts.json", encoding="utf-8") as file:
    prompts = json.load(file)

model_name = config["model"]["base_id"]
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

print(f"Loading {model_name} on {device}...")
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    dtype=dtype,
)
model.to(device)
model.eval()

output_path = MINIMAL_DIR / "results" / "pilot_base_v6.jsonl"
output_path.parent.mkdir(parents=True, exist_ok=True)

with open(output_path, "w", encoding="utf-8") as output_file:
    for item in prompts:
        messages = [
    {"role": "system", "content": config["prompt"]["system_message"]},
    {"role": "user", "content": item["prompt"]},
    ]

        encoded = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )

        if not isinstance(encoded, torch.Tensor):
            encoded = encoded["input_ids"]

        input_ids = encoded.to(device)

        if device == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()
        with torch.inference_mode():
            generated_ids = model.generate(
                input_ids,
                max_new_tokens=config["generation"]["max_new_tokens"],
                do_sample=config["generation"]["do_sample"],
                pad_token_id=tokenizer.eos_token_id,
            )

        if device == "cuda":
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - start
        answer_ids = generated_ids[0, input_ids.shape[-1]:]
        answer = tokenizer.decode(answer_ids, skip_special_tokens=True)

        result = {
            "id": item["id"],
            "prompt": item["prompt"],
            "generated_code": answer,
            "generation_time_seconds": round(elapsed, 2),
            "new_tokens": len(answer_ids),
            "model": model_name,
            "device": device,
        }

        output_file.write(json.dumps(result, ensure_ascii=False) + "\n")
        print(f"\n--- {item['id']} ({elapsed:.1f}s) ---\n{answer}")

print(f"\nSaved pilot outputs to: {output_path}")