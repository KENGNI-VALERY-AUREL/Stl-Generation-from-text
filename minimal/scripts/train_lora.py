import json
import time
from pathlib import Path

import torch
import yaml
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

MINIMAL_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = MINIMAL_DIR / "configs" / "experiment.yaml"
TRAIN_PATH = MINIMAL_DIR / "data" / "plate_sft_train.jsonl"
VAL_PATH = MINIMAL_DIR / "data" / "plate_sft_validation.jsonl"
ADAPTER_DIR = MINIMAL_DIR / "adapters" / "qwen_plate_lora"
CHECKPOINT_DIR = MINIMAL_DIR / "results" / "lora_checkpoints"
SUMMARY_PATH = MINIMAL_DIR / "results" / "lora_training_summary.json"

SEED = 42
MAX_LENGTH = 768


def read_jsonl(path):
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def get_ids(messages, tokenizer, add_generation_prompt):
    result = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
    )

    if hasattr(result, "keys") and "input_ids" in result:
        result = result["input_ids"]

    if isinstance(result, torch.Tensor):
        result = result.detach().cpu().tolist()
    elif hasattr(result, "tolist"):
        result = result.tolist()

    # Remove the batch dimension if the tokenizer returned one.
    if result and isinstance(result[0], list):
        result = result[0]

    return [int(token_id) for token_id in result]


def encode_records(records, system_message, tokenizer, label):
    encoded = []
    skipped = 0

    for row in records:
        prompt_messages = [
            {"role": "system", "content": system_message},
            row["messages"][0],
        ]
        full_messages = prompt_messages + [row["messages"][1]]

        prompt_ids = get_ids(prompt_messages, tokenizer, True)
        full_ids = get_ids(full_messages, tokenizer, False)

        if full_ids[:len(prompt_ids)] != prompt_ids:
            raise ValueError(
                "Chat-template prefix did not match the full conversation."
            )

        if len(full_ids) > MAX_LENGTH:
            skipped += 1
            continue

        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
        encoded.append({
            "input_ids": full_ids,
            "labels": labels,
        })

    print(f"{label}: encoded {len(encoded)}; skipped for length {skipped}")
    return Dataset.from_list(encoded)


def collate_batch(features):
    max_len = max(len(row["input_ids"]) for row in features)
    pad_id = tokenizer.pad_token_id

    input_ids = []
    attention_mask = []
    labels = []

    for row in features:
        pad_len = max_len - len(row["input_ids"])
        input_ids.append(row["input_ids"] + [pad_id] * pad_len)
        attention_mask.append([1] * len(row["input_ids"]) + [0] * pad_len)
        labels.append(row["labels"] + [-100] * pad_len)

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


with open(CONFIG_PATH, encoding="utf-8") as file:
    config = yaml.safe_load(file)

set_seed(SEED)
if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU not detected.")

model_name = config["model"]["base_id"]
system_message = config["prompt"]["system_message"]

tokenizer = AutoTokenizer.from_pretrained(model_name)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    dtype=torch.float16,
    use_kernels=False,
)
model.config.use_cache = False

lora_config = LoraConfig(
    task_type="CAUSAL_LM",
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
    bias="none",
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

train_records = read_jsonl(TRAIN_PATH)
val_records = read_jsonl(VAL_PATH)

train_dataset = encode_records(
    train_records, system_message, tokenizer, "Training"
)
val_dataset = encode_records(
    val_records, system_message, tokenizer, "Validation"
)


def collate(features):
    return collate_batch(features)


args = TrainingArguments(
    output_dir=str(CHECKPOINT_DIR),
    num_train_epochs=3,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=1e-4,
    warmup_steps=10,
    weight_decay=0.0,
    fp16=True,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    logging_steps=10,
    optim="adamw_torch",
    dataloader_num_workers=0,
    dataloader_pin_memory=False,
    remove_unused_columns=False,
    report_to="none",
    seed=SEED,
    use_liger_kernel=False,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=collate,
)

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
torch.cuda.reset_peak_memory_stats()
start = time.perf_counter()

train_result = trainer.train()
eval_result = trainer.evaluate()

elapsed = round(time.perf_counter() - start, 2)
peak_memory_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 3)

model.config.use_cache = True
trainer.save_model(str(ADAPTER_DIR))
tokenizer.save_pretrained(str(ADAPTER_DIR))

summary = {
    "base_model": model_name,
    "train_examples": len(train_dataset),
    "validation_examples": len(val_dataset),
    "epochs": 3,
    "lora_rank": 8,
    "learning_rate": 1e-4,
    "train_runtime_seconds": elapsed,
    "validation_loss": eval_result.get("eval_loss"),
    "peak_gpu_memory_gb": peak_memory_gb,
    "adapter_path": str(ADAPTER_DIR),
}
with open(SUMMARY_PATH, "w", encoding="utf-8") as file:
    json.dump(summary, file, indent=2)

print(json.dumps(summary, indent=2))