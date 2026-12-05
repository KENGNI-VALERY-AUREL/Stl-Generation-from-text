"""LoRA fine-tuning of Qwen2.5-Coder-1.5B-Instruct on CAD-Coder (tasks I1 and I2).

- Loss on the assistant answer only, with Qwen's chat template (src/sft_data.py).
- Frozen base model in float16, LoRA adapters in float32, mixed precision (T4: no bfloat16).
- Gradient checkpointing; logits are computed only at supervised positions (saves memory).
- Micro-batches of similar length under a token budget, gradient accumulation.
- Validation loss on a fixed subset of the CAD-Coder validation split. The benchmark is
  never used here.
- A resume checkpoint is saved every --save-every steps (point --ckpt-dir to Google Drive).

Usage (on a GPU runtime, from the repository root):
    python train_lora.py --name smoke --limit 64 --val-n 32 --eval-every 5 --save-every 5
    python train_lora.py --name lora_high --source high            # pipeline test (task I2)
    python train_lora.py --name lora_main --source file --train-file data/train_subset.jsonl
    python train_lora.py --name lora_main ... --resume               # after an interruption
"""
import argparse
import json
import os
import random
import time

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.logger import CSVLogger
from src.sft_data import length_stats, pad_batch, tokenize_example
from src.train_utils import lr_factor, make_batches, make_groups
from src.utils import get_device, load_config, set_seed

parser = argparse.ArgumentParser()
parser.add_argument("--name", required=True, help="run name")
parser.add_argument("--source", choices=["high", "file"], default="high",
                    help="'high': the 8,177-example file of the brief; 'file': --train-file (jsonl)")
parser.add_argument("--train-file", default=None)
parser.add_argument("--limit", type=int, default=None, help="use only the first N training examples")
parser.add_argument("--val-n", type=int, default=300, help="validation examples (fixed subset)")
parser.add_argument("--max-len", type=int, default=2048)
parser.add_argument("--token-budget", type=int, default=4096, help="padded tokens per micro-batch")
parser.add_argument("--accum", type=int, default=4, help="micro-batches per optimizer step")
parser.add_argument("--epochs", type=int, default=1)
parser.add_argument("--lr", type=float, default=2e-4)
parser.add_argument("--rank", type=int, default=16)
parser.add_argument("--alpha", type=int, default=32)
parser.add_argument("--dropout", type=float, default=0.05)
parser.add_argument("--seed", type=int, default=None, help="training seed (default: config seed)")
parser.add_argument("--eval-every", type=int, default=50, help="optimizer steps between validations")
parser.add_argument("--save-every", type=int, default=50, help="optimizer steps between resume checkpoints")
parser.add_argument("--log-every", type=int, default=5)
parser.add_argument("--max-steps", type=int, default=None, help="stop early after N steps (tests)")
parser.add_argument("--resume", action="store_true")
parser.add_argument("--no-eval-at-start", action="store_true",
                    help="skip the validation done before training (loss of the untrained model)")
parser.add_argument("--out-dir", default=None, help="adapters (default: adapters/<name>)")
parser.add_argument("--ckpt-dir", default=None, help="resume checkpoint (default: checkpoints/<name>)")
args = parser.parse_args()

cfg = load_config()
seed = cfg["seed"] if args.seed is None else args.seed
set_seed(seed)
device = get_device()
if device != "cuda":
    raise SystemExit("No GPU found: switch the Colab runtime to a T4.")
out_dir = args.out_dir or f"adapters/{args.name}"
ckpt_dir = args.ckpt_dir or f"checkpoints/{args.name}"
ckpt_path = os.path.join(ckpt_dir, "last.pt")
os.makedirs(out_dir, exist_ok=True)
os.makedirs(ckpt_dir, exist_ok=True)
os.makedirs(cfg["results_dir"], exist_ok=True)


def load_rows(path: str) -> list:
    """Read a JSON file (list of rows) or a JSON-lines file."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def encode(rows: list, tokenizer, label: str):
    """Tokenize rows; return the usable (ids, labels) pairs and a report."""
    kept, rejected = [], {}
    all_lengths = []
    for r in rows:
        if "```" in r["messages"][-1]["content"]:       # fenced (chain-of-thought) targets
            rejected["fenced_target"] = rejected.get("fenced_target", 0) + 1
            continue
        ids, labels, reason = tokenize_example(tokenizer, r["messages"], args.max_len)
        if ids is not None:
            all_lengths.append(len(ids))
        if reason is None:
            kept.append((ids, labels))
        else:
            rejected[reason] = rejected.get(reason, 0) + 1
    print(f"{label}: {len(rows)} rows -> {len(kept)} usable | rejected: {rejected} | "
          f"tokens: {length_stats(all_lengths)}")
    return kept, rejected, length_stats(all_lengths)


# ------------------------------------------------------------------ data
repo = cfg["data"]["dataset"]
tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["name"])
if args.source == "high":
    train_rows = load_rows(hf_hub_download(repo, "cad_data_train_high.json", repo_type="dataset"))
else:
    train_rows = load_rows(args.train_file)
if args.limit:
    train_rows = train_rows[:args.limit]
val_rows = load_rows(hf_hub_download(repo, "cad_data_validation.json", repo_type="dataset"))
# Same validation subset for every run (fixed seed from the config, not the training seed)
val_rows = random.Random(cfg["seed"]).sample(val_rows, min(args.val_n, len(val_rows)))

train, train_rejected, train_len = encode(train_rows, tokenizer, "train")
val, _, _ = encode(val_rows, tokenizer, "validation")
train_lengths = [len(ids) for ids, _ in train]
sup_counts = [sum(l != -100 for l in labels) for _, labels in train]

# ------------------------------------------------------------------ model
base = AutoModelForCausalLM.from_pretrained(cfg["model"]["name"], dtype=torch.float16).to(device)
base.config.use_cache = False
base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
base.enable_input_require_grads()
lora_cfg = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout, bias="none",
                      task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(base, lora_cfg)
model.print_trainable_parameters()
inner = model.get_base_model()          # the Qwen model with the LoRA layers inserted
n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
epoch_groups = [make_groups(make_batches(train_lengths, args.token_budget, seed, e), args.accum)
                for e in range(args.epochs)]
total_steps = sum(len(g) for g in epoch_groups)
warmup = max(10, int(0.03 * total_steps))
scheduler = torch.optim.lr_scheduler.LambdaLR(
    optimizer, lambda s: lr_factor(s, total_steps, warmup))
scaler = torch.amp.GradScaler("cuda")
print(f"{len(train)} examples, {total_steps} optimizer steps over {args.epochs} epoch(s), warmup {warmup}")


def batch_loss_sum(examples):
    """Summed cross-entropy over the supervised tokens of a micro-batch, and their number."""
    batch = pad_batch(examples, tokenizer.pad_token_id)
    input_ids = torch.tensor(batch["input_ids"], device=device)
    attention = torch.tensor(batch["attention_mask"], device=device)
    labels = torch.tensor(batch["labels"], device=device)
    with torch.autocast("cuda", dtype=torch.float16):
        hidden = inner.model(input_ids=input_ids, attention_mask=attention).last_hidden_state
        shift = labels[:, 1:]
        mask = shift != -100
        logits = inner.lm_head(hidden[:, :-1][mask])     # only at supervised positions
    return F.cross_entropy(logits.float(), shift[mask], reduction="sum"), int(mask.sum())


@torch.no_grad()
def validate() -> float:
    """Mean loss per supervised token on the validation subset."""
    model.eval()
    lengths = [len(ids) for ids, _ in val]
    total, count = 0.0, 0
    for batch in make_batches(lengths, args.token_budget, 0, 0):
        loss_sum, n = batch_loss_sum([val[i] for i in batch])
        total += loss_sum.item()
        count += n
    model.train()
    return total / count


# ------------------------------------------------------------------ resume
start_loss = None
step, start_epoch, start_group = 0, 0, 0
best_val, best_step, tokens_seen, sup_seen, train_time = float("inf"), 0, 0, 0, 0.0
if args.resume and os.path.exists(ckpt_path):
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    set_peft_model_state_dict(model, state["lora"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    step, start_epoch, start_group = state["step"], state["epoch"], state["group"]
    best_val, best_step = state["best_val"], state["best_step"]
    tokens_seen, sup_seen, train_time = state["tokens_seen"], state["sup_seen"], state["train_time"]
    print(f"Resumed at step {step} (epoch {start_epoch}, group {start_group})")

logger = CSVLogger(os.path.join(cfg["results_dir"], f"{args.name}_train_log.csv"),
                   ["step", "epoch", "train_loss", "val_loss", "lr", "tokens_per_s", "peak_mem_gb"],
                   append=args.resume)


def save_checkpoint(epoch, group):
    """Atomic resume checkpoint (LoRA weights, optimizer, scheduler, scaler, counters)."""
    state = {"lora": get_peft_model_state_dict(model), "optimizer": optimizer.state_dict(),
             "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
             "step": step, "epoch": epoch, "group": group, "best_val": best_val,
             "best_step": best_step, "tokens_seen": tokens_seen, "sup_seen": sup_seen,
             "train_time": train_time}
    torch.save(state, ckpt_path + ".tmp")
    os.replace(ckpt_path + ".tmp", ckpt_path)


def run_validation(epoch, keep=True):
    """Validate, log, and (if keep) save the adapter when the validation loss is the lowest."""
    global best_val, best_step
    val_loss = validate()
    peak = torch.cuda.max_memory_allocated() / 1e9
    logger.log({"step": step, "epoch": epoch + 1, "train_loss": "", "val_loss": round(val_loss, 4),
                "lr": "", "tokens_per_s": "", "peak_mem_gb": round(peak, 2)})
    print(f"step {step}: validation loss {val_loss:.4f} (best {min(best_val, val_loss):.4f})")
    if keep and val_loss < best_val:
        best_val, best_step = val_loss, step
        model.save_pretrained(os.path.join(out_dir, "best"))
    return val_loss


# ------------------------------------------------------------------ training
torch.cuda.reset_peak_memory_stats()
model.train()
if step == 0 and not args.no_eval_at_start:
    start_loss = run_validation(0, keep=False)       # reference: the untrained model (LoRA starts at zero)
stop = False
for epoch in range(start_epoch, args.epochs):
    groups = epoch_groups[epoch]
    for g_idx in range(start_group if epoch == start_epoch else 0, len(groups)):
        group = groups[g_idx]
        t0 = time.time()
        group_sup = sum(sup_counts[i] for b in group for i in b)   # normalizes the whole step
        loss_total = 0.0
        for b in group:
            loss_sum, _ = batch_loss_sum([train[i] for i in b])
            scaler.scale(loss_sum / group_sup).backward()
            loss_total += loss_sum.item()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        step += 1
        train_time += time.time() - t0
        tokens_seen += sum(train_lengths[i] for b in group for i in b)
        sup_seen += group_sup
        if step % args.log_every == 0 or step == 1:
            peak = torch.cuda.max_memory_allocated() / 1e9
            logger.log({"step": step, "epoch": epoch + 1, "train_loss": round(loss_total / group_sup, 4),
                        "val_loss": "", "lr": f"{scheduler.get_last_lr()[0]:.2e}",
                        "tokens_per_s": round(tokens_seen / train_time), "peak_mem_gb": round(peak, 2)})
            print(f"step {step}/{total_steps} | loss {loss_total / group_sup:.4f} | "
                  f"{tokens_seen / train_time:.0f} tokens/s | peak {peak:.2f} GB")
        if step % args.eval_every == 0:
            run_validation(epoch)
        if step % args.save_every == 0:
            save_checkpoint(epoch, g_idx + 1)
        if args.max_steps and step >= args.max_steps:
            stop = True
            break
    if stop:
        break
    start_group = 0
    run_validation(epoch)                 # end of epoch
    save_checkpoint(epoch + 1, 0)

if stop and step > 0:                     # stopped early with --max-steps: validate and keep a checkpoint
    run_validation(epoch)
    save_checkpoint(epoch, g_idx + 1)

# ------------------------------------------------------------------ outputs
from importlib import metadata

summary = {
    "name": args.name, "args": vars(args), "seed": seed, "steps": step, "total_steps": total_steps,
    "n_train": len(train), "n_val": len(val), "train_rejected": train_rejected,
    "train_token_lengths": train_len, "trainable_parameters": n_trainable,
    "best_val_loss": best_val, "best_step": best_step,
    "val_loss_before_training": start_loss,
    "train_time_s": train_time, "tokens_per_s": tokens_seen / max(train_time, 1e-9),
    "supervised_tokens_per_s": sup_seen / max(train_time, 1e-9),
    "peak_gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
    "device": torch.cuda.get_device_name(0),
    "versions": {n: metadata.version(n) for n in ("torch", "transformers", "peft")},
}
model.save_pretrained(os.path.join(out_dir, "last"))
with open(os.path.join(out_dir, "training_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
with open(os.path.join(cfg["results_dir"], f"{args.name}_train_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
print(f"\nDone: {step} steps in {train_time / 60:.1f} min | {summary['tokens_per_s']:.0f} tokens/s | "
      f"peak {summary['peak_gpu_mem_gb']:.2f} GB | best validation loss {best_val:.4f} at step {best_step}")
print(f"Best adapter: {out_dir}/best")