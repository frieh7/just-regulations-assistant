"""Phase 3, Part A: fine-tune Qwen3-1.7B on the SFT pairs with LoRA (16-bit base) or QLoRA (4-bit base).

    python train_lora.py --mode lora                    # base model in fp16
    python train_lora.py --mode qlora                   # base model in 4-bit NF4
    python train_lora.py --mode qlora --max-steps 60    # smoke test: loss falls? memory fits?

The two runs share everything (data, chat template, LoRA settings, learning rate, batch, steps,
seed, gradient checkpointing); the ONLY difference is how the frozen base model is loaded.
Settings: config.yaml -> phase3. Outputs:
    adapters/<mode>/                          the adapter with the lowest validation loss
    results/phase3/<mode>_cost.json           trainable params, peak memory, time, adapter size, best val loss
    results/phase3/<mode>_loss_log.csv        train and validation loss per step
"""
import argparse
import csv
import json
import math
import os
import time

import torch
import yaml
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, DataCollatorForSeq2Seq,
                          Trainer, TrainingArguments)

from src.common import set_seed
from src.sft_data import encode_split, load_pairs

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["lora", "qlora"], required=True)
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--base", help="base model (default: phase3.base_model)")
ap.add_argument("--max-steps", type=int, default=-1, help="stop after N steps (smoke test)")
ap.add_argument("--eval-steps", type=int, help="validation every N steps (default: phase3.train.eval_steps)")
ap.add_argument("--push", help="Hub repo for the best adapter, e.g. llm-course-just-plans/just-plans-lora")
a = ap.parse_args()

cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
p3, T, L = cfg["phase3"], cfg["phase3"]["train"], cfg["phase3"]["lora"]
base = a.base or p3["base_model"]
kw = p3.get("chat_template_kwargs") or {}
out_dir, res_dir = f"adapters/{a.mode}", "results/phase3"
os.makedirs(res_dir, exist_ok=True)
set_seed(T["seed"])
gpu = torch.cuda.is_available()

# ---------------- 1. data: chat template, loss on the answer only ----------------
tok = AutoTokenizer.from_pretrained(base)
rows = load_pairs(p3["data_file"])
enc = {s: encode_split(tok, rows, s, cfg["system_prompt"], T["max_len"], p3["end_of_turn"], kw)
       for s in ("train", "val")}
keep = ("input_ids", "attention_mask", "labels")
train_ds, val_ds = (Dataset.from_list([{k: e[k] for k in keep} for e in enc[s]]) for s in ("train", "val"))
print(f"train {len(train_ds)} | val {len(val_ds)} | truncated {sum(e['truncated'] for e in enc['train'])}")

# ---------------- 2. the frozen base model: the only difference between the runs ----------------
if a.mode == "qlora":
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(base, quantization_config=quant, dtype=torch.float16,
                                                 device_map={"": 0})
else:
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float16 if gpu else torch.float32)
    model.to("cuda" if gpu else "cpu")
model.config.use_cache = False                  # no generation cache while training
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()              # needed by gradient checkpointing with a frozen embedding

# ---------------- 3. the LoRA adapter (identical for both runs) ----------------
model = get_peft_model(model, LoraConfig(r=L["r"], lora_alpha=L["alpha"], lora_dropout=L["dropout"],
                                         target_modules=L["target_modules"], task_type="CAUSAL_LM"))
model.print_trainable_parameters()
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

# ---------------- 4. training: validation loss every eval_steps, keep the best checkpoint ----------------
eval_steps = a.eval_steps or T["eval_steps"]
steps_per_epoch = math.ceil(len(train_ds) / (T["per_device_batch_size"] * T["grad_accum_steps"]))
total_steps = a.max_steps if a.max_steps > 0 else steps_per_epoch * T["epochs"]
warmup_steps = math.ceil(T["warmup_ratio"] * total_steps)        # 10% warmup, as whole steps
print(f"{steps_per_epoch} steps per epoch | {total_steps} steps | warmup {warmup_steps}")
args = TrainingArguments(
    output_dir=f"checkpoints/{a.mode}", seed=T["seed"], data_seed=T["seed"],
    num_train_epochs=T["epochs"], max_steps=a.max_steps,
    learning_rate=T["learning_rate"], warmup_steps=warmup_steps, lr_scheduler_type="cosine", optim="adamw_torch",
    per_device_train_batch_size=T["per_device_batch_size"], per_device_eval_batch_size=T["per_device_batch_size"],
    gradient_accumulation_steps=T["grad_accum_steps"],
    fp16=T["fp16"] and gpu, bf16=False,
    eval_strategy="steps", eval_steps=eval_steps, save_strategy="steps", save_steps=eval_steps,
    load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
    save_total_limit=2, logging_steps=5, report_to="none", remove_unused_columns=False,
)
trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                  data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))

if gpu:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()        # the peak we report belongs to this run only
t0 = time.perf_counter()
trainer.train()
if gpu:
    torch.cuda.synchronize()
train_seconds = time.perf_counter() - t0
peak_gb = torch.cuda.max_memory_allocated() / 1024**3 if gpu else None

# ---------------- 5. save the best adapter and the cost row ----------------
trainer.model.save_pretrained(out_dir)          # best checkpoint (load_best_model_at_end)
tok.save_pretrained(out_dir)
adapter_mb = sum(os.path.getsize(os.path.join(out_dir, f)) for f in os.listdir(out_dir)
                 if f.startswith("adapter_")) / 2**20
logs = trainer.state.log_history
cost = {"mode": a.mode, "base_model": base, "base_loading": "4-bit NF4" if a.mode == "qlora" else "fp16",
        "gpu": torch.cuda.get_device_name(0) if gpu else "cpu",
        "trainable_params": trainable_params, "peak_gpu_memory_gb": peak_gb,
        "train_time_min": train_seconds / 60, "steps": trainer.state.global_step,
        "adapter_size_mb": adapter_mb, "best_val_loss": trainer.state.best_metric,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "val_loss_by_step": {e["step"]: e["eval_loss"] for e in logs if "eval_loss" in e}}
json.dump(cost, open(f"{res_dir}/{a.mode}_cost.json", "w"), indent=1)
with open(f"{res_dir}/{a.mode}_loss_log.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["type", "step", "loss"])
    w.writerows([["train", e["step"], e["loss"]] for e in logs if "loss" in e])
    w.writerows([["val", e["step"], e["eval_loss"]] for e in logs if "eval_loss" in e])
print(json.dumps({k: v for k, v in cost.items() if k != "val_loss_by_step"}, indent=1))

if a.push:
    trainer.model.push_to_hub(a.push, private=True)
    tok.push_to_hub(a.push, private=True)
    print("pushed", a.push)
