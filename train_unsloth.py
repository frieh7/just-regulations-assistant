"""Phase 3, Part B: repeat the QLoRA run with Unsloth, with every other setting unchanged.

    python train_unsloth.py                      # full run (same steps as the QLoRA run)
    python train_unsloth.py --max-steps 60       # smoke test
    python train_unsloth.py --push llm-course-just-plans/just-plans-unsloth

Same as `train_lora.py --mode qlora`: model, data, chat template, loss on the answer only, LoRA rank,
alpha, dropout, target modules, learning rate, warmup, scheduler, optimizer, batch 2 x 8, max_len, epochs
(so the same number of steps), seed, validation every 25 steps and the best checkpoint on val loss.
What Unsloth changes: its own 4-bit loading and kernels (FastLanguageModel) and its own gradient
checkpointing ("unsloth"). Those are exactly the speed and memory claims we are testing.
Unsloth must be imported before transformers and peft, so it is imported first.
Outputs: adapters/unsloth/, results/phase3/unsloth_cost.json, results/phase3/unsloth_loss_log.csv
"""
import unsloth  # noqa: F401  (must come first: it patches transformers and peft)
from unsloth import FastLanguageModel

import argparse
import csv
import json
import math
import os
import time

import torch
import yaml
from datasets import Dataset
from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments

from src.common import set_seed
from src.sft_data import encode_split, load_pairs

# ---------------- 0. command line and settings (the same config.yaml values as the QLoRA run) ----------------
parser = argparse.ArgumentParser()
parser.add_argument("--config", default="config.yaml")
parser.add_argument("--max-steps", type=int, default=-1, help="stop after N steps (smoke test)")
parser.add_argument("--push", help="Hub repo for the best adapter")
args = parser.parse_args()

config = yaml.safe_load(open(args.config, encoding="utf-8"))
phase3_config = config["phase3"]
train_config = phase3_config["train"]
lora_settings = phase3_config["lora"]
base_model_name = phase3_config["base_model"]
chat_template_kwargs = phase3_config.get("chat_template_kwargs") or {}
mode = "unsloth"
adapter_dir, results_dir = f"adapters/{mode}", "results/phase3"
os.makedirs(results_dir, exist_ok=True)
set_seed(train_config["seed"])

# ---------------- 1. the base model in 4-bit through Unsloth ----------------
torch.cuda.reset_peak_memory_stats()
model, tokenizer = FastLanguageModel.from_pretrained(
    base_model_name, max_seq_length=train_config["max_len"], load_in_4bit=True,
    dtype=torch.float16)                         # T4: fp16 compute, as in the QLoRA run
print(f"base model on GPU: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")

# ---------------- 2. data: identical to train_lora.py ----------------
sft_pairs = load_pairs(phase3_config["data_file"])
encoded = {split: encode_split(tokenizer, sft_pairs, split, config["system_prompt"], train_config["max_len"],
                               phase3_config["end_of_turn"], chat_template_kwargs)
           for split in ("train", "val")}
model_input_keys = ("input_ids", "attention_mask", "labels")
train_dataset, val_dataset = (
    Dataset.from_list([{key: example[key] for key in model_input_keys} for example in encoded[split]])
    for split in ("train", "val"))
print(f"train {len(train_dataset)} | val {len(val_dataset)} | "
      f"truncated {sum(example['truncated'] for example in encoded['train'])}")

# ---------------- 3. the LoRA adapter: same rank, alpha, dropout and the 7 linear layers ----------------
# "all-linear" in train_lora.py = these 7 projections in every layer (17,432,576 trainable parameters).
model = FastLanguageModel.get_peft_model(
    model, r=lora_settings["r"], lora_alpha=lora_settings["alpha"], lora_dropout=lora_settings["dropout"],
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    bias="none", use_gradient_checkpointing="unsloth", random_state=train_config["seed"])
model.print_trainable_parameters()
trainable_params = sum(param.numel() for param in model.parameters() if param.requires_grad)

# ---------------- 4. training: the same TrainingArguments as train_lora.py ----------------
effective_batch_size = train_config["per_device_batch_size"] * train_config["grad_accum_steps"]
steps_per_epoch = math.ceil(len(train_dataset) / effective_batch_size)
total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * train_config["epochs"]
warmup_steps = math.ceil(train_config["warmup_ratio"] * total_steps)
eval_steps = train_config["eval_steps"]
print(f"{steps_per_epoch} steps per epoch | {total_steps} steps | warmup {warmup_steps}")
training_args = TrainingArguments(
    output_dir=f"checkpoints/{mode}", seed=train_config["seed"], data_seed=train_config["seed"],
    num_train_epochs=train_config["epochs"], max_steps=args.max_steps,
    learning_rate=train_config["learning_rate"], warmup_steps=warmup_steps, lr_scheduler_type="cosine",
    optim="adamw_torch",
    per_device_train_batch_size=train_config["per_device_batch_size"],
    per_device_eval_batch_size=train_config["per_device_batch_size"],
    gradient_accumulation_steps=train_config["grad_accum_steps"],
    fp16=True, bf16=False,
    eval_strategy="steps", eval_steps=eval_steps, save_strategy="steps", save_steps=eval_steps,
    load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
    save_total_limit=2, logging_steps=5, report_to="none", remove_unused_columns=False)
trainer = Trainer(model=model, args=training_args, train_dataset=train_dataset, eval_dataset=val_dataset,
                  data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100))

torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()   # same as train_lora.py: the peak covers training only
start_time = time.perf_counter()
trainer.train()
torch.cuda.synchronize()
train_seconds = time.perf_counter() - start_time
peak_gpu_memory_gb = torch.cuda.max_memory_allocated() / 1024**3

# ---------------- 5. save the best adapter and the cost row ----------------
trainer.model.save_pretrained(adapter_dir)
tokenizer.save_pretrained(adapter_dir)
adapter_size_mb = sum(os.path.getsize(os.path.join(adapter_dir, name)) for name in os.listdir(adapter_dir)
                      if name.startswith("adapter_")) / 2**20
log_history = trainer.state.log_history
import importlib.metadata as md  # noqa: E402
cost = {"mode": mode, "base_model": base_model_name, "base_loading": "4-bit (Unsloth)",
        "gpu": torch.cuda.get_device_name(0), "trainable_params": trainable_params,
        "peak_gpu_memory_gb": peak_gpu_memory_gb, "train_time_min": train_seconds / 60,
        "steps": trainer.state.global_step, "adapter_size_mb": adapter_size_mb,
        "best_val_loss": trainer.state.best_metric, "best_checkpoint": trainer.state.best_model_checkpoint,
        "versions": {p: md.version(p) for p in ("unsloth", "torch", "transformers", "peft", "bitsandbytes")},
        "val_loss_by_step": {entry["step"]: entry["eval_loss"] for entry in log_history if "eval_loss" in entry}}
json.dump(cost, open(f"{results_dir}/{mode}_cost.json", "w"), indent=1)
with open(f"{results_dir}/{mode}_loss_log.csv", "w", newline="") as loss_file:
    writer = csv.writer(loss_file)
    writer.writerow(["type", "step", "loss"])
    writer.writerows([["train", entry["step"], entry["loss"]] for entry in log_history if "loss" in entry])
    writer.writerows([["val", entry["step"], entry["eval_loss"]] for entry in log_history if "eval_loss" in entry])
print(json.dumps({key: value for key, value in cost.items() if key != "val_loss_by_step"}, indent=1))

if args.push:
    trainer.model.push_to_hub(args.push, private=True)
    tokenizer.push_to_hub(args.push, private=True)
    print("pushed", args.push)
