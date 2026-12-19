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

# ---------------- 0. command line and settings ----------------
parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["lora", "qlora"], required=True)
parser.add_argument("--config", default="config.yaml")
parser.add_argument("--base", help="base model (default: phase3.base_model)")
parser.add_argument("--max-steps", type=int, default=-1, help="stop after N steps (smoke test)")
parser.add_argument("--eval-steps", type=int, help="validation every N steps (default: phase3.train.eval_steps)")
parser.add_argument("--push", help="Hub repo for the best adapter, e.g. llm-course-just-plans/just-plans-lora")
args = parser.parse_args()

# Every training setting comes from config.yaml, so both runs read exactly the same values.
config = yaml.safe_load(open(args.config, encoding="utf-8"))
phase3_config = config["phase3"]
train_config = phase3_config["train"]
lora_settings = phase3_config["lora"]
base_model_name = args.base or phase3_config["base_model"]
chat_template_kwargs = phase3_config.get("chat_template_kwargs") or {}   # {"enable_thinking": False} for Qwen3
adapter_dir, results_dir = f"adapters/{args.mode}", "results/phase3"
os.makedirs(results_dir, exist_ok=True)
set_seed(train_config["seed"])    # same seed for LoRA and QLoRA: same LoRA init, same data order
has_gpu = torch.cuda.is_available()

# ---------------- 1. data: the model's own chat template, loss on the answer only ----------------
tokenizer = AutoTokenizer.from_pretrained(base_model_name)
sft_pairs = load_pairs(phase3_config["data_file"])
# encode_split (src/sft_data.py) builds [system, user, assistant] messages, renders them with the
# model's chat template, and sets the label of every prompt token to -100. The loss ignores -100,
# so the model is trained only to produce the answer and its end token <|im_end|>, not to repeat
# the system prompt or the question.
encoded = {split: encode_split(tokenizer, sft_pairs, split, config["system_prompt"], train_config["max_len"],
                               phase3_config["end_of_turn"], chat_template_kwargs)
           for split in ("train", "val")}
model_input_keys = ("input_ids", "attention_mask", "labels")
train_dataset, val_dataset = (
    Dataset.from_list([{key: example[key] for key in model_input_keys} for example in encoded[split]])
    for split in ("train", "val"))
num_truncated = sum(example["truncated"] for example in encoded["train"])   # should be 0 (max 279 tokens < 512)
print(f"train {len(train_dataset)} | val {len(val_dataset)} | truncated {num_truncated}")

# ---------------- 2. the frozen base model: the ONLY difference between the two runs ----------------
# Only ONE branch runs, chosen by --mode. LoRA and QLoRA are two separate runs of this script.
if args.mode == "lora":
    # LoRA: the frozen base model in 16-bit. fp16, not bf16, because the Kaggle T4 has no bf16 support.
    model = AutoModelForCausalLM.from_pretrained(base_model_name, dtype=torch.float16 if has_gpu else torch.float32)
    model.to("cuda" if has_gpu else "cpu")
elif args.mode == "qlora":
    # QLoRA: the frozen base model in 4-bit NF4 (about 0.5 byte per weight instead of 2).
    # compute_dtype=float16: the 4-bit weights are turned back into fp16 for every calculation,
    # which saves memory but costs time.
    quantization_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                             bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(base_model_name, quantization_config=quantization_config,
                                                 dtype=torch.float16, device_map={"": 0})   # all on GPU 0

# Everything below is identical for both runs.
model.config.use_cache = False    # the key/value cache only speeds up generation; training does not use it
# Gradient checkpointing: keep only some activations in memory and recompute the rest during the
# backward pass. Less VRAM, a little slower. Turned on in BOTH runs so the comparison stays fair.
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
# With a frozen embedding layer nothing at the start of the network needs a gradient, and gradient
# checkpointing would then skip the backward pass. This line makes the embedding output require one.
model.enable_input_require_grads()

# ---------------- 3. the LoRA adapter (identical for both runs) ----------------
# Next to each target matrix W, LoRA adds two small trainable matrices B (out x r) and A (r x in).
# The layer then computes W x + (alpha / r) * B A x. W stays frozen; only A and B are trained.
lora_config = LoraConfig(
    r=lora_settings["r"],                            # rank 16: width of A and B
    lora_alpha=lora_settings["alpha"],               # 32: the adapter's output is scaled by alpha / r = 2
    lora_dropout=lora_settings["dropout"],           # 0.05: drop 5% of the adapter's inputs to reduce memorizing
    target_modules=lora_settings["target_modules"],  # all-linear: q,k,v,o,gate,up,down in all 28 layers
    task_type="CAUSAL_LM")
model = get_peft_model(model, lora_config)           # freezes the base model and adds the adapter
model.print_trainable_parameters()                   # expected: 17,432,576 trainable (about 1%)
trainable_params = sum(param.numel() for param in model.parameters() if param.requires_grad)

# ---------------- 4. training ----------------
eval_steps = args.eval_steps or train_config["eval_steps"]
# The T4 fits 2 examples at a time; adding up gradients over 8 batches before each update gives
# the effective batch of 16 that the brief asks for.
effective_batch_size = train_config["per_device_batch_size"] * train_config["grad_accum_steps"]
steps_per_epoch = math.ceil(len(train_dataset) / effective_batch_size)          # 1738 / 16 -> 109
total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * train_config["epochs"]
# Warmup: the learning rate climbs from 0 to its full value over the first 10% of the steps, so
# the first updates (when the adapter is still random) are small. Computed as whole steps so it
# works the same in every transformers version.
warmup_steps = math.ceil(train_config["warmup_ratio"] * total_steps)
print(f"{steps_per_epoch} steps per epoch | {total_steps} steps | warmup {warmup_steps}")
training_args = TrainingArguments(
    output_dir=f"checkpoints/{args.mode}", seed=train_config["seed"], data_seed=train_config["seed"],
    num_train_epochs=train_config["epochs"], max_steps=args.max_steps,   # max_steps > 0 overrides epochs
    learning_rate=train_config["learning_rate"], warmup_steps=warmup_steps,
    lr_scheduler_type="cosine",      # after warmup the learning rate falls smoothly towards 0
    optim="adamw_torch",             # fixed explicitly so both runs (and Unsloth) use the same optimizer
    per_device_train_batch_size=train_config["per_device_batch_size"],
    per_device_eval_batch_size=train_config["per_device_batch_size"],
    gradient_accumulation_steps=train_config["grad_accum_steps"],
    fp16=train_config["fp16"] and has_gpu, bf16=False,                   # T4: fp16 mixed precision, no bf16
    # Validation loss on the 192 held-out pairs every eval_steps, and a checkpoint at the same steps.
    eval_strategy="steps", eval_steps=eval_steps, save_strategy="steps", save_steps=eval_steps,
    # At the end, reload the checkpoint with the LOWEST validation loss, not the last one (brief).
    load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
    save_total_limit=2,              # keep only the best and the latest checkpoint on disk
    logging_steps=5, report_to="none",
    remove_unused_columns=False,     # our dataset already has exactly the columns the model needs
)
trainer = Trainer(model=model, args=training_args, train_dataset=train_dataset, eval_dataset=val_dataset,
                  # pads each batch to its longest example; padded label positions get -100 (no loss)
                  data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100))

if has_gpu:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()        # so the peak we report belongs to this run only
start_time = time.perf_counter()
trainer.train()
if has_gpu:
    torch.cuda.synchronize()                    # wait for the GPU to finish before stopping the clock
train_seconds = time.perf_counter() - start_time
peak_gpu_memory_gb = torch.cuda.max_memory_allocated() / 1024**3 if has_gpu else None

# ---------------- 5. save the best adapter and the cost row for the report ----------------
trainer.model.save_pretrained(adapter_dir)      # the best checkpoint, thanks to load_best_model_at_end
tokenizer.save_pretrained(adapter_dir)
adapter_size_mb = sum(os.path.getsize(os.path.join(adapter_dir, name)) for name in os.listdir(adapter_dir)
                      if name.startswith("adapter_")) / 2**20
log_history = trainer.state.log_history
# One row of the cost table in the brief: trainable params, peak memory, time, adapter size, best val loss.
cost = {"mode": args.mode, "base_model": base_model_name,
        "base_loading": "4-bit NF4" if args.mode == "qlora" else "fp16",
        "gpu": torch.cuda.get_device_name(0) if has_gpu else "cpu",
        "trainable_params": trainable_params, "peak_gpu_memory_gb": peak_gpu_memory_gb,
        "train_time_min": train_seconds / 60, "steps": trainer.state.global_step,
        "adapter_size_mb": adapter_size_mb, "best_val_loss": trainer.state.best_metric,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "val_loss_by_step": {entry["step"]: entry["eval_loss"] for entry in log_history if "eval_loss" in entry}}
json.dump(cost, open(f"{results_dir}/{args.mode}_cost.json", "w"), indent=1)
# Loss log for the loss-curve figure in the report.
with open(f"{results_dir}/{args.mode}_loss_log.csv", "w", newline="") as loss_file:
    writer = csv.writer(loss_file)
    writer.writerow(["type", "step", "loss"])
    writer.writerows([["train", entry["step"], entry["loss"]] for entry in log_history if "loss" in entry])
    writer.writerows([["val", entry["step"], entry["eval_loss"]] for entry in log_history if "eval_loss" in entry])
print(json.dumps({key: value for key, value in cost.items() if key != "val_loss_by_step"}, indent=1))

if args.push:   # the token comes from the environment (Kaggle Secrets -> HF_TOKEN), never from the code
    trainer.model.push_to_hub(args.push, private=True)
    tokenizer.push_to_hub(args.push, private=True)
    print("pushed", args.push)
