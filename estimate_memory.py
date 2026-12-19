"""Phase 3, Part A Step 4: estimate the GPU memory (VRAM) of the LoRA and QLoRA runs BEFORE training.

    python estimate_memory.py          # writes results/phase3/memory_estimates.md

Every size is read from the model's config, from the model built on the "meta" device (shapes
only, no weights downloaded) and from peft with the LoRA settings in config.yaml. The only
constants are bytes per number and a rough guess for activations, which the 60-step smoke test
measures.
"""
import argparse

import torch
import yaml
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM

GB = 1024 ** 3
FP16_BYTES = 2            # 16-bit base weights (LoRA run)
NF4_BYTES = 0.5           # 4-bit NF4 base weights (QLoRA run), quantization constants ignored
TRAIN_BYTES = 4 + 4 + 8   # each trainable LoRA param: fp32 weight + gradient + Adam's 2 states
ACTIVATIONS_GUESS_GB = 1  # depends on batch and sequence length: measured in the smoke test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out", default="results/phase3/memory_estimates.md")
    a = ap.parse_args()
    p3 = yaml.safe_load(open(a.config, encoding="utf-8"))["phase3"]
    L = p3["lora"]

    config = AutoConfig.from_pretrained(p3["base_model"])
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)
    total_params = sum(p.numel() for p in model.parameters())
    embedding_params = model.get_input_embeddings().weight.numel()   # tied: also the output layer
    norm_params = sum(p.numel() for n, p in model.named_parameters() if "norm" in n)
    linear_params = total_params - embedding_params - norm_params    # the projections that NF4 quantizes

    peft_model = get_peft_model(model, LoraConfig(r=L["r"], lora_alpha=L["alpha"], lora_dropout=L["dropout"],
                                                  target_modules=L["target_modules"], task_type="CAUSAL_LM"))
    lora_trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)

    lora_base = total_params * FP16_BYTES
    qlora_base = linear_params * NF4_BYTES + (embedding_params + norm_params) * FP16_BYTES
    lora_training = lora_trainable_params * TRAIN_BYTES
    activations = ACTIVATIONS_GUESS_GB * GB
    rows = [("LoRA (16-bit base)", lora_base), ("QLoRA (4-bit NF4 base)", qlora_base)]

    lines = [
        "# Memory estimates, written before training",
        "",
        f"Model `{p3['base_model']}`: {total_params:,} params ({embedding_params:,} embedding, "
        f"{linear_params:,} in the linear projections, {norm_params:,} in norms).",
        f"LoRA r={L['r']}, alpha={L['alpha']}, target `{L['target_modules']}`: "
        f"{lora_trainable_params:,} trainable params "
        f"({100 * lora_trainable_params / total_params:.2f}% of the model).",
        "",
        "| Run | Frozen base weights | LoRA weights + gradients + Adam | Activations (guess) | Estimated peak |",
        "|---|---|---|---|---|",
    ]
    for name, base in rows:
        lines.append(f"| {name} | {base / GB:.2f} GB | {lora_training / GB:.2f} GB | "
                     f"~{ACTIVATIONS_GUESS_GB} GB | {(base + lora_training + activations) / GB:.1f} GB |")
    lines += [
        "",
        f"Bytes per number: base fp16 = {FP16_BYTES}, base NF4 = {NF4_BYTES} (the embedding and norms stay "
        f"16-bit in QLoRA), trainable = {TRAIN_BYTES} (fp32 weight 4 + gradient 4 + Adam 8).",
        f"Expected saving with QLoRA: {(lora_base - qlora_base) / GB:.1f} GB, all of it in the frozen base "
        "weights; the trainable part is the same in both runs. QLoRA is expected to be slower, because the "
        "4-bit weights are turned back into 16-bit at every step.",
        "Measured values go in the cost table (torch.cuda.max_memory_allocated after each run).",
    ]
    open(a.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
