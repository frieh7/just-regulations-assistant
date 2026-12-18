# Memory estimates, written before training

Model `Qwen/Qwen3-1.7B`: 1,720,574,976 params (311,164,928 embedding, 1,409,286,144 in the linear projections, 123,904 in norms).
LoRA r=16, alpha=32, target `all-linear`: 17,432,576 trainable params (1.01% of the model).

| Run | Frozen base weights | LoRA weights + gradients + Adam | Activations (guess) | Estimated peak |
|---|---|---|---|---|
| LoRA (16-bit base) | 3.20 GB | 0.26 GB | ~1 GB | 4.5 GB |
| QLoRA (4-bit NF4 base) | 1.24 GB | 0.26 GB | ~1 GB | 2.5 GB |

Bytes per number: base fp16 = 2, base NF4 = 0.5 (the embedding and norms stay 16-bit in QLoRA), trainable = 16 (fp32 weight 4 + gradient 4 + Adam 8).
Expected saving with QLoRA: 2.0 GB, all of it in the frozen base weights; the trainable part is the same in both runs. QLoRA is expected to be slower, because the 4-bit weights are turned back into 16-bit at every step.
Measured values go in the cost table (torch.cuda.max_memory_allocated after each run).
