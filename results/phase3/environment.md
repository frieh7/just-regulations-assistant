# Training environment (Kaggle)

Recorded 2026-12-18 from the Kaggle notebook used for the Phase 3 training runs.

| Item | Value |
|---|---|
| Accelerator | Kaggle "GPU T4 x2"; only GPU 0 is used (`CUDA_VISIBLE_DEVICES=0`) so peak memory and time are per run on one GPU |
| GPU | Tesla T4, 15,360 MiB (14.6 GB usable in torch), compute capability (7, 5): no native bf16, so training uses fp16 |
| NVIDIA driver | 580.178.04 |
| torch | 2.11.0+cu130 |
| transformers / peft / bitsandbytes / datasets / accelerate | 5.27.1 / 0.22.0 / 0.51.0 / 5.2.0 / 1.16.0 (pinned in the notebook) |
