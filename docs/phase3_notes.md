# Phase 3 notes: decisions and measured numbers

Running log for the report and the oral discussion. Updated as each step finishes.

## Decisions
| Date | Decision | Why |
|---|---|---|
| 2026-12-17 | Base model Qwen3-1.7B (instruct), thinking mode off everywhere | Strongest Arabic of the three models in the brief; same family as Phase 2 (Qwen2.5) |
| 2026-12-17 | Test set: the 30 Phase 2 study-plan questions (`tests/test_questions.csv`) | Keeps Phase 2 and Phase 3 rows comparable |
| 2026-12-17 | SFT pairs reused as is, converted to chat messages; loss on the answer + `<|im_end|>` only | Brief: model's own chat template, loss on answers only; the instruct model stops by itself, so no Phase 2 end-token hack |
| 2026-12-17 | 3-shot baseline uses 3 fixed TRAIN pairs (P840-05-jo, P863-01-msa_1, R41) | One prerequisite (dialect), one plan-hours (MSA), one refusal; none overlap the test set |
| 2026-12-18 | Ollama: always `--think=false` / `"think": false` | Ollama 0.40 uses the template inside the GGUF, where Qwen3 thinking is on by default; with it off the prompt matches training token for token |
| 2026-12-18 | Training on Kaggle, one T4 only (`CUDA_VISIBLE_DEVICES=0`), fp16 | T4 is compute capability (7, 5): no native bf16; one GPU keeps memory/time comparable |
| 2026-12-18 | Gradient checkpointing on in both runs; same seed, optimizer (adamw_torch), cosine schedule | Only the 4-bit loading may differ between LoRA and QLoRA |
| 2026-12-18 | 60-step smoke test before each full run | Brief tip: check the loss falls and memory fits |

## Observations
- LoRA overfits after about 1.6 epochs: from step 175 the validation loss rises (0.204 -> 0.222) while the training loss keeps falling (0.12 -> 0.045). `load_best_model_at_end` keeps step 175, so the saved adapter is the one before overfitting. This is the reason for choosing the checkpoint on validation loss.

## Measured numbers
| What | Value | Source |
|---|---|---|
| Params / LoRA trainable | 1,720,574,976 / 17,432,576 (1.01%) | estimate_memory.py, print_trainable_parameters |
| VRAM estimate before training | LoRA 4.5 GB, QLoRA 2.5 GB (base 3.20 / 1.24 GB + 0.26 GB LoRA training + ~1 GB activations) | results/phase3/memory_estimates.md |
| LoRA base model on GPU (measured) | 3.21 GB (estimate 3.20) | Kaggle Cell 5 |
| Baseline zero-shot / 3-shot (auto-scored rows) | 1/13 and 0/14 correct, 0/3 refusals detected | results/phase3/scores_*.csv (CPU fp32) |
| Untrained GGUF | F16 3,288 MB -> Q4_K_M 1,056 MB; 19 tokens/s, 1.9 GB in Ollama (4 CPU cores) | results/phase3/README.md |
| LoRA smoke test (60 steps, Kaggle T4) | val loss 0.472 (step 25) -> 0.354 (50) -> 0.351 (60); train loss 0.566 -> 0.360 -> 0.416; peak 4.49 GB (estimate 4.5); 5.0 min | Kaggle Cell 6, 2026-12-18 |
| LoRA full run (327 steps, 3 epochs, Kaggle T4) | best val loss 0.2039 at step 175 (epoch 1.6); val 0.793/0.350/0.306/0.278/0.251/0.233/0.204/0.206/0.213/0.218/0.223/0.223/0.222 at steps 25..325; train loss 0.97 -> 0.045; peak 4.49 GB (estimate 4.5); 25.3 min | Kaggle Cell 6, 2026-12-18 |
| Kaggle environment | T4 x2 (GPU 0 used), 14.6 GB, driver 580.178.04, torch 2.11.0+cu130 | results/phase3/environment.md |
