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
| LoRA first full run (interactive, superseded by the official run below) | best val loss 0.2039 at step 175 (epoch 1.6); val 0.793/0.350/0.306/0.278/0.251/0.233/0.204/0.206/0.213/0.218/0.223/0.223/0.222 at steps 25..325; train loss 0.97 -> 0.045; peak 4.49 GB (estimate 4.5); 25.3 min | Kaggle Cell 6, 2026-12-18 |
| Official runs (Kaggle commit "LoRA + QLoRA" v2, 2026-12-19) | LoRA: 24.9 min, peak 4.49 GB, best val 0.2024 at step 175. QLoRA: 28.5 min, peak 2.61 GB, best val 0.2090 at step 175. Both 327 steps, 17,432,576 trainable params, adapter 66.6 MB | results/phase3/*_cost.json |
| QLoRA vs LoRA cost | QLoRA used 1.88 GB less peak memory (-42%; estimate said 2.0 GB) and took 3.6 min longer (+14%) | cost files |
| Test scores, auto-scored rows only (same T4, fp16) | zero-shot 1/13, 3-shot 0/14, LoRA 8 correct (5 in-scope questions wrongly refused, refusals 2/3), QLoRA 8/13 (refusals 3/3). With all rows graded: zero-shot 3/30, 3-shot 2/30, LoRA 8/30, QLoRA 9/30 (see Grading below) | results/phase3/scores_*.csv |
| Answer time per question (T4, fp16) | zero-shot 9.5 s, 3-shot 9.0 s, LoRA 5.3 s, QLoRA 6.0 s (fine-tuned answers are shorter and stop by themselves) | run_meta.json |
| LoRA vs QLoRA answers | only 1/30 identical; auto scores differ on ids 15, 17, 19, 21, 24, 27, 29 | scores_lora.csv vs scores_qlora.csv |
| Kaggle environment | T4 x2 (GPU 0 used), 14.6 GB, driver 580.178.04, torch 2.11.0+cu130 | results/phase3/environment.md |

## Grading (2026-12-19)
Graders: Hamza and Mohammad (independent review of Claude's first-pass suggestions). grader_1 = Hamza, grader_2 = Mohammad, for all 30 rows of zero_shot, three_shot, lora and qlora (120 answers).

How it was done:
1. Claude graded the 17 manual rows twice, blind (model names hidden, rows shuffled with different seeds), on 1 / 0.5 / 0 against expected_answer. Pass 1 vs pass 2: 67/68 agree, kappa 0.85. Kept in results/phase3/llm_grading.csv.
2. For the 13 auto rows, the suggestion was the automatic score, except 5 flagged rows where the automatic refusal check looked wrong or the case was borderline.
3. Hamza and Mohammad each got all 120 answers in their own file (blind, shuffled differently), with Claude's suggested grade and a reason, and graded alone.

Result: the graders agreed on 119/120 answers (99.2%, Cohen's kappa 0.98). **Both reviewers saw Claude's suggested grades, so their agreement with each other is inflated by that anchoring**: Hamza changed 1 of 120 suggestions and Mohammad changed none. It is not the agreement two fully independent graders would reach. `score.py summarize` prints 62/62 because it only counts manual rows the model did not refuse.
Disagreement: three_shot id 28 (Hamza 0.5, Mohammad 1). Settled at 0.5: the answer declines, then suggests made-up bodies and companies. Claude's suggestion of 1 had missed that part of the answer.
auto_score corrections (the automatic refusal check misses Qwen3's "لا يوجد معلومات..." wording): zero_shot 29: 0 to 0.5, zero_shot 30: 0 to 1, three_shot 28: 0 to 0.5, three_shot 30: 0 to 1. auto_score keeps the automatic value. score holds the final one.

| Model | Total /30 | Accuracy | Refusal accuracy (ids 28-30) | Answer time (s) |
|---|---|---|---|---|
| zero_shot | 3 | 10% | 50% | 9.45 |
| three_shot | 2 | 7% | 50% | 9.01 |
| lora | 8 | 27% | 67% | 5.25 |
| qlora | 9 | 30% | 100% | 5.95 |

Finding: on the 17 manual questions (multi-part prerequisites, hours plus delivery mode) the 16-bit models got no answer fully right, and the GGUF got two (ids 22, 25). The fine-tuned models copy the answer format and invent course names and codes. Fine-tuning mainly helped on the simple "no prerequisite" and refusal questions.

## Unsloth and GGUF grading (2026-12-19)
Same procedure: Hamza and Mohammad each reviewed all 60 answers (unsloth + gguf, blind, shuffled), with Claude's suggested grades shown. They agreed on 58/60 (96.7%, kappa 0.94), inflated by anchoring. Disagreements: gguf id 25 (Hamza 1, Mohammad 0.5), settled at 1 because both facts are right and only the codes are wrong. unsloth id 21 (Hamza 0, Mohammad 0.5), settled at 0 because the course it names is neither required course.

| Model | Total /30 | Accuracy | Refusal accuracy | Time per answer |
|---|---|---|---|---|
| unsloth (T4, fp16) | 10 | 33% | 100% | 6.2 s |
| gguf (laptop, RTX 4050, Ollama) | 12 | 40% | 100% | 0.74 s (133 tokens/s; CPU only 37-38) |

GGUF vs 16-bit QLoRA: 0/30 answers identical. The score changed on ids 15, 22 and 25 (0 to 1). Id 17 changed from an invented prerequisite to a refusal of an answerable question, 0 in both. Unsloth: 12.8 min, peak 5.55 GB (it kept all 28 layers' activations, 2.27 GB), best val 0.2146 at step 200. Its cost row was rebuilt from the Kaggle log because the session expired. scores_unsloth.csv was re-run from the Hub adapter in the main environment.
