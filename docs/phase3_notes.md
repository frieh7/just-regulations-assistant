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
| Test scores, auto-scored rows only (same T4, fp16) | zero-shot 1/13, 3-shot 0/14, LoRA 8 correct (5 in-scope questions wrongly refused, refusals 2/3), QLoRA 8/13 (refusals 3/3). With the manual rows graded: zero-shot 1.5/30, 3-shot 0.5/30, LoRA 8/30, QLoRA 9/30 (see Grading below) | results/phase3/scores_*.csv |
| Answer time per question (T4, fp16) | zero-shot 9.5 s, 3-shot 9.0 s, LoRA 5.3 s, QLoRA 6.0 s (fine-tuned answers are shorter and stop by themselves) | run_meta.json |
| LoRA vs QLoRA answers | only 1/30 identical; auto scores differ on ids 15, 17, 19, 21, 24, 27, 29 | scores_lora.csv vs scores_qlora.csv |
| Kaggle environment | T4 x2 (GPU 0 used), 14.6 GB, driver 580.178.04, torch 2.11.0+cu130 | results/phase3/environment.md |

## Grading of the manual rows (2026-12-19)
Graders: grader_1 = Claude (LLM, blind pass 1), grader_2 = Claude (LLM, blind pass 2). The instructor told the class in a lecture that AI grading is allowed. Claude graded the 17 manual rows of zero_shot, three_shot, lora and qlora (68 answers) twice, blind (model names hidden, rows shuffled with different seeds), on 1 / 0.5 / 0 against expected_answer. Both passes come from the same model, so their agreement is an upper bound on what two independent graders would reach. Per-answer grades and notes: results/phase3/llm_grading.csv; final values in grader_1, grader_2 and score of results/phase3/scores_*.csv; totals in results/phase3/summary.csv (`python score.py summarize --phase 3`).

| Model | Auto rows (13) | Manual (17) | Total /30 | Accuracy |
|---|---|---|---|---|
| zero_shot | 1 | 0.5 | 1.5 | 5% |
| three_shot | 0 | 0.5 | 0.5 | 2% |
| lora | 8 | 0 | 8 | 27% |
| qlora | 8 | 1 | 9 | 30% |

Agreement: 67/68 answers (98.5%), Cohen's kappa 0.85 (lower than raw agreement because almost every answer is 0, so chance agreement is high). `score.py summarize` reports 61/62 because it leaves out manual rows the model refused (those are 0 automatically). The one disagreement, three_shot id 17 (pass 1: 0.5, pass 2: 0), was settled at 0.5 on a third look: the answer opens with the correct "yes" but hedges and gives no reason, the same case as zero_shot id 17.
Finding: on the 17 harder questions (multi-part prerequisites, hours plus delivery mode) no model got a single answer fully right. The fine-tuned models copy the answer format and invent course names and codes.
