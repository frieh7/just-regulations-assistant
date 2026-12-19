# Scoreboard

Test set: 30 questions (`tests/test_questions.csv`: 15 easy / 10 medium / 5 hard; ids 28-30 are refusals).
Same settings for every row: greedy decoding, max 200 new tokens, repetition penalty 1.1, same system prompt.
Held-out perplexity: same text and same block size (1536) for every row, computed by `score.py`.

| Version | Held-out perplexity | Accuracy | Refusal accuracy | Avg. latency (s) | Notes |
|---|---|---|---|---|---|
| Small model, base | 2.83 | 0% (0/30) | 0% (0/3) | 22.6 | Qwen2.5-0.5B, no answer format, degenerate text |
| + continued pretraining | 1.57 | 0% (0/30) | 0% (0/3) | 22.5 | 3 epochs, LR 1e-4, LoRA, seq 1536; writes plan-style text, no answers |
| + SFT | 1.90 | 20% (6/30) | 100% (3/3) | 9.0 | 1,930 pairs (1,738 train / 192 val), 3 epochs, LR 1e-4 |

SFT accuracy on the 27 answerable questions is 11% (3/27); it wrongly refused 6 of them.
By difficulty (easy / medium / hard) the SFT model scores 20% / 0% / 60% (hard = the 3 refusals + 2 wrong answers).

**Status of the scores: first-pass grading by Claude** (files `results/phase2/claude_first_pass.xlsx`).
The brief asks for two team graders; their independent grades and the first-agreement rate are added here
once they finish (`results/phase2/grading_blind.xlsx` is the blank sheet). Until then these numbers are provisional.

Notes
- Latency averages exclude question 1: the first call of the cpt and sft runs stalled on the GPU (439 s and 535 s).
- The automatic scorer in `score.py` gave cpt ids 2, 10, 12, 13 a score of 1 (it found "no prerequisite" / "2 hours" in text about other courses); these were corrected to 0.
- Held-out perplexity from the CPT notebook (3.37 -> 1.58) used a different blocking; the table uses `score.py` for all three rows.

# Phases 2 and 3

Phase 2 rows are copied exactly as reported in Phase 2 (not re-scored). Phase 3 rows: same 30 questions and
same decoding settings. The 16-bit rows were scored on a Kaggle T4 in fp16. Grading: Hamza and Mohammad, as an
independent review of Claude's first-pass suggestions (agreement 119/120, kappa 0.98, for the first four Phase 3
rows and 58/60, kappa 0.94, for Unsloth and the GGUF; inflated by anchoring because the reviewers saw the suggested grades).

| Phase | Model | Method | Accuracy | Refusal accuracy | Peak GPU memory | Training time |
|---|---|---|---|---|---|---|
| 2 | Small model (Qwen2.5-0.5B), base | No training | 0% (0/30) | 0% (0/3) | — | — |
| 2 | Small model + continued pretraining | Full fine-tuning | 0% (0/30) | 0% (0/3) | not recorded | not recorded |
| 2 | Small model + continued pretraining + SFT | Full fine-tuning | 20% (6/30) | 100% (3/3) | not recorded | not recorded |
| 3 | Larger model (Qwen3-1.7B), zero-shot | No training | 10% (3/30) | 50% (1.5/3) | — | — |
| 3 | Larger model, 3-shot prompt | No training | 7% (2/30) | 50% (1.5/3) | — | — |
| 3 | Larger model + SFT | LoRA (16-bit base) | 27% (8/30) | 67% (2/3) | 4.49 GB | 24.9 min |
| 3 | Larger model + SFT | QLoRA (4-bit base) | 30% (9/30) | 100% (3/3) | 2.61 GB | 28.5 min |
| 3 | Larger model + SFT | QLoRA with Unsloth | 33% (10/30) | 100% (3/3) | 5.55 GB (kept all activations, see report) | 12.8 min |
| 3 | Best model (QLoRA), Q4_K_M GGUF on a laptop | Local deployment | 40% (12/30) | 100% (3/3) | — | — |

The Phase 2 rows keep their Phase 2 grading (Claude's first pass, see above).
Phase 3 memory estimates made before training: LoRA 4.5 GB, QLoRA 2.5 GB (`results/phase3/memory_estimates.md`).
The laptop row is A'sem's laptop: Ryzen 7 7735HS, 14 GiB RAM, RTX 4050 6 GB, Ollama 0.40.24, 133 tokens/s on the GPU (37-38 on the CPU only), GGUF 1,056 MB.
With 30 questions one standard error is about 8 points, so the differences between LoRA, QLoRA, Unsloth and the GGUF are within noise.
