# Phase 3 results

| File | What |
|---|---|
| `scores_zero_shot.csv` | Qwen3-1.7B, no training, system prompt + question |
| `scores_three_shot.csv` | Same model, with the 3 fixed train examples (`phase3.few_shot_ids`) before each question |
| `scores_gguf_untrained.csv` | Pipeline test, not a scoreboard row: the UNTRAINED model as a Q4_K_M GGUF in Ollama 0.40 (thinking off) |
| `run_meta.json` | Settings, model path, dtype, device and average latency per row |

All Hugging Face rows (zero_shot, three_shot, lora, qlora) were scored on 2026-12-19 in the Kaggle
notebook (commit "LoRA + QLoRA", Version 2) on one Tesla T4 in fp16, with the same settings: greedy,
200 new tokens, repetition penalty 1.1, thinking mode off. The adapters are applied to the fp16 base.
(The first CPU fp32 baseline run of 2026-12-17 was replaced by this one so every row uses the same GPU.)

| File | What |
|---|---|
| `scores_lora.csv`, `scores_qlora.csv` | Fine-tuned rows: base + LoRA adapter (16-bit training) / base + QLoRA adapter (4-bit training) |
| `lora_cost.json`, `qlora_cost.json` | Cost table rows: trainable params, peak GPU memory, time, steps, adapter size, best val loss |
| `lora_loss_log.csv`, `qlora_loss_log.csv` | Train and validation loss per step, for the loss curves |

Grading: `auto_score` covers the exact-match and refusal rows. The other 17 rows per model were
graded by grader_1 = Claude (LLM, blind pass 1) and grader_2 = Claude (LLM, blind pass 2), with the
instructor's permission to use AI grading (details: `llm_grading.csv`, `docs/phase3_notes.md`).
Totals from `python score.py summarize --phase 3` are in `summary.csv`. The untrained GGUF rows are
not graded.
Check refusal rows (ids 28-30) by hand too: the automatic refusal check looks for phrases such as
"لا أعرف" and misses Qwen3's own way of declining ("لا يوجد أي معلومات ... في الخطة الدراسية").

Pipeline test (2026-12-18): untrained Qwen3-1.7B, F16 GGUF 3,288 MB -> Q4_K_M 1,056 MB; in Ollama
19 tokens/s and 1.9 GB loaded (4 CPU cores, no GPU). With thinking off, Ollama's prompt has the
same number of tokens as training for every question checked. 6/30 answers stopped by themselves,
the rest hit the 200-token limit, as the untrained 16-bit model also does (it writes long, invented
answers). No answer is identical to the 16-bit one: an untrained model that rambles drifts apart
after a few tokens, so this test checks the pipeline, not quantization quality.
