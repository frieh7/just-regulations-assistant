# Phase 3 results

| File | What |
|---|---|
| `scores_zero_shot.csv` | Qwen3-1.7B, no training, system prompt + question |
| `scores_three_shot.csv` | Same model, with the 3 fixed train examples (`phase3.few_shot_ids`) before each question |
| `scores_gguf_untrained.csv` | Pipeline test, not a scoreboard row: the UNTRAINED model as a Q4_K_M GGUF in Ollama 0.40 (thinking off) |
| `run_meta.json` | Settings, model path, dtype, device and average latency per row |

Baseline run: 2026-12-17, `python score.py run --phase 3 --only zero_shot three_shot`,
on CPU in fp32 (greedy, 200 new tokens, repetition penalty 1.1, thinking mode off).
Latency here is CPU time and is not comparable with GPU rows.

Grading status: `auto_score` covers the exact-match and refusal rows only. The other 17 rows per
model need the two graders (`grader_1`, `grader_2`, then `python score.py summarize --phase 3`).
Check refusal rows (ids 28-30) by hand too: the automatic refusal check looks for phrases such as
"لا أعرف" and misses Qwen3's own way of declining ("لا يوجد أي معلومات ... في الخطة الدراسية").

Pipeline test (2026-12-18): untrained Qwen3-1.7B, F16 GGUF 3,288 MB -> Q4_K_M 1,056 MB; in Ollama
19 tokens/s and 1.9 GB loaded (4 CPU cores, no GPU). With thinking off, Ollama's prompt has the
same number of tokens as training for every question checked. 6/30 answers stopped by themselves,
the rest hit the 200-token limit, as the untrained 16-bit model also does (it writes long, invented
answers). No answer is identical to the 16-bit one: an untrained model that rambles drifts apart
after a few tokens, so this test checks the pipeline, not quantization quality.
