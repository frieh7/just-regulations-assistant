# Phase 3 results

| File | What |
|---|---|
| `scores_zero_shot.csv` | Qwen3-1.7B, no training, system prompt + question |
| `scores_three_shot.csv` | Same model, with the 3 fixed train examples (`phase3.few_shot_ids`) before each question |
| `run_meta.json` | Settings, model path, dtype, device and average latency per row |

Baseline run: 2026-12-17, `python score.py run --phase 3 --only zero_shot three_shot`,
on CPU in fp32 (greedy, 200 new tokens, repetition penalty 1.1, thinking mode off).
Latency here is CPU time and is not comparable with GPU rows.

Grading status: `auto_score` covers the exact-match and refusal rows only. The other 17 rows per
model need the two graders (`grader_1`, `grader_2`, then `python score.py summarize --phase 3`).
Check refusal rows (ids 28-30) by hand too: the automatic refusal check looks for phrases such as
"لا أعرف" and misses Qwen3's own way of declining ("لا يوجد أي معلومات ... في الخطة الدراسية").
