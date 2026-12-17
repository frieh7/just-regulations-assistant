"""Checks for the Phase 3 data preparation (src/sft_data.py), with a tiny fake tokenizer.

The fake tokenizer renders Qwen3's chat template with thinking mode off (ChatML plus an empty
<think></think> block before the final answer) and splits text into single characters, with
the special tokens kept whole. The real tokenizer is checked by: python -m src.sft_data
"""
import re
from pathlib import Path

import pytest
import yaml

from src.sft_data import (IGNORE, encode_chat_example, few_shot_pairs, load_pairs, split_prompt_answer,
                          to_messages)

ROOT = Path(__file__).resolve().parents[1]
EOT = "<|im_end|>"
SPECIAL = re.compile(r"(<\|im_start\|>|<\|im_end\|>)")


class FakeQwen3Tokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=True):
        last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
        out = ""
        for i, m in enumerate(messages):
            if m["role"] == "assistant" and i > last_user:
                out += "<|im_start|>assistant\n<think>\n\n</think>\n\n" + m["content"] + "<|im_end|>\n"
            else:
                out += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
        if add_generation_prompt:
            out += "<|im_start|>assistant\n" + ("" if enable_thinking else "<think>\n\n</think>\n\n")
        return out

    def __call__(self, text, add_special_tokens=False):
        pieces = [p for part in SPECIAL.split(text) for p in ([part] if SPECIAL.fullmatch(part) else list(part))]
        return {"input_ids": pieces}

    def decode(self, ids):
        return "".join(ids)


TOK = FakeQwen3Tokenizer()
KW = {"enable_thinking": False}


def example(max_len=10_000):
    msgs = to_messages("نظام", "كم ساعة؟", "3 ساعات.")
    return msgs, encode_chat_example(TOK, msgs, max_len, EOT, KW)


def test_loss_only_on_answer_and_end_token():
    _, ex = example()
    learned = TOK.decode([t for t, lab in zip(ex["input_ids"], ex["labels"]) if lab != IGNORE])
    assert learned == "3 ساعات." + EOT
    assert all(lab == IGNORE for lab in ex["labels"][:ex["n_prompt"]])
    assert len(ex["input_ids"]) == len(ex["labels"]) == len(ex["attention_mask"])


def test_training_prompt_equals_test_time_prompt():
    msgs, _ = example()
    prompt, _ = split_prompt_answer(TOK, msgs, EOT, KW)
    test_prompt = TOK.apply_chat_template(to_messages("نظام", "كم ساعة؟"), add_generation_prompt=True, **KW)
    assert prompt == test_prompt
    assert prompt.endswith("<think>\n\n</think>\n\n")


def test_with_thinking_mode_on_the_empty_think_block_would_be_learned():
    # Why config.yaml sets enable_thinking: false. With it on, the <think></think> block moves
    # from the prompt into the trained answer; src.sft_data's check flags that.
    msgs, _ = example()
    _, answer = split_prompt_answer(TOK, msgs, EOT, {"enable_thinking": True})
    assert answer.startswith("<think>")


def test_truncation_is_reported():
    _, ex = example(max_len=20)
    assert ex["truncated"] == 1 and len(ex["input_ids"]) == 20


def test_few_shot_turns_come_before_the_question():
    msgs = to_messages("s", "q", shots=[("q1", "a1"), ("q2", "a2")])
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert msgs[-1]["content"] == "q"


def test_configured_few_shot_ids_are_train_pairs_not_in_the_test_set():
    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))["phase3"]
    rows = load_pairs(ROOT / cfg["data_file"])
    shots = few_shot_pairs(rows, cfg["few_shot_ids"])
    assert len(shots) == 3
    tests = (ROOT / "tests" / "test_questions.csv").read_text(encoding="utf-8-sig")
    for q, _ in shots:
        assert q not in tests


def test_val_pair_is_refused_as_few_shot():
    rows = [{"qa_id": "x", "split": "val", "question": "q", "answer": "a"}]
    with pytest.raises(ValueError):
        few_shot_pairs(rows, ["x"])
