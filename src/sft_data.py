"""Phase 3 data preparation: SFT pairs -> chat messages -> token ids with answer-only labels.

The instruct model is trained with its OWN chat template (tokenizer.apply_chat_template),
not the Phase 2 custom one. For each pair we build

    [system prompt] [user: question] [assistant: answer]

and let the template turn it into text. The loss is computed on the assistant answer and
its end-of-turn token only: every prompt token gets the label -100, which the loss ignores.

The prompt part is rendered with add_generation_prompt=True, exactly as score.py renders a
test question, so the model is trained on the same prefix it sees when it answers.

Check the data before any GPU run (CPU only, downloads the tokenizer, a few MB):

    python -m src.sft_data              # uses config.yaml -> phase3
"""
import argparse
import json
import sys

IGNORE = -100


# ----------------------------- messages -----------------------------
def load_pairs(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def to_messages(system, question, answer=None, shots=()):
    """Chat messages for one question.

    shots: (question, answer) pairs placed before the question as earlier turns (few-shot).
    answer: the reference answer for training; leave None for a prompt to generate from.
    """
    msgs = [{"role": "system", "content": system}]
    for q, a in shots:
        msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": question})
    if answer is not None:
        msgs.append({"role": "assistant", "content": answer})
    return msgs


def few_shot_pairs(rows, qa_ids):
    """The fixed few-shot examples, in the order given. They must come from the train split."""
    by_id = {r["qa_id"]: r for r in rows}
    shots = []
    for qid in qa_ids:
        r = by_id.get(qid)
        if r is None:
            raise KeyError(f"few-shot id {qid} is not in the SFT data")
        if r["split"] != "train":
            raise ValueError(f"few-shot id {qid} is in the {r['split']} split; use train pairs only")
        shots.append((r["question"], r["answer"]))
    return shots


# ----------------------------- encoding -----------------------------
def render(tok, messages, add_generation_prompt, template_kwargs=None):
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt,
                                   **(template_kwargs or {}))


def split_prompt_answer(tok, messages, end_of_turn, template_kwargs=None):
    """Render a training conversation (last message = assistant answer) as (prompt, answer) text.

    prompt: everything up to the answer, identical to the generation prompt used at test time.
    answer: the answer text plus the end-of-turn token; whatever the template adds after the
            end-of-turn token (a newline in ChatML) is dropped, so the model learns to stop there.
    """
    if messages[-1]["role"] != "assistant":
        raise ValueError("the last message must be the assistant answer")
    prompt = render(tok, messages[:-1], True, template_kwargs)
    full = render(tok, messages, False, template_kwargs)
    if not full.startswith(prompt):
        raise ValueError("the chat template renders the answer turn differently from the generation "
                         "prompt; training and inference would not match.\n"
                         f"prompt: {prompt[-120:]!r}\nfull:   {full[len(prompt) - 120:len(prompt) + 40]!r}")
    answer = full[len(prompt):]
    cut = answer.find(end_of_turn)
    if cut < 0:
        raise ValueError(f"end-of-turn token {end_of_turn!r} not found after the answer")
    return prompt, answer[:cut + len(end_of_turn)]


def encode_chat_example(tok, messages, max_len, end_of_turn, template_kwargs=None):
    """Token ids, attention mask and labels (-100 on the prompt) for one training conversation."""
    prompt, answer = split_prompt_answer(tok, messages, end_of_turn, template_kwargs)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(answer, add_special_tokens=False)["input_ids"]
    ids = (p_ids + a_ids)[:max_len]
    labels = ([IGNORE] * len(p_ids) + a_ids)[:max_len]
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels,
            "n_prompt": len(p_ids), "n_answer": len(a_ids),
            "truncated": int(len(p_ids) + len(a_ids) > max_len)}


def encode_split(tok, rows, split, system, max_len, end_of_turn, template_kwargs=None):
    return [encode_chat_example(tok, to_messages(system, r["question"], r["answer"]), max_len,
                                end_of_turn, template_kwargs)
            for r in rows if r["split"] == split]


# ------------------------------- check -------------------------------
def check(cfg, model=None, show=0):
    """Print one example with its loss mask and length statistics; return False on any problem."""
    from transformers import AutoTokenizer
    p3 = cfg["phase3"]
    model = model or p3["base_model"]
    kw, eot, max_len = p3.get("chat_template_kwargs") or {}, p3["end_of_turn"], p3["train"]["max_len"]
    system = cfg["system_prompt"]
    tok = AutoTokenizer.from_pretrained(model)
    rows = load_pairs(p3["data_file"])
    ok = True

    print(f"model: {model} | template kwargs: {kw} | end of turn: {eot!r} (id {tok.convert_tokens_to_ids(eot)})")
    print(f"tokenizer eos: {tok.eos_token!r} | pad: {tok.pad_token!r}")

    r = rows[show]
    msgs = to_messages(system, r["question"], r["answer"])
    prompt, answer = split_prompt_answer(tok, msgs, eot, kw)
    ex = encode_chat_example(tok, msgs, max_len, eot, kw)
    learned = tok.decode([t for t, lab in zip(ex["input_ids"], ex["labels"]) if lab != IGNORE])
    print("\n=== example", r["qa_id"], "===")
    print("--- PROMPT (label -100, no loss) ---")
    print(prompt)
    print("--- ANSWER (the model is trained to produce exactly this) ---")
    print(learned)
    print(f"--- tokens: {ex['n_prompt']} prompt + {ex['n_answer']} answer")
    if "<think>" in learned:
        print("PROBLEM: the trained answer contains a <think> block; is thinking mode switched off?")
        ok = False
    if learned != answer or not learned.endswith(eot):
        print("PROBLEM: the labelled tokens do not decode to the answer + end-of-turn token")
        ok = False
    gen_prompt = render(tok, to_messages(system, r["question"]), True, kw)
    if gen_prompt != prompt:
        print("PROBLEM: the test-time prompt differs from the training prompt")
        ok = False

    for split in ("train", "val"):
        enc = encode_split(tok, rows, split, system, max_len, eot, kw)
        lens = sorted(len(e["input_ids"]) for e in enc)
        n_trunc = sum(e["truncated"] for e in enc)
        no_answer = sum(all(lab == IGNORE for lab in e["labels"]) for e in enc)
        print(f"{split}: {len(enc)} examples | tokens min {lens[0]} / median {lens[len(lens) // 2]} / "
              f"max {lens[-1]} | truncated at {max_len}: {n_trunc} | no answer tokens: {no_answer}")
        ok &= n_trunc == 0 and no_answer == 0

    shots = few_shot_pairs(rows, p3["few_shot_ids"])
    fs = render(tok, to_messages(system, "<test question>", shots=shots), True, kw)
    print(f"\n3-shot prompt: {len(tok(fs, add_special_tokens=False)['input_ids'])} tokens before the test question")
    print("\nALL CHECKS PASSED" if ok else "\nCHECKS FAILED")
    return ok


if __name__ == "__main__":
    from src.common import load_config
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--model", help="tokenizer to check (default: phase3.base_model)")
    ap.add_argument("--show", type=int, default=0, help="index of the pair to print")
    a = ap.parse_args()
    sys.exit(0 if check(load_config(a.config), a.model, a.show) else 1)
