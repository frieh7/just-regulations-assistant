"""Phase 3, Part C: merge a LoRA/QLoRA adapter into the 16-bit base model and make a GGUF file.

    python merge_and_convert.py --adapter llm-course-just-plans/just-plans-qlora --out gguf
    python merge_and_convert.py --out gguf_base        # no adapter: convert the untrained base (pipeline test)

Steps (each one prints what it did):
  1. Load the base model in fp16 and merge the adapter into its weights (merge_and_unload).
     The adapter is merged into the 16-bit base even when it was trained on a 4-bit base (QLoRA).
  2. Check: the merged model must give the same greedy answers as base + adapter on a few
     test questions (--check N, default 3). Skipped when there is no adapter.
  3. Convert the merged folder to a 16-bit GGUF file with llama.cpp (convert_hf_to_gguf.py).
  4. Quantize it to Q4_K_M (llama-quantize): about a quarter of the 16-bit size.
  5. Copy the Modelfile next to the GGUF file, so that `ollama create` can be run there.

Needs a llama.cpp checkout with llama-quantize built (--llama-cpp, default ./llama.cpp):
    git clone https://github.com/ggml-org/llama.cpp
    cmake -S llama.cpp -B llama.cpp/build && cmake --build llama.cpp/build -j --target llama-quantize
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys

import yaml


def mb(path):
    if os.path.isdir(path):
        return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs) / 2**20
    return os.path.getsize(path) / 2**20


def answers(model_path, questions, kw):
    """Greedy answers through score.ask, in fp32 so the CPU can run it."""
    import torch
    import score
    tok, model = score.load(model_path, torch.float32)
    out = [score.ask(tok, model, q, (), kw)[0] for q in questions]
    del model
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--base", help="base model (default: phase3.base_model)")
    ap.add_argument("--adapter", help="LoRA/QLoRA adapter (Hub id or folder); omit to convert the base")
    ap.add_argument("--out", default="gguf")
    ap.add_argument("--llama-cpp", default="llama.cpp")
    ap.add_argument("--quant", default="Q4_K_M")
    ap.add_argument("--check", type=int, default=3, help="test questions for the merge check (0 = skip)")
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    p3 = yaml.safe_load(open(a.config, encoding="utf-8"))["phase3"]
    base = a.base or p3["base_model"]
    kw = p3.get("chat_template_kwargs") or {}
    os.makedirs(a.out, exist_ok=True)
    merged_dir = os.path.join(a.out, "merged")
    info = {"base": base, "adapter": a.adapter, "quant": a.quant}

    # 1. merge into the 16-bit base
    print(f"[1] loading {base} in fp16" + (f" and merging {a.adapter}" if a.adapter else " (no adapter)"))
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float16)
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
    model.save_pretrained(merged_dir)
    tok.save_pretrained(merged_dir)
    del model
    info["merged_mb"] = round(mb(merged_dir), 1)
    print(f"    saved {merged_dir} ({info['merged_mb']} MB)")

    # 2. merged model == base + adapter?
    if a.adapter and a.check:
        tests = list(csv.DictReader(open("tests/test_questions.csv", encoding="utf-8-sig")))[:a.check]
        qs = [t["question"] for t in tests]
        print(f"[2] comparing base+adapter with the merged model on {len(qs)} test questions")
        before, after = answers(f"{base}+{a.adapter}", qs, kw), answers(merged_dir, qs, kw)
        same = [x == y for x, y in zip(before, after)]
        for t, x, y, s in zip(tests, before, after, same):
            print(f"    [{t['id']}] {'same' if s else 'DIFFERENT'}\n      adapter: {x[:120]!r}\n      merged:  {y[:120]!r}")
        info["merge_check_same"] = f"{sum(same)}/{len(same)}"
        if not all(same):
            print("    WARNING: answers differ. Small differences can come from fp16 rounding in the merge;"
                  " read them before going further.")

    # 3. 16-bit GGUF
    f16 = os.path.join(a.out, "model-F16.gguf")
    print(f"[3] converting to {f16}")
    subprocess.run([sys.executable, os.path.join(a.llama_cpp, "convert_hf_to_gguf.py"), merged_dir,
                    "--outfile", f16, "--outtype", "f16"], check=True)

    # 4. quantize
    q = os.path.join(a.out, f"model-{a.quant}.gguf")
    exe = os.path.join(a.llama_cpp, "build", "bin", "llama-quantize")
    print(f"[4] quantizing to {q}")
    subprocess.run([exe, f16, q, a.quant], check=True)
    info["f16_gguf_mb"], info["quant_gguf_mb"] = round(mb(f16), 1), round(mb(q), 1)

    # 5. Modelfile next to the GGUF
    shutil.copy("Modelfile", os.path.join(a.out, "Modelfile"))
    json.dump(info, open(os.path.join(a.out, "convert_info.json"), "w"), indent=1)
    print(f"[5] done: F16 {info['f16_gguf_mb']} MB -> {a.quant} {info['quant_gguf_mb']} MB\n"
          f"    cd {a.out} && ollama create just-plans-model -f Modelfile && ollama run just-plans-model --think=false --verbose")


if __name__ == "__main__":
    main()
