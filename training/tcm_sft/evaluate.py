"""Held-out greedy generation and reference-agreement metrics, not clinical validation."""
import argparse
import collections
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from peft import PeftModel
from common import read_jsonl, write_json, write_jsonl, prompt_text, parse_output, messages, answer_text, norm, syndrome_norm, formula_name, prescription_items


from metrics import score, aggregate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--repetition-penalty", type=float, default=1.10)
    ap.add_argument("--few-shot-per-syndrome", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = read_jsonl(Path(args.data) / (args.split+".jsonl"))
    formulas = json.loads((Path(args.data) / "formulas.json").read_text(encoding="utf-8"))
    set_seed(42)
    torch.set_num_threads(8)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to("cuda")
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
        model = model.merge_and_unload()
    model.eval()
    examples = []
    if args.few_shot_per_syndrome:
        seen = set()
        for case in read_jsonl(Path(args.data) / "train.jsonl"):
            key = case["gold"]["syndrome_raw"]
            if key not in seen:
                examples.append(case)
                seen.add(key)
        write_json(out / "few_shot_examples.json", {"selection": "first training record per syndrome, source order; no test-based selection", "ids": [r["id"] for r in examples]})

    def render(case):
        if not examples:
            return prompt_text(tokenizer, case)
        conversation = messages(case)[:1]
        for example in examples:
            conversation.extend([messages(example)[1], {"role": "assistant", "content": answer_text(example)}])
        conversation.append(messages(case)[1])
        return tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    started = time.time()
    rows = []
    for offset in range(0, len(cases), args.batch):
        batch = cases[offset:offset+args.batch]
        inputs = tokenizer([render(r) for r in batch], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id, use_cache=True,
                repetition_penalty=args.repetition_penalty)
        suffix = output[:, inputs.input_ids.shape[1]:]
        texts = tokenizer.batch_decode(suffix, skip_special_tokens=True)
        for case, text, tokens in zip(batch, texts, suffix):
            prediction = parse_output(text)
            generated = tokens.tolist()
            eos_index = generated.index(tokenizer.eos_token_id)+1 if tokenizer.eos_token_id in generated else len(generated)
            rows.append({"id": case["id"], "split_group": case["split_group"], "gold": case["gold"],
                         "text": text, "prediction": prediction, "scores": score(case["gold"], prediction, formulas),
                         "generated_tokens": eos_index, "hit_token_limit": eos_index >= args.max_new_tokens})
        write_jsonl(out / "predictions.jsonl", rows)
        print(json.dumps({"completed": len(rows), "total": len(cases), "elapsed_seconds": time.time()-started}), flush=True)
    report = aggregate(rows)
    report.update({"args": vars(args), "elapsed_seconds": time.time()-started, "total_generated_tokens": sum(r["generated_tokens"] for r in rows),
                   "hit_token_limit_n": sum(r["hit_token_limit"] for r in rows), "peak_gpu_gib": torch.cuda.max_memory_allocated()/1024**3,
                   "interpretation": "Agreement with recorded diagnoses and prescriptions on held-out patients; not an independently adjudicated clinical outcome.",
                   "matching_policy": "Whitespace/punctuation normalized; syndrome trailing 型 ignored. Herb names and preparation names otherwise exact; unspecified dose units remain unspecified. Named formulas scored separately; base ingredients not double-counted as explicit herbs."})
    write_json(out / "metrics.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
