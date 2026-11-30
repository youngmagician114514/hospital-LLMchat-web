"""Merge and package a frozen sweep winner; never accesses test labels."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import tarfile
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


def main():
    ap = argparse.ArgumentParser()
    for name in ["model", "adapter", "out", "reference"]:
        ap.add_argument("--"+name, required=True)
    args = ap.parse_args()
    assert torch.cuda.device_count()==1, "Export must see only the designated GPU"
    out, adapter = Path(args.out), Path(args.adapter)
    merged = out/"qwen3-8b-tcm-v2-bf16"
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
        local_files_only=True, attn_implementation="sdpa").to("cuda")
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.generation_config.repetition_penalty = 1.10
    model.generation_config.do_sample = False
    model.generation_config.max_new_tokens = 768
    model.save_pretrained(merged, safe_serialization=True, max_shard_size="4GB")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.save_pretrained(merged)
    tokenizer.save_pretrained(adapter)
    shutil.copy2(args.reference, out/"formulas.json")
    archive = out/(adapter.name+".tar.gz")
    with tarfile.open(archive,"w:gz") as tar:
        tar.add(adapter, arcname=adapter.name)
    files = []
    for folder in [adapter, merged]:
        for p in sorted(folder.iterdir()):
            if p.is_file():
                h=hashlib.sha256()
                with p.open("rb") as file:
                    for block in iter(lambda:file.read(8*1024*1024),b""):
                        h.update(block)
                files.append({"path":str(p.relative_to(out)),"bytes":p.stat().st_size,"sha256":h.hexdigest()})
    (out/"export.json").write_text(json.dumps({"files":files,"adapter_archive":str(archive)},indent=2),encoding="utf-8")
    print("EXPORT_COMPLETED",flush=True)


if __name__ == "__main__":
    main()
