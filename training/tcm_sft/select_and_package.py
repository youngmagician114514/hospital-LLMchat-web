"""Select an epoch on validation generations, then evaluate held-out test once."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/qwen3-8b-lora-r16"


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def evaluate(adapter, split, label, gpu):
    out = ROOT / "results" / label
    cmd = [sys.executable, "-u", str(ROOT / "scripts/evaluate.py"), "--model", "/yuanc/Models/Qwen3-8B",
           "--data", str(ROOT / "data"), "--split", split, "--out", str(out), "--adapter", str(adapter)]
    log = (ROOT / "logs" / (label + ".log")).open("w")
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="8"))
    return p, log, out


def wait(process, log, timeout=1200):
    try:
        code = process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
        raise
    finally:
        log.close()
    if code:
        raise RuntimeError("Evaluation failed with exit code " + str(code))


def main():
    deadline = time.time()+7500
    while not (RUN / "summary.json").exists():
        state = read(ROOT / "results/training_status.json")
        if state["stage"] == "failed":
            raise RuntimeError("Training controller failed: " + json.dumps(state))
        if time.time() > deadline:
            raise TimeoutError("Training readiness deadline exceeded")
        time.sleep(20)
    # This score is fixed before any validation or test generation results are read.
    rule = {"format_complete": 0.10, "western_exact": 0.25, "syndrome_combination_exact": 0.25,
            "formula_exact_on_named_gold": 0.20, "explicit_herb_micro_f1": 0.20}
    write(ROOT / "results/selection_rule_rp110.json", {"weights": rule, "tie_break": "earlier epoch", "test_not_used_for_selection": True, "repetition_penalty": 1.10})
    checkpoints = sorted(RUN.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    candidates = []
    for i, checkpoint in enumerate(checkpoints):
        out = ROOT / "results" / ("dev-"+checkpoint.name+"-rp110")
        if not (out / "metrics.json").exists():
            process, log, out = evaluate(checkpoint, "dev", "dev-"+checkpoint.name+"-rp110", i+2)
            wait(process, log)
        result = read(out / "metrics.json")
        metric = result["metrics"]
        score = sum(metric[k]*weight for k, weight in rule.items())
        candidates.append({"checkpoint": str(checkpoint), "score": score, "validation_metrics": metric,
                           "validation_token_limit_hits": result["hit_token_limit_n"], "eligible": result["hit_token_limit_n"] == 0})
    eligible = [c for c in candidates if c["eligible"]]
    if not eligible:
        raise RuntimeError("No checkpoint passes the validation generation quality gate")
    selected = max(eligible, key=lambda c: c["score"])
    write(ROOT / "results/model_selection_final.json", {"rule": rule, "quality_gate": "zero validation output-limit hits", "candidates": candidates, "selected": selected["checkpoint"], "repetition_penalty": 1.10})
    print("SELECTED", selected["checkpoint"], selected["score"], flush=True)
    destination = ROOT / "delivery/qwen3-8b-tcm-v1-adapter"
    if destination.exists():
        raise RuntimeError("Delivery already exists; will not overwrite")
    destination.mkdir()
    checkpoint = Path(selected["checkpoint"])
    for name in ["adapter_config.json", "adapter_model.safetensors", "README.md"]:
        if (checkpoint/name).exists():
            shutil.copy2(checkpoint/name, destination/name)
    for source in (RUN / "adapter").iterdir():
        if source.is_file() and source.name not in ["adapter_config.json", "adapter_model.safetensors", "README.md"]:
            shutil.copy2(source, destination/source.name)
    process, log, out = evaluate(destination, "test", "sft-test-final", 0)
    wait(process, log)
    # Standalone merged weights, in addition to the much smaller adapter.
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    model = AutoModelForCausalLM.from_pretrained("/yuanc/Models/Qwen3-8B", torch_dtype=torch.bfloat16, local_files_only=True)
    model = PeftModel.from_pretrained(model, str(destination)).merge_and_unload()
    model.generation_config.repetition_penalty = 1.10
    merged = ROOT / "delivery/qwen3-8b-tcm-v1-bf16"
    model.save_pretrained(merged, safe_serialization=True, max_shard_size="4GB")
    AutoTokenizer.from_pretrained(str(destination), local_files_only=True).save_pretrained(merged)
    shutil.copy2(ROOT / "data/formulas.json", ROOT / "delivery/formulas.json")
    manifest = []
    for p in sorted((ROOT / "delivery").rglob("*")):
        if p.is_file():
            h = hashlib.sha256()
            with p.open("rb") as f:
                for block in iter(lambda: f.read(8*1024*1024), b""):
                    h.update(block)
            manifest.append({"path": str(p.relative_to(ROOT / "delivery")), "bytes": p.stat().st_size, "sha256": h.hexdigest()})
    write(ROOT / "delivery/manifest.json", manifest)
    write(ROOT / "results/delivery_status.json", {"stage": "completed", "selected_checkpoint": str(checkpoint), "adapter": str(destination), "merged": str(merged), "time": time.time()})
    print("DELIVERY_COMPLETED", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        write(ROOT / "results/delivery_status.json", {"stage": "failed", "exception": repr(exc), "time": time.time()})
        raise
