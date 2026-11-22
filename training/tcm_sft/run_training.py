"""Detached training controller: smoke test, full run, bounded process lifetime."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
state = ROOT / "results" / "training_status.json"


def status(stage, **extra):
    state.write_text(json.dumps({"stage": stage, "time": time.time(), **extra}, indent=2), encoding="utf-8")


def run(stage, options, timeout):
    command = [sys.executable, "-u", str(ROOT / "scripts/train.py"), "--model", "/yuanc/Models/Qwen3-8B",
               "--data", str(ROOT / "data"), "--out", str(ROOT / "runs" / stage), *options]
    status(stage, command=command)
    with (ROOT / "logs" / (stage + ".log")).open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="8"))
        status(stage, pid=process.pid, command=command, hard_timeout_seconds=timeout)
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
            status("failed", failed_stage=stage, reason="hard_timeout")
            raise
    if code:
        status("failed", failed_stage=stage, returncode=code)
        raise SystemExit(code)


if __name__ == "__main__":
    run("smoke", ["--max-steps", "2", "--epochs", "1"], 600)
    run("qwen3-8b-lora-r16", ["--epochs", "3", "--rank", "16", "--lr", "0.0001"], 7200)
    status("completed")
