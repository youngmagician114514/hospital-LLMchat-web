"""Fixed validation-only SFT parameter search, serially on physical GPU 0.

The controller uses stdlib Python. Training/evaluation use the supplied venv.
Existing experiment directories are resumed only under an identical protocol.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
import time


WEIGHTS = {"format_complete": .10, "western_exact": .25,
           "syndrome_combination_exact": .25, "formula_exact_on_named_gold": .20,
           "explicit_herb_micro_f1": .20}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(8*1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def configs():
    # The first condition reproduces the previous training configuration.
    base = {"rank": 16, "lr": 1e-4, "dropout": .05, "batch": 4, "accum": 4, "epochs": 3}
    rows = [{"id": "r16_lr1e4", **base}]
    for rank in [8, 16, 32]:
        for lr, label in [(5e-5, "5e5"), (1e-4, "1e4"), (2e-4, "2e4")]:
            if rank == 16 and lr == 1e-4:
                continue
            rows.append({**base, "id": f"r{rank}_lr{label}", "rank": rank, "lr": lr})
    rows += [{**base, "id": "r16_dropout010", "dropout": .10},
             {**base, "id": "r16_batch8", "accum": 2},
             {**base, "id": "r16_batch32", "accum": 8}]
    return rows


class Sweep:
    def __init__(self, args):
        self.args = args
        self.root = Path(args.out).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.scripts = Path(__file__).resolve().parent
        self.started = time.time()
        self.current = {}
        self.child = None

    def status(self, stage, **extra):
        self.current.update(extra)
        write(self.root/"status.json", {"stage": stage, "controller_pid": os.getpid(),
              "gpu": 0, "elapsed_seconds": time.time()-self.started, **self.current})

    def gpu_free(self):
        result = subprocess.run(["nvidia-smi", "--id=0", "--query-gpu=memory.used",
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
        return int(result.stdout.strip()) < 1024

    def execute(self, label, command, timeout):
        while not self.gpu_free():
            self.status("waiting_for_gpu0", job=label)
            time.sleep(30)
        log_path = self.root/"logs"/(label+".log")
        log_path.parent.mkdir(exist_ok=True)
        self.status("running", job=label, log=str(log_path))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="8",
                   TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        start = time.time()
        with log_path.open("a", encoding="utf-8") as log:
            log.write("\nCOMMAND "+json.dumps(command)+"\n")
            log.flush()
            self.child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                          env=env, start_new_session=True)
            while self.child.poll() is None:
                if time.time()-start > timeout:
                    os.killpg(self.child.pid, signal.SIGTERM)
                    try:
                        self.child.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        os.killpg(self.child.pid, signal.SIGKILL)
                    raise TimeoutError(label+" exceeded "+str(timeout)+" seconds")
                self.status("running", job=label, child_pid=self.child.pid,
                            job_elapsed_seconds=time.time()-start)
                time.sleep(5)
            code = self.child.returncode
            self.child = None
        if code:
            raise RuntimeError(label+" exited "+str(code)+"; see "+str(log_path))

    def protocol(self):
        data = Path(self.args.data)
        expected = read(self.args.expected_data_hashes)
        observed = {name: digest(data/name) for name in expected}
        if observed != expected:
            raise ValueError("Server dataset differs from the locally frozen data")
        # Assert grouped separation without exposing patient identifiers.
        splits = {s: [json.loads(x) for x in (data/(s+".jsonl")).read_text(encoding="utf-8").splitlines() if x]
                  for s in ["train", "dev", "test"]}
        for left, right in [("train", "dev"), ("train", "test"), ("dev", "test")]:
            assert not ({x["split_group"] for x in splits[left]} & {x["split_group"] for x in splits[right]})
        protocol = {"version": 1, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "model": self.args.model, "gpu": 0, "gpu_policy": "CUDA_VISIBLE_DEVICES=0 for every child; one child at a time",
            "data_sha256": observed, "split_counts": {s: len(v) for s,v in splits.items()},
            "screen_seed": 42, "configs": configs(), "repeat_top_k": 2, "repeat_seeds": [17, 2026],
            "generation": {"thinking": False, "do_sample": False, "max_new_tokens": 768,
                           "repetition_penalty": 1.10, "batch": 8},
            "selection_weights": WEIGHTS,
            "quality_gate": "zero dev output-limit hits and complete four-field format in all dev cases",
            "epoch_tie_break": "earlier epoch", "config_tie_break": "lower rank, then original declared order",
            "final_config_selection": "Highest mean best-eligible-dev score across seeds 42,17,2026 among the fixed top two screen configs; all three seeds must be eligible",
            "delivered_seed": 42,
            "test_policy": "Historical 107-case test: final selected seed42 model and frozen v1 reference only, after selection is written; no test-based reselection",
            "seed_policy": "Fixed patient split; only training and data-loader randomness vary",
            "source_sha256": {name: digest(self.scripts/name) for name in
                              ["sweep.py", "sweep_export.py", "train.py", "evaluate.py", "common.py", "metrics.py"]}}
        dest = self.root/"protocol.json"
        if dest.exists():
            old = read(dest)
            for key in protocol:
                if key != "created_utc" and old.get(key) != protocol[key]:
                    raise ValueError("Protocol mismatch on resume: "+key)
            protocol = old
        else:
            write(dest, protocol)
        return protocol

    def evaluate(self, adapter, split, out, label):
        out = Path(out)
        if (out/"metrics.json").exists():
            report = read(out/"metrics.json")
            assert report["n"] == (104 if split == "dev" else 107)
            return report
        command = [self.args.python, "-u", str(self.scripts/"evaluate.py"), "--model", self.args.model,
                   "--data", self.args.data, "--split", split, "--adapter", str(adapter),
                   "--out", str(out), "--batch", "8", "--max-new-tokens", "768", "--repetition-penalty", "1.10"]
        self.execute(label, command, timeout=1200)
        return read(out/"metrics.json")

    def run_config(self, cfg, seed):
        run_id = cfg["id"]+"_s"+str(seed)
        out = self.root/"runs"/run_id
        selected_file = self.root/"selections"/(run_id+".json")
        if selected_file.exists():
            return read(selected_file)
        self.status("running", config=cfg["id"], seed=seed)
        if not (out/"summary.json").exists():
            if out.exists() and any(out.iterdir()):
                raise RuntimeError("Partial training directory requires explicit recovery: "+str(out))
            command = [self.args.python, "-u", str(self.scripts/"train.py"), "--model", self.args.model,
                       "--data", self.args.data, "--out", str(out), "--epochs", str(cfg["epochs"]),
                       "--lr", str(cfg["lr"]), "--rank", str(cfg["rank"]), "--dropout", str(cfg["dropout"]),
                       "--batch", str(cfg["batch"]), "--accum", str(cfg["accum"]), "--seed", str(seed)]
            self.execute(run_id+"_train", command, timeout=2400)
        checkpoints = sorted(out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        if len(checkpoints) != cfg["epochs"]:
            raise RuntimeError("Expected every epoch checkpoint for "+run_id)
        candidates = []
        for epoch, checkpoint in enumerate(checkpoints, 1):
            result = self.evaluate(checkpoint, "dev", self.root/"validation"/run_id/("epoch"+str(epoch)), run_id+"_dev_e"+str(epoch))
            metric = result["metrics"]
            value = sum((metric[k] or 0)*weight for k,weight in WEIGHTS.items())
            candidates.append({"epoch": epoch, "checkpoint": str(checkpoint), "score": value,
                "eligible": result["hit_token_limit_n"] == 0 and metric["format_complete"] == 1,
                "hit_token_limit_n": result["hit_token_limit_n"], "metrics": metric})
        eligible = [c for c in candidates if c["eligible"]]
        selected = max(eligible, key=lambda c:c["score"]) if eligible else None
        result = {"run_id": run_id, "config": cfg, "seed": seed, "candidates": candidates, "selected": selected}
        write(selected_file, result)
        return result

    def export(self, selected):
        delivery = self.root/"delivery"
        done = delivery/"export.json"
        if done.exists():
            return
        source = Path(selected["selected"]["checkpoint"])
        adapter = delivery/"qwen3-8b-tcm-v2-adapter"
        adapter.mkdir(parents=True, exist_ok=True)
        for filename in ["adapter_config.json", "adapter_model.safetensors", "README.md"]:
            if (source/filename).exists():
                shutil.copy2(source/filename, adapter/filename)
        self.execute("export_v2", [self.args.python, "-u", str(self.scripts/"sweep_export.py"),
            "--model", self.args.model, "--adapter", str(adapter), "--out", str(delivery),
            "--reference", str(Path(self.args.data)/"formulas.json")], timeout=1200)

    def main(self):
        protocol = self.protocol()
        self.status("running", phase="screen", total_screen_configs=len(protocol["configs"]))
        screen = []
        for i,cfg in enumerate(protocol["configs"]):
            self.status("running", phase="screen", screen_completed=i)
            screen.append(self.run_config(cfg, 42))
            write(self.root/"screen.json", screen)
        eligible = [r for r in screen if r["selected"]]
        ranked = sorted(eligible, key=lambda r:(-r["selected"]["score"], r["config"]["rank"],
                         next(i for i,c in enumerate(protocol["configs"]) if c["id"]==r["config"]["id"])))
        if len(ranked) < 2:
            raise RuntimeError("Fewer than two configurations passed validation quality gates")
        top = ranked[:2]
        write(self.root/"repeat_plan.json", {"fixed_before_repeat": True, "config_ids": [r["config"]["id"] for r in top], "seeds": [42,17,2026]})
        self.status("running", phase="repeat", screen_completed=len(screen))
        repeat = []
        for first in top:
            runs = [first]+[self.run_config(first["config"], s) for s in [17,2026]]
            scores = [r["selected"]["score"] for r in runs if r["selected"]]
            repeat.append({"config": first["config"], "runs": runs,
                "all_seeds_eligible": len(scores)==3,
                "mean_score": statistics.mean(scores) if len(scores)==3 else None,
                "score_std": statistics.stdev(scores) if len(scores)==3 else None})
            write(self.root/"repeat.json", repeat)
        valid = [r for r in repeat if r["all_seeds_eligible"]]
        if not valid:
            raise RuntimeError("No finalist passed all three seeds; test remains unopened")
        best = sorted(valid, key=lambda r:(-r["mean_score"],r["config"]["rank"]))[0]
        selected = best["runs"][0]  # Fixed seed42; never pick a favorable seed by test.
        write(self.root/"final_selection.json", {"selected": selected, "selected_config_mean": best["mean_score"],
              "config_score_std": best["score_std"], "test_results_not_read": True, "selection_time": time.time()})
        self.status("running", phase="test", config=selected["config"]["id"], seed=42)
        self.evaluate(selected["selected"]["checkpoint"], "test", self.root/"test"/"v2", "v2_test")
        self.evaluate(self.args.reference_adapter, "test", self.root/"test"/"v1", "frozen_v1_test")
        self.status("running", phase="export")
        self.export(selected)
        self.status("completed", phase="completed", selected_config=selected["config"]["id"],
                    selected_epoch=selected["selected"]["epoch"], selected_seed=42)
        print("SWEEP_COMPLETED", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--python", required=True)
    parser.add_argument("--expected-data-hashes", required=True)
    parser.add_argument("--reference-adapter", required=True)
    args = parser.parse_args()
    runner = Sweep(args)
    with (runner.root/"controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            runner.main()
        except BaseException as exc:
            if runner.child and runner.child.poll() is None:
                os.killpg(runner.child.pid, signal.SIGTERM)
            runner.status("failed", error=repr(exc))
            raise


if __name__ == "__main__":
    main()
