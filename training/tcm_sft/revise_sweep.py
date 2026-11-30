"""Archive strict selections and resume a paused, pre-test sweep with alias scoring."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--controller", type=int, required=True)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    root = Path(args.root).resolve()
    proc = Path("/proc")/str(args.controller)
    argv = proc.joinpath("cmdline").read_bytes().decode().strip("\0").split("\0")
    old_script = str(root/"scripts/sweep.py")
    assert old_script in argv and "--out" in argv
    assert Path(argv[argv.index("--out")+1]).resolve() == root
    assert "T" in proc.joinpath("stat").read_text().rsplit(")", 1)[1].split()[0], "Controller must be stopped"
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            info = (p/"stat").read_text().rsplit(")", 1)[1].split()
        except (FileNotFoundError, ProcessLookupError):
            continue
        assert int(info[1]) != args.controller or info[0] == "Z", "Controller child is still running"
    for name in ["test", "repeat.json", "repeat_plan.json", "final_selection.json", "delivery", "revision.json"]:
        assert not (root/name).exists(), "Not a pre-repeat, pre-test revision: "+name
    protocol = json.loads((root/"protocol.json").read_text())
    assert "formula_exact_on_named_gold" in protocol["selection_weights"]
    for name, expected in protocol["source_sha256"].items():
        assert sha(root/"scripts"/name) == expected, "Frozen source changed: "+name
    training = root/"runs/r16_batch32_s42"
    assert (training/"summary.json").exists() and len(list(training.glob("checkpoint-*"))) == 3
    names = [n for n in ["protocol.json", "screen.json", "selections", "status.json", "controller.pid", "controller.log"]
             if (root/n).exists()]
    assert all(not (root/("strict-"+n)).exists() for n in names)
    mem = subprocess.check_output(["nvidia-smi", "--id=0", "--query-gpu=memory.used",
                                   "--format=csv,noheader,nounits"], text=True)
    assert int(mem.strip()) < 1024, "GPU0 is occupied; wait before resuming"
    replacement = [str(root/"scripts/sweep_alias.py") if a == old_script else a for a in argv]
    revision = {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "original_protocol_sha256": sha(root/"protocol.json"),
                "after_screen_validation_seen": True, "before_any_v2_test": True,
                "reason": "Strict formula score penalized same-name 方/汤 suffix variation; normalize with existing common.formula_reference_name; reselect every epoch before repeats/test",
                "unchanged": ["data", "training", "generation", "score weights", "quality gate", "repeat seeds", "delivered seed"],
                "stopped_controller_pid": args.controller, "previous_command": argv,
                "new_command": replacement, "archived": ["strict-"+n for n in names],
                "wrapper_sha256": sha(root/"scripts/sweep_alias.py"),
                "scoring_sha256": sha(root/"scripts/alias_scoring.py")}
    if not args.apply:
        print(json.dumps({"dry_run": True, **revision}, ensure_ascii=False))
        return
    # Only this verified, stopped controller is signalled; all children finished.
    os.kill(args.controller, signal.SIGKILL)
    with (root/"controller.lock").open("a") as lock:
        deadline = time.time()+5
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.time() > deadline:
                    raise
                time.sleep(.1)
        for name in names:
            root.joinpath(name).rename(root/("strict-"+name))
        root.joinpath("revision.json").write_text(json.dumps(revision, ensure_ascii=False, indent=2), encoding="utf-8")
    with (root/"controller.log").open("a") as log:
        child = subprocess.Popen(replacement, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES="0"))
    root.joinpath("controller.pid").write_text(str(child.pid))
    print(json.dumps({"launched": child.pid, "gpu": 0, "revision": str(root/"revision.json")}))


if __name__ == "__main__":
    main()
