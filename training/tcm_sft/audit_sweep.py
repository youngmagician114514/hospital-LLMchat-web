"""Audit a completed sweep using recorded generations, without loading a model."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

from alias_scoring import ALIAS_KEY, ALIAS_WEIGHTS, alias_counts
from common import read_jsonl, write_json


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def equal(a, b):
    assert math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12), (a, b)


def audit(root, data):
    protocol = load(root/"protocol.json")
    assert protocol["selection_weights"] == ALIAS_WEIGHTS
    assert load(root/"status.json")["stage"] == "completed"
    assert protocol["gpu"] == 0 and protocol["delivered_seed"] == 42
    assert {n: sha(data/n) for n in protocol["data_sha256"]} == protocol["data_sha256"]
    assert {n: sha(root/"scripts"/n) for n in protocol["source_sha256"]} == protocol["source_sha256"]
    revision = load(root/"revision.json")
    assert sha(root/"strict-protocol.json") == revision["original_protocol_sha256"]
    assert revision["after_screen_validation_seen"] and revision["before_any_v2_test"]
    proof = protocol["scoring_revision"]
    assert sha(root/"revision.json") == proof["revision_sha256"]
    assert sha(root/"scripts/sweep_alias.py") == proof["wrapper_sha256"]
    assert sha(root/"scripts/alias_scoring.py") == proof["scoring_sha256"]
    old = load(root/"strict-protocol.json")
    for key in ["configs", "generation", "data_sha256", "source_sha256", "repeat_seeds", "delivered_seed"]:
        assert old[key] == protocol[key], key
    datasets = {s: {r["id"]: r for r in read_jsonl(data/(s+".jsonl"))}
                for s in ["train", "dev", "test"]}
    for left, right in [("train", "dev"), ("train", "test"), ("dev", "test")]:
        assert not ({r["split_group"] for r in datasets[left].values()} &
                    {r["split_group"] for r in datasets[right].values()})
    formulas = load(data/"formulas.json")
    checked = []

    def check_predictions(folder, split):
        report = load(folder/"metrics_alias.json")
        strict = load(folder/"metrics.json")
        rows = read_jsonl(folder/"predictions.jsonl")
        gold = datasets[split]
        assert len(rows) == len(gold) == report["n"] == strict["n"]
        assert len(rows) == len({r["id"] for r in rows})
        assert {r["id"] for r in rows} == set(gold)
        assert all(r["gold"] == gold[r["id"]]["gold"] and
                   r["split_group"] == gold[r["id"]]["split_group"] for r in rows)
        counts = alias_counts(rows, formulas)
        assert report["formula_alias"] == counts
        m = report["metrics"]
        assert {k:v for k,v in m.items() if k != ALIAS_KEY} == strict["metrics"]
        equal(m[ALIAS_KEY], counts["accuracy"])
        for key in ["format_complete", "western_exact", "syndrome_combination_exact"]:
            equal(m[key], sum(r["scores"][key] for r in rows)/len(rows))
        for prefix in ["explicit_herb", "dose_pair"]:
            tp, fp, fn = [sum(r["scores"][prefix+"_"+k] for r in rows) for k in ["tp", "fp", "fn"]]
            equal(m[prefix+"_micro_f1"], 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)
        assert report["hit_token_limit_n"] == sum(r["hit_token_limit"] for r in rows)
        gen = report["args"]
        assert gen["split"] == split and gen["batch"] == 8 and gen["max_new_tokens"] == 768
        assert gen["repetition_penalty"] == 1.1
        checked.append(str(folder.relative_to(root)))
        return report

    screen = load(root/"screen.json")
    configs = protocol["configs"]
    assert len(screen) == len(configs) == 12
    assert [r["config"] for r in screen] == configs
    assert all(r["seed"] == 42 for r in screen)
    repeat = load(root/"repeat.json")
    ranked = sorted([r for r in screen if r["selected"]],
                    key=lambda r: (-r["selected"]["score"], r["config"]["rank"],
                                   configs.index(r["config"])))
    expected_ids = [r["config"]["id"] for r in ranked[:2]]
    assert load(root/"repeat_plan.json")["config_ids"] == expected_ids
    assert [r["config"]["id"] for r in repeat] == expected_ids
    all_runs = screen + [r for entry in repeat for r in entry["runs"][1:]]
    assert len(all_runs) == len({r["run_id"] for r in all_runs}) == 16
    for run in all_runs:
        run_id = run["run_id"]
        cfg = run["config"]
        summary = load(root/"runs"/run_id/"summary.json")
        for key in ["rank", "lr", "dropout", "batch", "accum", "epochs"]:
            assert summary["args"][key] == cfg[key], (run_id, key)
        assert summary["args"]["seed"] == run["seed"]
        assert len(run["candidates"]) == 3
        assert [c["epoch"] for c in run["candidates"]] == [1, 2, 3]
        for c in run["candidates"]:
            report = check_predictions(root/"validation"/run_id/("epoch"+str(c["epoch"])), "dev")
            assert c["metrics"] == report["metrics"]
            equal(c["score"], sum(report["metrics"][k]*w for k,w in ALIAS_WEIGHTS.items()))
            assert c["eligible"] == (report["hit_token_limit_n"] == 0 and report["metrics"]["format_complete"] == 1)
        eligible = [c for c in run["candidates"] if c["eligible"]]
        assert run["selected"] == (max(eligible, key=lambda c: c["score"]) if eligible else None)
        assert load(root/"selections"/(run_id+".json")) == run
    for entry in repeat:
        assert [r["seed"] for r in entry["runs"]] == [42, 17, 2026]
        assert entry["runs"][0] == next(r for r in screen if r["config"] == entry["config"])
        scores = [r["selected"]["score"] for r in entry["runs"] if r["selected"]]
        assert entry["all_seeds_eligible"] == (len(scores) == 3)
        if len(scores) == 3:
            equal(entry["mean_score"], statistics.mean(scores))
            equal(entry["score_std"], statistics.stdev(scores))
    best = sorted([r for r in repeat if r["all_seeds_eligible"]],
                  key=lambda r: (-r["mean_score"], r["config"]["rank"]))[0]
    final = load(root/"final_selection.json")
    assert final["selected"] == best["runs"][0] and final["selected"]["seed"] == 42
    equal(final["selected_config_mean"], best["mean_score"])
    equal(final["config_score_std"], best["score_std"])
    for version in ["v1", "v2"]:
        folder = root/"test"/version
        check_predictions(folder, "test")
        assert final["selection_time"] < (folder/"predictions.jsonl").stat().st_mtime
    smoke = load(root/"results/deployment_smoke.json")
    assert smoke["status"] == "passed" and smoke["ordinary_equals_stream"]
    assert smoke["sse_chunks"] > 1 and not smoke["server_kept_running"]
    return {"status": "passed", "gpu": 0, "training_runs": len(all_runs),
            "dev_evaluations": len(checked)-2, "test_evaluations": 2,
            "selected": final["selected"]["run_id"], "revised_formula_dev_n": 91,
            "checks": ["frozen data and source hashes", "recorded scoring revision", "patient separation",
                       "all epoch scores and quality gates", "top-two repeat selection and seeds",
                       "fixed delivered seed42", "test predictions written after final choice",
                       "same test IDs and gold", "ordinary and SSE deployment"],
            "prediction_directories": checked}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--data", required=True)
    args = ap.parse_args()
    result = audit(Path(args.root), Path(args.data))
    write_json(Path(args.root)/"results/integrity_audit.json", result)
    print(json.dumps(result, ensure_ascii=False))
