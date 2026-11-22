"""Narrow label aliases and paired cluster intervals, leaving strict scores intact."""
import argparse
import collections
import json
from pathlib import Path
import numpy as np
from common import read_jsonl, norm, formula_reference_name, write_json


def western_label(text):
    value = norm(text)
    for subtype in ["神经根型", "脊髓型", "椎动脉型", "混合型", "颈型"]:
        if value in (subtype+"颈椎病", "颈椎病"+subtype):
            return subtype+"颈椎病"
    return value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    args = ap.parse_args()
    root = Path(args.root)
    formulas = json.loads((root/"data/formulas.json").read_text(encoding="utf-8"))
    reports, all_rows = {}, {}
    for label in ["base-test-rp110", "base-fewshot-test", "sft-test-final", "retrieval-test"]:
        path = root/"results"/label/"predictions.jsonl"
        if not path.exists():
            continue
        rows = read_jsonl(path)
        all_rows[label] = rows
        correct, eligible = 0, 0
        for r in rows:
            g = formula_reference_name(r["gold"]["prescription_raw"], formulas)
            p = formula_reference_name(r["prediction"]["prescription_raw"], formulas)
            eligible += int(g is not None)
            correct += int(g is not None and g == p)
        reports[label] = {"n": len(rows),
            "western_alias_accuracy": sum(western_label(r["gold"]["western_diagnosis"]) == western_label(r["prediction"]["western_diagnosis"]) for r in rows)/len(rows),
            "formula_alias_accuracy": correct/eligible if eligible else None,
            "formula_alias_eligible_n": eligible, "formula_alias_correct": correct}
    paired = {}
    selected = {r["id"]: r for r in all_rows["sft-test-final"]}
    for label, baseline in all_rows.items():
        if label == "sft-test-final":
            continue
        by_group = collections.defaultdict(list)
        for r in baseline:
            m = selected[r["id"]]
            by_group[r["split_group"]].append({k: m["scores"][k]-r["scores"][k] for k in ["western_exact", "syndrome_combination_exact", "prescription_character_lcs_f1"]})
        rng, groups = np.random.default_rng(42), list(by_group.values())
        sims = collections.defaultdict(list)
        for _ in range(2000):
            sample = [r for i in rng.integers(0, len(groups), len(groups)) for r in groups[i]]
            for key in sample[0]:
                sims[key].append(sum(r[key] for r in sample)/len(sample))
        paired[label] = {k: {"mean_difference": sum(r[k] for g in groups for r in g)/sum(len(g) for g in groups),
                             "patient_cluster_bootstrap_95ci": np.quantile(v, [0.025, 0.975]).tolist()} for k, v in sims.items()}
    result = {"alias_policy": "Only exact subtype order variants and same-name 方/汤 suffix variants; generic 颈椎病 never upgraded to a subtype. No herb or dose alias mapping.",
              "alias_scores": reports, "paired_sft_minus_baseline": paired}
    write_json(root/"results/supplement_metrics.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
