"""Re-score existing validation generations without changing sweep selections."""
import argparse
import json
from pathlib import Path

from alias_scoring import ALIAS_KEY, ALIAS_WEIGHTS, alias_counts
from common import read_jsonl, write_json


def review(root, data):
    formulas = json.loads((data/"formulas.json").read_text(encoding="utf-8"))
    gold = {r["id"]: r for r in read_jsonl(data/"dev.jsonl")}
    results = []
    for run in sorted((root/"validation").iterdir()):
        candidates = []
        for epoch in sorted(run.glob("epoch*"), key=lambda p: int(p.name[5:])):
            if not (epoch/"metrics.json").exists():
                continue
            rows = read_jsonl(epoch/"predictions.jsonl")
            assert len(rows) == len(gold) == len({r["id"] for r in rows})
            assert set(gold) == {r["id"] for r in rows}
            assert all(r["gold"] == gold[r["id"]]["gold"] and
                       r["split_group"] == gold[r["id"]]["split_group"] for r in rows)
            report = json.loads((epoch/"metrics.json").read_text(encoding="utf-8"))
            metrics = report["metrics"]
            counts = alias_counts(rows, formulas)
            revised = {**metrics, ALIAS_KEY: counts["accuracy"]}
            candidates.append({"epoch": int(epoch.name[5:]), "formula_alias": counts,
                               "strict_formula": metrics["formula_exact_on_named_gold"],
                               "revised_score": sum(revised[k]*w for k, w in ALIAS_WEIGHTS.items()),
                               "eligible": report["hit_token_limit_n"] == 0 and metrics["format_complete"] == 1})
        eligible = [c for c in candidates if c["eligible"]]
        results.append({"run": run.name, "evaluated_epochs": len(candidates), "candidates": candidates,
                        "selected": max(eligible, key=lambda c: c["revised_score"]) if eligible else None})
    return {"preview_only": True, "source": str(root), "weights": ALIAS_WEIGHTS,
            "runs": results, "ranking": sorted(
                [{"run": r["run"], **r["selected"]} for r in results if r["selected"]],
                key=lambda r: -r["revised_score"])}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    result = review(Path(args.root), Path(args.data))
    write_json(args.out, result)
    print(json.dumps({"preview_only": True, "runs": len(result["runs"]),
                      "ranking": [{"run": r["run"], "epoch": r["epoch"],
                                   "score": r["revised_score"], "formula_alias": r["formula_alias"]}
                                  for r in result["ranking"]]}, ensure_ascii=False))
