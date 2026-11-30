"""CPU checks for the scoring revision, cached generations and data identity."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from sweep_alias import ALIAS_KEY, ALIAS_WEIGHTS, AliasSweep, alias_counts
import sweep


class AliasTests(unittest.TestCase):
    def test_alias_denominator_includes_gold_tang_but_not_explicit_herbs(self):
        rows = [{"gold": {"prescription_raw": g}, "prediction": {"prescription_raw": p}}
                for g, p in [("经验方加减", "经验汤"), ("经验汤", "经验方"),
                             ("经验方", "其他方"), ("当归12g", "经验方")]]
        self.assertEqual(alias_counts(rows, {"经验方": [], "其他方": []}),
                         {"n": 3, "correct": 2, "accuracy": 2/3})

    def test_every_epoch_is_reselected_with_alias_score(self):
        with tempfile.TemporaryDirectory() as temp:
            runner = AliasSweep(SimpleNamespace(out=temp))
            cfg = sweep.configs()[0]
            run = Path(temp)/"runs"/(cfg["id"]+"_s42")
            run.mkdir(parents=True)
            (run/"summary.json").write_text("{}")
            for step in [55, 110, 165]:
                (run/("checkpoint-"+str(step))).mkdir()
            reports = []
            for strict, alias, hits in [(.9, .2, 0), (.1, .8, 0), (1., 1., 1)]:
                m = {k: .5 for k in ALIAS_WEIGHTS}
                m.update(format_complete=1, formula_exact_on_named_gold=strict)
                m[ALIAS_KEY] = alias
                reports.append({"metrics": m, "hit_token_limit_n": hits})
            with patch.object(sweep, "WEIGHTS", ALIAS_WEIGHTS), \
                 patch.object(runner, "evaluate", side_effect=reports):
                result = runner.run_config(cfg, 42)
            self.assertEqual(result["selected"]["epoch"], 2)
            self.assertEqual(len(result["candidates"]), 3)

    def test_cached_metrics_stay_frozen_and_gold_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); data = root/"data"; out = root/"evaluation"
            data.mkdir(); out.mkdir()
            rows = [{"id": str(i), "split_group": str(i),
                     "gold": {"prescription_raw": "经验汤"},
                     "prediction": {"prescription_raw": "经验方"}} for i in range(104)]
            serial = lambda x: json.dumps(x, ensure_ascii=False)
            (data/"dev.jsonl").write_text("\n".join(map(serial, rows)), encoding="utf-8")
            (data/"formulas.json").write_text(serial({"经验方": []}), encoding="utf-8")
            (out/"predictions.jsonl").write_text("\n".join(map(serial, rows)), encoding="utf-8")
            frozen = serial({"n": 104, "metrics": {"formula_exact_on_named_gold": 0}})
            (out/"metrics.json").write_text(frozen, encoding="utf-8")
            runner = AliasSweep(SimpleNamespace(out=str(root), data=str(data)))
            with patch.object(runner, "execute", side_effect=AssertionError("GPU must not run")):
                report = runner.evaluate("unused", "dev", out, "cached")
            self.assertEqual(report["metrics"][ALIAS_KEY], 1)
            self.assertEqual((out/"metrics.json").read_text(encoding="utf-8"), frozen)
            rows[0]["gold"]["prescription_raw"] = "其他方"
            (out/"predictions.jsonl").write_text("\n".join(map(serial, rows)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Gold labels"):
                runner.evaluate("unused", "dev", out, "cached")


if __name__ == "__main__":
    unittest.main()
