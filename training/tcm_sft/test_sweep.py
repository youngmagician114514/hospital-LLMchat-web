"""CPU-only tests for expensive sweep selection and device isolation."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from sweep import Sweep, WEIGHTS, configs


class SweepTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="tcm-sweep-test-")
        self.root = Path(self.temp.name)
        self.runner = Sweep(SimpleNamespace(out=str(self.root)))

    def tearDown(self):
        self.temp.cleanup()

    def prepare(self):
        cfg = configs()[0]
        out = self.root/"runs"/(cfg["id"]+"_s42")
        out.mkdir(parents=True)
        (out/"summary.json").write_text("{}")
        for step in [55,110,165]:
            (out/("checkpoint-"+str(step))).mkdir()
        return cfg

    @staticmethod
    def report(value, hits=0, format_complete=1):
        m = {k:value for k in WEIGHTS}
        m["format_complete"] = format_complete
        return {"metrics":m,"hit_token_limit_n":hits}

    def test_grid_has_twelve_distinct_conditions(self):
        rows=configs()
        self.assertEqual(len(rows),12)
        self.assertEqual(len({r["id"] for r in rows}),12)
        self.assertEqual({(r["rank"],r["lr"]) for r in rows[:9]},
                         {(r,l) for r in [8,16,32] for l in [5e-5,1e-4,2e-4]})
        self.assertEqual({r["batch"]*r["accum"] for r in rows},{8,16,32})

    def test_high_score_with_length_hit_cannot_win(self):
        cfg=self.prepare()
        with patch.object(self.runner,"evaluate",side_effect=[self.report(.9,1),self.report(.5),self.report(.5)]):
            result=self.runner.run_config(cfg,42)
        self.assertEqual(result["selected"]["epoch"],2)

    def test_no_eligible_checkpoint_is_not_silently_selected(self):
        cfg=self.prepare()
        with patch.object(self.runner,"evaluate",side_effect=[self.report(.9,1),self.report(.8,format_complete=.99),self.report(.7,1)]):
            result=self.runner.run_config(cfg,42)
        self.assertIsNone(result["selected"])

    def test_child_can_only_see_physical_gpu_zero(self):
        child=SimpleNamespace(poll=lambda:0,returncode=0)
        with patch.object(self.runner,"gpu_free",return_value=True),patch("sweep.subprocess.Popen",return_value=child) as spawn:
            self.runner.execute("fake",["fake-command"],10)
        self.assertEqual(spawn.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"],"0")
        self.assertTrue(spawn.call_args.kwargs["start_new_session"])


if __name__ == "__main__":
    unittest.main()
