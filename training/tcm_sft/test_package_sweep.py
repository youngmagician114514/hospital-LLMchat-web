"""Check that the portable adapter package preserves learned weights."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from common import SYSTEM_PROMPT
import package_sweep


class PackageTests(unittest.TestCase):
    def test_portable_base_contract_script_and_unchanged_weights(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/"experiment"; base=Path(temp)/"base"
            adapter=root/"delivery/qwen3-8b-tcm-v2-adapter"
            merged=root/"delivery/qwen3-8b-tcm-v2-bf16"
            adapter.mkdir(parents=True);merged.mkdir();base.mkdir()
            def put(path,value):
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_text(json.dumps(value),encoding="utf-8")
            put(root/"status.json",{"stage":"completed"})
            put(root/"final_selection.json",{"selected":{"config":{"id":"fixture","rank":16,"lr":1e-4,"dropout":.1,"batch":4,"accum":4},"selected":{"epoch":1}},"selected_config_mean":.5,"config_score_std":.01})
            put(root/"test/v2/metrics.json",{"metrics":{k:.5 for k in ["western_exact","syndrome_combination_exact","explicit_herb_micro_f1","dose_pair_micro_f1"]}})
            put(root/"base_weight_provenance.json",{"all_weights_match_official":True,"repo":"Qwen/Qwen3-8B","official_revision":"fixed-revision"})
            put(adapter/"adapter_config.json",{"base_model_name_or_path":"/server/path","revision":None})
            weights=adapter/"adapter_model.safetensors";weights.write_bytes(b"fixture-weights")
            put(root/"delivery/formulas.json",{"example":[]})
            put(root/"delivery/export.json",{"files":[]})
            (base/"LICENSE").write_text("Apache-2.0",encoding="utf-8")
            before=package_sweep.sha(weights)
            with patch("sys.argv",["package_sweep.py","--root",str(root),"--base",str(base),"--python","python"]),contextlib.redirect_stdout(io.StringIO()):
                package_sweep.main()
            cfg=json.loads((adapter/"adapter_config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["base_model_name_or_path"],"Qwen/Qwen3-8B")
            self.assertEqual(cfg["revision"],"fixed-revision")
            self.assertEqual(package_sweep.sha(weights),before)
            contract=json.loads((adapter/"inference_contract.json").read_text(encoding="utf-8"))
            self.assertEqual(contract["system_prompt"],SYSTEM_PROMPT)
            self.assertFalse(contract["enable_thinking"])
            compile((adapter/"example_inference.py").read_text(encoding="utf-8"),"example","exec")
            inventory=json.loads((root/"delivery/manifest.json").read_text(encoding="utf-8"))
            for item in inventory:
                self.assertEqual(package_sweep.sha(root/"delivery"/item["path"]),item["sha256"])


if __name__=="__main__":
    unittest.main()
