"""Check paired cluster intervals and pooled F1 rather than per-case F1."""
import copy
import unittest

from make_sweep_report import paired


class ReportTests(unittest.TestCase):
    def rows(self):
        result = []
        for i in range(107):
            scores = {"western_exact": 1, "syndrome_combination_exact": 1,
                      "prescription_character_lcs_f1": .5}
            for prefix in ["explicit_herb", "dose_pair"]:
                scores.update({prefix+"_tp": 1, prefix+"_fp": 0, prefix+"_fn": 0})
            result.append({"id": str(i), "split_group": str(i//2),
                           "gold": {"prescription_raw": "经验方"},
                           "prediction": {"prescription_raw": "经验汤"}, "scores": scores})
        return result

    def test_identical_paired_predictions_have_zero_difference_and_interval(self):
        rows = self.rows()
        result = paired(rows, copy.deepcopy(rows), {"经验方": []})
        for value in result.values():
            self.assertEqual(value["difference"], 0)
            self.assertEqual(value["patient_group_bootstrap_95ci"], [0, 0])

    def test_pooled_counts_and_alias_denominator(self):
        old = self.rows(); new = copy.deepcopy(old)
        new[0]["scores"].update(western_exact=0, explicit_herb_tp=0,
                                 explicit_herb_fp=99, explicit_herb_fn=1)
        new[0]["prediction"]["prescription_raw"] = "其他方"
        result = paired(new, old, {"经验方": []})
        self.assertAlmostEqual(result["western_exact"]["difference"], -1/107)
        self.assertAlmostEqual(result["formula_alias_accuracy"]["difference"], -1/107)
        self.assertAlmostEqual(result["explicit_herb_micro_f1"]["difference"], 212/312-1)
        self.assertEqual(result["dose_pair_micro_f1"]["difference"], 0)


if __name__ == "__main__":
    unittest.main()
