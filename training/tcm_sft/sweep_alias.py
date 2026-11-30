"""Explicit pre-test scoring revision for the existing sweep.

Keep sweep.py and all original evaluation files frozen. Before launching, archive
the strict protocol/selections and record the revision in revision.json.
"""
from pathlib import Path

from common import read_jsonl
from alias_scoring import ALIAS_KEY, ALIAS_WEIGHTS, alias_counts
import sweep


class AliasSweep(sweep.Sweep):
    def protocol(self):
        revision = sweep.read(self.root/"revision.json")
        if revision.get("after_screen_validation_seen") is not True:
            raise ValueError("Revision must disclose prior validation inspection")
        if revision.get("before_any_v2_test") is not True:
            raise ValueError("Revision must precede the v2 test")
        strict = self.root/"strict-protocol.json"
        if sweep.digest(strict) != revision["original_protocol_sha256"]:
            raise ValueError("Archived strict protocol hash differs")
        for path in (self.root/"selections").glob("*.json"):
            if any(ALIAS_KEY not in c["metrics"] for c in sweep.read(path)["candidates"]):
                raise ValueError("Archive strict selections before revised selection: "+str(path))
        protocol = super().protocol()
        expected = {"wrapper_sha256": sweep.digest(Path(__file__)),
                    "scoring_sha256": sweep.digest(Path(__file__).with_name("alias_scoring.py")),
                    "revision_sha256": sweep.digest(self.root/"revision.json"),
                    "normalization": "common.formula_reference_name: same-name 方/汤 suffix alias",
                    "denominator": "gold cases recognized after suffix alias normalization",
                    "after_screen_validation_seen": True}
        if "scoring_revision" in protocol and protocol["scoring_revision"] != expected:
            raise ValueError("Scoring revision changed on resume")
        protocol["scoring_revision"] = expected
        sweep.write(self.root/"protocol.json", protocol)
        return protocol

    def evaluate(self, adapter, split, out, label):
        report = super().evaluate(adapter, split, out, label)
        rows = read_jsonl(Path(out)/"predictions.jsonl")
        expected = read_jsonl(Path(self.args.data)/(split+".jsonl"))
        by_id = {r["id"]: r for r in expected}
        if len(rows) != len(expected) or len({r["id"] for r in rows}) != len(rows):
            raise ValueError("Prediction count or unique IDs differ from frozen split")
        if {r["id"] for r in rows} != set(by_id):
            raise ValueError("Prediction IDs differ from frozen split")
        if any(r["gold"] != by_id[r["id"]]["gold"] or
               r["split_group"] != by_id[r["id"]]["split_group"] for r in rows):
            raise ValueError("Gold labels or patient groups differ from frozen split")
        counts = alias_counts(rows, sweep.read(Path(self.args.data)/"formulas.json"))
        if not counts["n"]:
            raise ValueError("No recognized gold formula names")
        report["metrics"][ALIAS_KEY] = counts["accuracy"]
        report["formula_alias"] = counts
        # Separate file; original strict metrics and generated text stay intact.
        sweep.write(Path(out)/"metrics_alias.json", report)
        return report


def main():
    sweep.WEIGHTS = ALIAS_WEIGHTS
    sweep.Sweep = AliasSweep
    sweep.main()


if __name__ == "__main__":
    main()
