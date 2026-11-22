"""Clean source records without fabricating diagnoses, herbs or doses."""
import argparse
import collections
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import openpyxl
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from common import answer_text, prescription_items, write_json, write_jsonl


def clean(x):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(x or ""))).strip()


def digest(x):
    return hashlib.sha256(x.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    rows = list(openpyxl.load_workbook(args.xlsx, read_only=True, data_only=True).active.iter_rows(values_only=True))
    names = {clean(r[1]).split("/")[0].strip() for r in rows[1:] if len(r) >= 10 and r[1]}
    names = sorted((n for n in names if len(n) >= 2), key=len, reverse=True)

    def deidentify(text):
        text = clean(text)
        for name in names:
            text = text.replace(name, "患者")
        text = re.sub(r"(?<!\d)1[3-9]\d{9}(?!\d)", "[电话已移除]", text)
        text = re.sub(r"(?<!\d)\d{17}[\dXx](?!\d)", "[证件号已移除]", text)
        return text

    ref = Path(args.reference).read_text(encoding="utf-8")
    formulas = {}
    current = None
    for line in ref.splitlines():
        line = clean(line)
        if not line:
            continue
        if re.fullmatch(r"[\u4e00-\u9fff]{2,10}方", line):
            current = line
            formulas[current] = []
        elif current:
            formulas[current].extend(prescription_items(line))
    assert len(formulas) == 16, ("Unexpected formula count", len(formulas))
    assert all(v and all(x["unit"] == "g" for x in v) for v in formulas.values())
    write_json(out / "formulas.json", formulas)

    cases, seen, duplicates, excluded = [], {}, [], []
    for source_row, row in enumerate(rows[1:], 2):
        if not any(v is not None for v in row):
            continue
        if len(row) < 10 or not all(clean(row[i]) for i in [1, 2, 7, 8, 9]):
            excluded.append({"source_row": source_row, "reason": "required_field_missing"})
            continue
        patient = clean(row[1]).split("/")
        identity = patient[0].strip()
        sex = next((p.strip() for p in patient[1:] if "男" in p or "女" in p), "")
        age = next((p.strip() for p in patient[1:] if re.search(r"\d", p)), "年龄未记录")
        if not sex:
            raise ValueError("Unparsed patient demographics at row " + str(source_row))
        intro = "患者" + sex + "，" + age + "。\n"
        intro += "\n".join(label + "：" + deidentify(row[i]) for label, i in [("主诉", 2), ("症状", 3), ("查体", 4), ("中医四诊信息", 5)] if clean(row[i]))
        syndromes = [s.strip() for s in re.split(r"[、,，;；]", clean(row[7])) if s.strip()]
        gold = {"western_diagnosis": deidentify(row[8]), "tcm_diagnosis": deidentify(row[6]),
                "main_syndrome": syndromes[0], "secondary_syndromes": syndromes[1:], "syndrome_raw": deidentify(row[7]),
                "prescription_raw": deidentify(row[9])}
        key = digest(intro + json.dumps(gold, ensure_ascii=False, sort_keys=True))
        if key in seen:
            duplicates.append({"source_row": source_row, "retained_case": seen[key]})
            continue
        rec = {"id": f"case-{source_row-1:04d}", "source_row": source_row,
               "patient_group": digest("tcm-sft-20261122:" + identity)[:20], "introduction": intro, "gold": gold}
        seen[key] = rec["id"]
        cases.append(rec)

    # Union patient groups and identical name-free prompts before splitting.
    parent = {r["patient_group"]: r["patient_group"] for r in cases}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    by_intro = collections.defaultdict(list)
    for r in cases:
        by_intro[r["introduction"]].append(r)
    for group in by_intro.values():
        for r in group[1:]:
            parent[find(r["patient_group"])] = find(group[0]["patient_group"])
    groups = [find(r["patient_group"]) for r in cases]
    y = [r["gold"]["syndrome_raw"] for r in cases]
    splitter = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)
    folds = list(splitter.split(np.zeros(len(cases)), y, groups))
    test_ids, dev_ids = set(folds[0][1]), set(folds[1][1])
    split = {"train": [], "dev": [], "test": []}
    for i, r in enumerate(cases):
        r["split_group"] = groups[i]
        split["test" if i in test_ids else "dev" if i in dev_ids else "train"].append(r)
    assert not (set(r["split_group"] for r in split["train"]) & set(r["split_group"] for r in split["test"] + split["dev"]))
    assert not (set(r["split_group"] for r in split["test"]) & set(r["split_group"] for r in split["dev"]))
    for name, data in split.items():
        write_jsonl(out / (name + ".jsonl"), data)
    conflicts = [{"case_ids": [r["id"] for r in group], "distinct_targets": len(set(answer_text(r) for r in group))}
                 for group in by_intro.values() if len(set(answer_text(r) for r in group)) > 1]
    report = {"source_sha256": hashlib.sha256(Path(args.xlsx).read_bytes()).hexdigest(), "source_rows": len(rows)-1,
              "retained": len(cases), "patient_name_groups": len(parent), "split_groups": len(set(groups)),
              "removed_exact_duplicates": duplicates, "excluded": excluded, "identical_prompt_conflicts": conflicts,
              "column_correction": {"source_header": rows[0][6], "actual_values": dict(collections.Counter(r["gold"]["tcm_diagnosis"] for r in cases)),
                                    "interpretation": "中医诊断；舌脉来自中医四诊信息列"},
              "formula_count": len(formulas), "formula_reference_policy": "Reference lookup only; no fabricated case targets or synthetic reasoning.",
              "split_seed": 42, "split_method": "StratifiedGroupKFold 10 folds, syndrome stratification; patient names and identical inputs unioned; fold0=test fold1=dev",
              "splits": {name: {"n": len(data), "groups": len(set(r["split_group"] for r in data)),
                                 "syndromes": dict(collections.Counter(r["gold"]["syndrome_raw"] for r in data)),
                                 "western": dict(collections.Counter(r["gold"]["western_diagnosis"] for r in data))} for name, data in split.items()},
              "prescription_policy": "Keep original formula names, modifications, dosage numbers and units; unspecified units remain unspecified. No name-to-herb backfilling in targets.",
              "pii_policy": "Remove patient names and common phone/ID patterns before upload. Group IDs are salted hashes, not patient names."}
    write_json(out / "audit.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
