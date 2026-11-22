"""Reference-agreement metrics; shared by model and retrieval baselines."""
import collections
import numpy as np
from common import norm, syndrome_norm, formula_name, prescription_items


def lcs_f1(a, b):
    a, b = norm(a), norm(b)
    if not a or not b:
        return float(a == b)
    row = [0]*(len(b)+1)
    for c in a:
        previous = 0
        for j, d in enumerate(b, 1):
            saved = row[j]
            row[j] = previous+1 if c == d else max(row[j], row[j-1])
            previous = saved
    return 2*row[-1]/(len(a)+len(b))


def macro_f1(gold, pred):
    values = []
    for label in sorted(set(gold)):
        tp = sum(g == label and p == label for g, p in zip(gold, pred))
        fp = sum(g != label and p == label for g, p in zip(gold, pred))
        fn = sum(g == label and p != label for g, p in zip(gold, pred))
        values.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)
    return sum(values)/len(values)


def score(g, p, formulas):
    gs = set(syndrome_norm(x) for x in g["secondary_syndromes"])
    ps = set(syndrome_norm(x) for x in p["secondary_syndromes"])
    gf = formula_name(g["prescription_raw"], formulas)
    pf = formula_name(p["prescription_raw"], formulas)
    gh = {norm(x["herb"]) for x in prescription_items(g["prescription_raw"])}
    ph = {norm(x["herb"]) for x in prescription_items(p["prescription_raw"])}
    gd = {(norm(x["herb"]), x["dose"], x["unit"]) for x in prescription_items(g["prescription_raw"])}
    pd = {(norm(x["herb"]), x["dose"], x["unit"]) for x in prescription_items(p["prescription_raw"])}
    return {"format_complete": int(p["format_complete"]),
            "western_exact": int(norm(g["western_diagnosis"]) == norm(p["western_diagnosis"])),
            "main_syndrome_exact": int(syndrome_norm(g["main_syndrome"]) == syndrome_norm(p["main_syndrome"])),
            "syndrome_combination_exact": int(syndrome_norm(g["main_syndrome"]) == syndrome_norm(p["main_syndrome"]) and gs == ps),
            "secondary_tp": len(gs & ps), "secondary_fp": len(ps-gs), "secondary_fn": len(gs-ps),
            "formula_eligible": int(gf is not None), "formula_exact": int(gf is not None and gf == pf),
            "explicit_herb_tp": len(gh & ph), "explicit_herb_fp": len(ph-gh), "explicit_herb_fn": len(gh-ph),
            "explicit_herb_gold_count": len(gh),
            "dose_pair_tp": len(gd & pd), "dose_pair_fp": len(pd-gd), "dose_pair_fn": len(gd-pd),
            "prescription_exact": int(norm(g["prescription_raw"]) == norm(p["prescription_raw"])),
            "prescription_character_lcs_f1": lcs_f1(g["prescription_raw"], p["prescription_raw"])}


def aggregate(rows):
    n = len(rows)
    scores = [r["scores"] for r in rows]
    result = {k: sum(s[k] for s in scores)/n for k in ["format_complete", "western_exact", "main_syndrome_exact", "syndrome_combination_exact", "prescription_exact", "prescription_character_lcs_f1"]}
    for prefix in ["secondary", "explicit_herb", "dose_pair"]:
        tp, fp, fn = [sum(s[prefix+"_"+k] for s in scores) for k in ["tp", "fp", "fn"]]
        result[prefix+"_micro_precision"] = tp/(tp+fp) if tp+fp else 0.0
        result[prefix+"_micro_recall"] = tp/(tp+fn) if tp+fn else 0.0
        result[prefix+"_micro_f1"] = 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0
    eligible = sum(s["formula_eligible"] for s in scores)
    result["formula_exact_on_named_gold"] = sum(s["formula_exact"] for s in scores)/eligible if eligible else None
    result["formula_eligible_n"] = eligible
    result["western_macro_f1"] = macro_f1([norm(r["gold"]["western_diagnosis"]) for r in rows], [norm(r["prediction"]["western_diagnosis"]) for r in rows])
    result["syndrome_per_class"] = {}
    result["western_per_class"] = {}
    for field, metric, dest in [("western_diagnosis", "western_exact", "western_per_class"), ("syndrome_raw", "syndrome_combination_exact", "syndrome_per_class")]:
        for label in sorted(set(r["gold"][field] for r in rows)):
            subset = [r for r in rows if r["gold"][field] == label]
            result[dest][label] = {"n": len(subset), "correct": sum(r["scores"][metric] for r in subset), "accuracy": sum(r["scores"][metric] for r in subset)/len(subset)}
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r["split_group"]].append(r["scores"])
    keys = list(groups)
    rng = np.random.default_rng(42)
    ci = {k: [] for k in ["western_exact", "syndrome_combination_exact", "prescription_character_lcs_f1"]}
    for _ in range(2000):
        sample = [s for i in rng.integers(0, len(keys), len(keys)) for s in groups[keys[i]]]
        for k in ci:
            ci[k].append(sum(s[k] for s in sample)/len(sample))
    result["patient_cluster_bootstrap_95ci"] = {k: np.quantile(v, [0.025, 0.975]).tolist() for k, v in ci.items()}
    return {"n": n, "patient_groups": len(groups), "metrics": result}
