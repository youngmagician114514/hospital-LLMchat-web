"""Formula alias scoring shared by selection and reporting."""
from common import formula_reference_name

ALIAS_KEY = "formula_alias_on_named_gold"
ALIAS_WEIGHTS = {
    "format_complete": .10, "western_exact": .25,
    "syndrome_combination_exact": .25, ALIAS_KEY: .20,
    "explicit_herb_micro_f1": .20,
}


def alias_counts(rows, formulas):
    """Count reference-recognized gold names, including explicit 方/汤 aliases."""
    count = correct = 0
    for row in rows:
        gold = formula_reference_name(row["gold"]["prescription_raw"], formulas)
        pred = formula_reference_name(row["prediction"]["prescription_raw"], formulas)
        count += gold is not None
        correct += gold is not None and gold == pred
    return {"n": count, "correct": correct,
            "accuracy": correct/count if count else None}
