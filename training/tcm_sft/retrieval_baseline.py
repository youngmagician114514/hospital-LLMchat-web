"""A non-generative, train-only character TF-IDF nearest-neighbor comparator."""
import argparse
import json
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from common import read_jsonl, write_jsonl, write_json, answer_text, parse_output
from metrics import score, aggregate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)
    train, test = read_jsonl(data / "train.jsonl"), read_jsonl(data / "test.jsonl")
    formulas = json.loads((data / "formulas.json").read_text(encoding="utf-8"))
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), sublinear_tf=True)
    train_vectors = vectorizer.fit_transform([r["introduction"] for r in train])
    similarity = linear_kernel(vectorizer.transform([r["introduction"] for r in test]), train_vectors)
    rows = []
    for case, scores in zip(test, similarity):
        index = int(scores.argmax())
        source = train[index]
        assert source["split_group"] != case["split_group"]
        text = answer_text(source)
        prediction = parse_output(text)
        rows.append({"id": case["id"], "split_group": case["split_group"], "gold": case["gold"],
            "retrieved_case_id": source["id"], "similarity": float(scores[index]), "text": text, "prediction": prediction,
            "scores": score(case["gold"], prediction, formulas)})
    write_jsonl(out / "predictions.jsonl", rows)
    report = aggregate(rows)
    report["method"] = "Character TF-IDF 2..4-grams, train-only vocabulary and IDF, top-1 cosine, copy training case target; no model or test tuning"
    write_json(out / "metrics.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
