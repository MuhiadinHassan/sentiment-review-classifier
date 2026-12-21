"""Train on one split, select on validation F1, and evaluate on held-out data."""
import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from data_processing import ROOT, RESULTS, load_clean_data, main as process_data
from render_results import main as render_results

SEED = 42
MODEL = ROOT / "models" / "best_model.joblib"
NEW_TEXTS = [
    "The headphones sound clear and the battery lasts all day.",
    "The package arrived broken and the seller never replied.",
    "The film was slow at first but the ending made me smile.",
]


def scores(y, predictions):
    report = classification_report(y, predictions, labels=[0, 1], output_dict=True, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "macro_f1": float(f1_score(y, predictions, average="macro", zero_division=0)),
        "per_class": {str(i): {k: float(report[str(i)][k]) for k in ("precision", "recall", "f1-score", "support")} for i in (0, 1)},
        "confusion_matrix": confusion_matrix(y, predictions, labels=[0, 1]).tolist(),
    }


def main():
    rows, stats = load_clean_data()
    process_data()
    texts = [r[0] for r in rows]
    labels = [r[1] for r in rows]
    ids = np.arange(len(rows))
    train, test = train_test_split(ids, test_size=0.2, random_state=SEED, stratify=labels)
    train, val = train_test_split(train, test_size=0.25, random_state=SEED, stratify=[labels[i] for i in train])
    take = lambda values, indexes: [values[i] for i in indexes]
    xtr, ytr = take(texts, train), take(labels, train)
    xval, yval = take(texts, val), take(labels, val)
    xte, yte = take(texts, test), take(labels, test)
    # Preserve common negators in the stop word experiment.
    stops = sorted(set(ENGLISH_STOP_WORDS) - {"not", "no", "never", "nor"})
    configs = [
        ("TF-IDF + Logistic Regression", LogisticRegression(max_iter=1000, random_state=SEED), None),
        ("TF-IDF + Multinomial Naive Bayes", MultinomialNB(), None),
        ("TF-IDF + Linear SVM", LinearSVC(random_state=SEED), None),
        ("TF-IDF + Logistic Regression + stop words", LogisticRegression(max_iter=1000, random_state=SEED), stops),
    ]
    models, results = [], []
    for name, estimator, stop_words in configs:
        pipeline = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, stop_words=stop_words), estimator)
        pipeline.fit(xtr, ytr)
        val_scores = scores(yval, pipeline.predict(xval))
        models.append(pipeline)
        results.append({"name": name, "validation": val_scores})
    # Choose before examining test metrics. Stable order breaks ties.
    winner = max(range(len(results)), key=lambda i: results[i]["validation"]["macro_f1"])
    for i, pipeline in enumerate(models):
        results[i]["test"] = scores(yte, pipeline.predict(xte))
    best = models[winner]
    predictions = best.predict(xte)
    mistakes = [
        {"text": xte[i], "actual": int(yte[i]), "predicted": int(predictions[i])}
        for i in range(len(yte)) if yte[i] != predictions[i]
    ][:5]
    checks = [{"text": text, "prediction": int(pred)} for text, pred in zip(NEW_TEXTS, best.predict(NEW_TEXTS))]
    payload = {
        "seed": SEED, "split": {"train": len(train), "validation": len(val), "test": len(test)},
        "exploration": stats, "selection_rule": "highest validation macro F1",
        "best_model": results[winner]["name"], "approaches": results,
        "mistakes": mistakes, "new_text_predictions": checks,
    }
    RESULTS.mkdir(exist_ok=True)
    MODEL.parent.mkdir(exist_ok=True)
    joblib.dump(best, MODEL)
    (RESULTS / "metrics.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    render_results()
    lines = ["| Approach | Validation macro F1 | Test accuracy | Test macro F1 |", "|---|---:|---:|---:|"]
    for row in results:
        lines.append(f"| {row['name']} | {row['validation']['macro_f1']:.4f} | {row['test']['accuracy']:.4f} | {row['test']['macro_f1']:.4f} |")
    summary = "\n".join(lines) + f"\n\nSelected: {results[winner]['name']} (highest validation macro F1).\n"
    (RESULTS / "comparison.md").write_text(summary, encoding="utf-8")
    print(summary)
    print(json.dumps({"mistakes": mistakes, "new_text_predictions": checks}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
