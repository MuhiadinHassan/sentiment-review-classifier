"""Render the saved evaluation metrics as a readable Markdown table."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    data = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))
    lines = [
        "# Held-out evaluation",
        "",
        "Class 0 is negative and class 1 is positive. Confusion matrices use true classes as rows and predicted classes as columns, in order 0, 1.",
        "",
        "| Approach | Accuracy | Class | Precision | Recall | F1 | Confusion matrix |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for approach in data["approaches"]:
        test = approach["test"]
        for label in ("0", "1"):
            scores = test["per_class"][label]
            matrix = str(test["confusion_matrix"]) if label == "0" else " "
            lines.append(
                f"| {approach['name']} | {test['accuracy']:.4f} | {label} | "
                f"{scores['precision']:.4f} | {scores['recall']:.4f} | "
                f"{scores['f1-score']:.4f} | {matrix} |"
            )
    (ROOT / "results" / "evaluation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
