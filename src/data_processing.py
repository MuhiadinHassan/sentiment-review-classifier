"""Read and clean the UCI sentence files without fitting a vocabulary."""
from collections import Counter
from pathlib import Path
import csv
import html
import re

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset"
RESULTS = ROOT / "results"
FILES = {
    "amazon": "amazon_cells_labelled.txt",
    "imdb": "imdb_labelled.txt",
    "yelp": "yelp_labelled.txt",
}


def clean_text(text):
    """Decode entities, remove markup, and collapse whitespace."""
    text = html.unescape(str(text))
    text = re.sub(r"<[^>]*>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_clean_data():
    rows = []
    missing = invalid = 0
    for domain, filename in FILES.items():
        with (DATA / filename).open(encoding="utf-8-sig", errors="replace") as handle:
            for line in handle:
                if not line.strip():
                    continue
                parts = line.rstrip("\r\n").rsplit("\t", 1)
                if len(parts) != 2 or parts[1].strip() not in {"0", "1"}:
                    invalid += 1
                    continue
                text, label = parts[0], int(parts[1].strip())
                if not clean_text(text):
                    missing += 1
                rows.append((clean_text(text), label, domain))
    groups = {}
    for text, label, domain in rows:
        if text:
            groups.setdefault(text.casefold(), []).append((text, label, domain))
    conflicts = sum(len({r[1] for r in group}) > 1 for group in groups.values())
    clean = [group[0] for group in groups.values() if len({r[1] for r in group}) == 1]
    lengths = [len(text.split()) for text, _, _ in rows if text]
    stats = {
        "parsed_documents": len(rows), "missing_text": missing, "invalid_lines": invalid,
        "duplicate_rows": sum(len(g) - 1 for g in groups.values()),
        "conflicting_text_groups_removed": conflicts, "clean_documents": len(clean),
        "raw_class_counts": dict(Counter(str(r[1]) for r in rows)),
        "clean_class_counts": dict(Counter(str(r[1]) for r in clean)),
        "clean_domains": dict(Counter(r[2] for r in clean)),
        "word_length_min": min(lengths), "word_length_max": max(lengths),
        "word_length_mean": round(sum(lengths) / len(lengths), 2),
    }
    return clean, stats


def main():
    rows, stats = load_clean_data()
    DATA.mkdir(exist_ok=True)
    with (DATA / "clean_sentences.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "label", "domain"])
        writer.writerows(rows)
    for key, value in stats.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
