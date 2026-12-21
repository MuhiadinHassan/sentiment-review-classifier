"""Predict sentiment for text supplied on the command line."""
import argparse
import joblib
from data_processing import ROOT, clean_text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("text")
    args = parser.parse_args()
    model = joblib.load(ROOT / "models" / "best_model.joblib")
    label = int(model.predict([clean_text(args.text)])[0])
    print("positive" if label == 1 else "negative")


if __name__ == "__main__":
    main()
