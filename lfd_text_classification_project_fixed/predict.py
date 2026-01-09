from __future__ import annotations

import argparse
from pathlib import Path
import joblib

def main():
    ap = argparse.ArgumentParser(description="Predict the author label for an input text using the saved best model.")
    ap.add_argument("--model", type=str, default="models/best_model.joblib")
    ap.add_argument("--text", type=str, default=None, help="Text to classify. If omitted, reads from stdin.")
    args = ap.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        raise SystemExit(f"Model not found: {model_path}. Run train.py first.")

    model = joblib.load(model_path)

    if args.text is None:
        print("Paste text then press Ctrl+Z (Windows) / Ctrl+D (Linux/macOS):")
        text = ""
        try:
            while True:
                line = input()
                text += line + "\n"
        except EOFError:
            pass
    else:
        text = args.text

    pred = model.predict([text])[0]
    print(pred)

if __name__ == "__main__":
    main()
