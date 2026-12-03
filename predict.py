"""Classify a review with either trained model.

    python predict.py "app acha hai lekin login bohat slow hai"
    python predict.py --model rnn "not good at all"
    python predict.py --model both "paise kat gaye lekin transfer nahi hua"
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
from common import LABELS, language_of, load_model, mask_private, tokenize  # noqa: E402


def classify(cell: str, text: str):
    model, vocab = load_model(cell)
    ids = vocab.encode(tokenize(mask_private(text)))
    with torch.no_grad():
        probs = torch.softmax(model(torch.tensor([ids]), torch.tensor([len(ids)])), dim=1)[0]
    return {label: round(float(p), 3) for label, p in zip(LABELS, probs)}


def main():
    ap = argparse.ArgumentParser(description="Sentiment of a Pakistani app review (English or Roman Urdu)")
    ap.add_argument("text", help="the review text, in quotes")
    ap.add_argument("--model", choices=["rnn", "lstm", "both"], default="lstm")
    args = ap.parse_args()
    print(f"language guess: {language_of(tokenize(mask_private(args.text))).replace('_', ' ')}")
    for cell in (["rnn", "lstm"] if args.model == "both" else [args.model]):
        probs = classify(cell, args.text)
        best = max(probs, key=probs.get)
        print(f"{cell.upper():5s} -> {best} ({probs[best]:.0%})   {probs}")


if __name__ == "__main__":
    main()
