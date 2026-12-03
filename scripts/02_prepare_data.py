"""Step 2: clean the raw reviews, label them, tag the language and make the splits.

What this step does, in order:
  1. mask links, emails and long numbers (phone / account / CNIC) in the text
  2. drop reviews written mostly in Urdu script (my tokenizer is for Roman script)
  3. drop reviews with fewer than 3 tokens ("good", "nice app", "👍👍"):
     they are almost all 5-star one-liners, they carry no sequence for an RNN
     to learn from, and they would make the positive class even bigger
  4. remove exact duplicates after lower-casing (copy-paste spam and
     "very good app" written by hundreds of people)
  5. label from stars: 1-2 = negative, 3 = neutral, 4-5 = positive
  6. tag each review English or Roman Urdu with the word list in common.py
  7. one fixed, stratified 70 / 15 / 15 split (seed 42), used by BOTH models
  8. build the vocabulary from the training split only

Run:    python scripts/02_prepare_data.py
Output: data/reviews_clean.csv, data/splits/{train,val,test}.csv, models/vocab.json
"""

import json
import re
from collections import Counter

import pandas as pd
from sklearn.model_selection import train_test_split

from common import DATA, MODELS, Vocab, language_of, mask_private, tokenize

SEED = 42


def label_of(stars: int) -> str:
    return "negative" if stars <= 2 else ("neutral" if stars == 3 else "positive")


def mostly_urdu_script(text: str) -> bool:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return False
    arabic = sum(1 for ch in letters if "؀" <= ch <= "ۿ")
    return arabic / len(letters) > 0.5


def main():
    raw = pd.read_json(DATA / "raw" / "reviews_raw.jsonl", lines=True, dtype={"app_version": str})
    raw["date"] = pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")
    log = {"raw": len(raw)}

    raw["text"] = raw["text"].fillna("").map(mask_private)
    raw = raw[raw["text"].str.len() > 0]
    log["after_empty"] = len(raw)

    raw = raw[~raw["text"].map(mostly_urdu_script)]
    log["after_urdu_script"] = len(raw)

    raw["tokens"] = raw["text"].map(tokenize)
    raw["n_tokens"] = raw["tokens"].map(len)
    raw = raw[raw["n_tokens"] >= 3]
    log["after_short"] = len(raw)

    raw["norm"] = raw["text"].str.lower().map(lambda s: re.sub(r"\W+", " ", s).strip())
    raw = raw.drop_duplicates("norm")
    log["after_dedupe"] = len(raw)

    raw["label"] = raw["stars"].map(label_of)
    raw["language"] = raw["tokens"].map(language_of)

    train, rest = train_test_split(raw, test_size=0.30, stratify=raw["label"], random_state=SEED)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest["label"], random_state=SEED)
    raw["split"] = "train"
    raw.loc[val.index, "split"] = "val"
    raw.loc[test.index, "split"] = "test"

    cols = ["key", "app", "date", "app_version", "stars", "label", "language", "n_tokens", "split", "text"]
    clean = raw[cols].sort_values(["app", "date"]).reset_index(drop=True)
    clean.to_csv(DATA / "reviews_clean.csv", index=False)

    (DATA / "splits").mkdir(exist_ok=True)
    for name in ["train", "val", "test"]:
        clean[clean["split"] == name][["key", "label", "language", "n_tokens", "text"]].to_csv(
            DATA / "splits" / f"{name}.csv", index=False)

    MODELS.mkdir(exist_ok=True)
    vocab = Vocab.build(raw.loc[train.index, "tokens"])
    vocab.save(MODELS / "vocab.json")

    summary = {
        "steps": log,
        "final": len(clean),
        "labels": Counter(clean["label"]),
        "languages": Counter(clean["language"]),
        "splits": {s: dict(Counter(clean[clean["split"] == s]["label"])) for s in ["train", "val", "test"]},
        "apps": dict(Counter(clean["app"])),
        "date_range": [clean["date"].min(), clean["date"].max()],
        "vocab_size": len(vocab.itos),
        "token_length_p50_p90_p97": [int(clean["n_tokens"].quantile(q)) for q in (0.5, 0.9, 0.97)],
    }
    (DATA / "summary.json").write_text(json.dumps(summary, indent=2, default=int))
    print(json.dumps(summary, indent=2, default=int))


if __name__ == "__main__":
    main()
