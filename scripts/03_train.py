"""Step 3: train one model (plain RNN or LSTM) from scratch.

Both models get the same everything: data split, vocabulary, embedding size (100),
hidden size (128), dropout, optimiser (Adam, lr 0.001), batch size (64), gradient
clipping (1.0), at most 15 epochs, and early stopping when the validation macro-F1
has not improved for 4 epochs. The best epoch (by validation macro-F1) is saved.

Imbalance: after cleaning, 58% of reviews are negative, 36% positive and only 5% neutral
(3 stars). I keep the real mix in validation and test, so the scores are honest, and
instead weight the loss by inverse class frequency, so a mistake on a rare neutral
review costs more than a mistake on a common negative one. I did not throw data away
to balance the classes, because neutral would then leave only about 1,100 reviews
per class to learn from.

Run:    python scripts/03_train.py --cell rnn
        python scripts/03_train.py --cell lstm
Output: models/<cell>.pt, results/history_<cell>.json
"""

import argparse
import json
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn

from common import LABELS, MODELS, PAD, RESULTS, DATA, ReviewClassifier, Vocab, tokenize

SIZES = {"emb_dim": 100, "hidden": 128, "dropout": 0.3}
BATCH, LR, MAX_EPOCHS, PATIENCE, CLIP, SEED = 64, 1e-3, 15, 4, 1.0, 42


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def encode_split(name, vocab):
    df = pd.read_csv(DATA / "splits" / f"{name}.csv")
    ids = [vocab.encode(tokenize(t)) for t in df["text"]]
    y = [LABELS.index(l) for l in df["label"]]
    return ids, np.array(y)


def batches(ids, y, shuffle):
    order = np.random.permutation(len(ids)) if shuffle else np.arange(len(ids))
    for s in range(0, len(order), BATCH):
        idx = order[s:s + BATCH]
        seqs = [ids[i] for i in idx]
        lengths = torch.tensor([len(q) for q in seqs])
        x = torch.full((len(seqs), int(lengths.max())), PAD, dtype=torch.long)
        for row, q in enumerate(seqs):
            x[row, :len(q)] = torch.tensor(q)
        yield x, lengths, torch.tensor(y[idx])


def evaluate(model, ids, y, loss_fn):
    model.eval()
    preds, total = [], 0.0
    with torch.no_grad():
        for x, lengths, t in batches(ids, y, shuffle=False):
            logits = model(x, lengths)
            total += loss_fn(logits, t).item() * len(t)
            preds.append(logits.argmax(1).numpy())
    p = np.concatenate(preds)
    return total / len(y), float((p == y).mean()), float(f1_score(y, p, average="macro"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", choices=["rnn", "lstm"], required=True)
    args = ap.parse_args()

    torch.set_num_threads(1)      # the machine is shared; keep training polite
    set_seed(SEED)
    vocab = Vocab.load(MODELS / "vocab.json")
    tr_ids, tr_y = encode_split("train", vocab)
    va_ids, va_y = encode_split("val", vocab)

    counts = np.bincount(tr_y, minlength=len(LABELS))
    weights = torch.tensor(counts.sum() / (len(LABELS) * counts), dtype=torch.float)
    print("train counts", dict(zip(LABELS, counts.tolist())), "loss weights", [round(w, 2) for w in weights.tolist()])

    model = ReviewClassifier(args.cell, len(vocab.itos), **SIZES)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    history, best, bad = [], -1.0, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        t0, run, seen = time.time(), 0.0, 0
        for x, lengths, t in batches(tr_ids, tr_y, shuffle=True):
            opt.zero_grad()
            loss = loss_fn(model(x, lengths), t)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            opt.step()
            run += loss.item() * len(t)
            seen += len(t)
        va_loss, va_acc, va_f1 = evaluate(model, va_ids, va_y, loss_fn)
        row = {"epoch": epoch, "train_loss": run / seen, "val_loss": va_loss, "val_acc": va_acc,
               "val_macro_f1": va_f1, "seconds": round(time.time() - t0, 1)}
        history.append(row)
        print(f"{args.cell} epoch {epoch:2d}  train {row['train_loss']:.3f}  val {va_loss:.3f}  "
              f"acc {va_acc:.3f}  macroF1 {va_f1:.3f}  ({row['seconds']}s)", flush=True)
        if va_f1 > best:
            best, bad = va_f1, 0
            torch.save({"state_dict": model.state_dict(), "sizes": SIZES, "epoch": epoch,
                        "val_macro_f1": va_f1, "params": n_params}, MODELS / f"{args.cell}.pt")
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f"stopping: no val macro-F1 gain for {PATIENCE} epochs")
                break

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"history_{args.cell}.json").write_text(json.dumps(
        {"cell": args.cell, "params": n_params, "best_val_macro_f1": best, "history": history,
         "settings": {**SIZES, "batch": BATCH, "lr": LR, "max_epochs": MAX_EPOCHS,
                      "patience": PATIENCE, "clip": CLIP, "seed": SEED}}, indent=2))
    print(f"best val macro-F1 {best:.3f}; {n_params:,} parameters")


if __name__ == "__main__":
    main()
