"""Step 4: compare the two models on the same held-out test set.

Everything here is computed on data/splits/test.csv, which neither model saw while
training or while choosing its best epoch.

Outputs (results/):
  metrics.json       accuracy, macro-F1, per-class scores, confusion matrices,
                     scores by review length, by language and on negation reviews
  examples.json      real test reviews with both models' predictions
  probes.json        a few sentences I wrote myself to poke at negation
  figures/*.png      training curves, confusion matrices, length and language charts
"""

import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from common import LABELS, PAD, RESULTS, DATA, load_model, tokenize

FIG = RESULTS / "figures"
COLORS = {"rnn": "#C98A1B", "lstm": "#2E5E3E"}      # amber = plain RNN, forest green = LSTM
NAMES = {"rnn": "Plain RNN", "lstm": "LSTM"}
NEGATION = re.compile(r"\b(not|no|never|dont|don't|didnt|didn't|doesnt|doesn't|isnt|isn't|cant|can't|"
                      r"wont|won't|nahi|nhi|nai|nahin|mat|na)\b")
BUCKETS = [(3, 10, "3-10"), (11, 25, "11-25"), (26, 50, "26-50"), (51, 10_000, "51+")]

# Sentences I wrote to test negation and mixed language. The "expected" label is my own judgement.
PROBES = [
    ("acha app hai, sab kaam asani se ho jata hai", "positive"),
    ("app acha nahi hai, har dafa error aata hai", "negative"),
    ("not good at all, money stuck for three days", "negative"),
    ("not bad, works fine most of the time", "positive"),
    ("pehle acha tha ab bilkul bakwas ho gaya hai", "negative"),
    ("paise kat gaye lekin transfer nahi hua", "negative"),
    ("good app but login is very slow sometimes", "neutral"),
    ("never had a single problem, very smooth", "positive"),
    ("customer support ne masla hal kar diya shukriya", "positive"),
    ("theek hai, kuch features ki kami hai", "neutral"),
]


def predict_all(model, vocab, texts):
    probs = []
    with torch.no_grad():
        for s in range(0, len(texts), 128):
            seqs = [vocab.encode(tokenize(t)) for t in texts[s:s + 128]]
            lengths = torch.tensor([len(q) for q in seqs])
            x = torch.full((len(seqs), int(lengths.max())), PAD, dtype=torch.long)
            for i, q in enumerate(seqs):
                x[i, :len(q)] = torch.tensor(q)
            probs.append(torch.softmax(model(x, lengths), dim=1).numpy())
    return np.concatenate(probs)


def scores(y, p):
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=range(3), zero_division=0)
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro", labels=range(3), zero_division=0)),
        "per_class": {LABELS[i]: {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i]),
                                  "support": int(sup[i])} for i in range(3)},
    }


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#e4e2da", linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
                         "axes.edgecolor": "#888", "figure.dpi": 150})
    test = pd.read_csv(DATA / "splits" / "test.csv")
    y = np.array([LABELS.index(l) for l in test["label"]])
    texts = test["text"].tolist()

    probs, preds, metrics = {}, {}, {}
    for cell in ("rnn", "lstm"):
        model, vocab = load_model(cell)
        probs[cell] = predict_all(model, vocab, texts)
        preds[cell] = probs[cell].argmax(1)
        m = scores(y, preds[cell])
        m["confusion"] = confusion_matrix(y, preds[cell], labels=range(3)).tolist()
        m["by_length"] = {}
        for lo, hi, name in BUCKETS:
            mask = test["n_tokens"].between(lo, hi).to_numpy()
            m["by_length"][name] = scores(y[mask], preds[cell][mask])
        m["by_language"] = {}
        for lang in ("english", "roman_urdu"):
            mask = (test["language"] == lang).to_numpy()
            m["by_language"][lang] = scores(y[mask], preds[cell][mask])
        neg_mask = test["text"].str.lower().map(lambda t: bool(NEGATION.search(t))).to_numpy()
        m["negation_reviews"] = scores(y[neg_mask], preds[cell][neg_mask])
        m["no_negation_reviews"] = scores(y[~neg_mask], preds[cell][~neg_mask])
        hist = json.loads((RESULTS / f"history_{cell}.json").read_text())
        m["params"] = hist["params"]
        m["best_epoch"] = max(hist["history"], key=lambda r: r["val_macro_f1"])["epoch"]
        m["epochs_run"] = len(hist["history"])
        m["seconds_per_epoch"] = float(np.mean([r["seconds"] for r in hist["history"]]))
        metrics[cell] = m

    both_right = (preds["rnn"] == y) & (preds["lstm"] == y)
    metrics["agreement"] = {
        "same_prediction": float((preds["rnn"] == preds["lstm"]).mean()),
        "both_right": float(both_right.mean()),
        "only_lstm_right": float(((preds["lstm"] == y) & (preds["rnn"] != y)).mean()),
        "only_rnn_right": float(((preds["rnn"] == y) & (preds["lstm"] != y)).mean()),
        "both_wrong": float(((preds["rnn"] != y) & (preds["lstm"] != y)).mean()),
    }
    metrics["test_size"] = int(len(y))
    metrics["test_labels"] = {l: int((y == i).sum()) for i, l in enumerate(LABELS)}
    metrics["test_languages"] = test["language"].value_counts().to_dict()
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # ---- example predictions: short, real test reviews from each agree/disagree group
    rows = []
    groups = [
        ("both right", both_right),
        ("only LSTM right", (preds["lstm"] == y) & (preds["rnn"] != y)),
        ("only RNN right", (preds["rnn"] == y) & (preds["lstm"] != y)),
        ("both wrong", (preds["rnn"] != y) & (preds["lstm"] != y)),
    ]
    rng = np.random.default_rng(7)
    for name, mask in groups:
        idx = np.where(mask & test["n_tokens"].between(6, 40).to_numpy())[0]
        for i in rng.permutation(idx)[:12]:
            rows.append({"group": name, "text": texts[i], "label": LABELS[y[i]], "language": test["language"][i],
                         "n_tokens": int(test["n_tokens"][i]),
                         "rnn": {"label": LABELS[preds["rnn"][i]], "conf": float(probs["rnn"][i].max())},
                         "lstm": {"label": LABELS[preds["lstm"][i]], "conf": float(probs["lstm"][i].max())}})
    (RESULTS / "examples_pool.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))

    # ---- probes
    probe_out = []
    for cell in ("rnn", "lstm"):
        model, vocab = load_model(cell)
        p = predict_all(model, vocab, [t for t, _ in PROBES])
        for k, (t, exp) in enumerate(PROBES):
            if cell == "rnn":
                probe_out.append({"text": t, "expected": exp})
            probe_out[k][cell] = {"label": LABELS[int(p[k].argmax())], "conf": float(p[k].max())}
    (RESULTS / "probes.json").write_text(json.dumps(probe_out, indent=2, ensure_ascii=False))

    # ---- figures
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for cell in ("rnn", "lstm"):
        h = json.loads((RESULTS / f"history_{cell}.json").read_text())["history"]
        ep = [r["epoch"] for r in h]
        axes[0].plot(ep, [r["train_loss"] for r in h], color=COLORS[cell], linestyle="--", label=f"{NAMES[cell]} train")
        axes[0].plot(ep, [r["val_loss"] for r in h], color=COLORS[cell], label=f"{NAMES[cell]} validation")
        axes[1].plot(ep, [r["val_macro_f1"] for r in h], color=COLORS[cell], marker="o", markersize=3, label=NAMES[cell])
    axes[0].set_title("Loss per epoch")
    axes[0].set_xlabel("epoch")
    axes[1].set_title("Validation macro-F1 per epoch")
    axes[1].set_xlabel("epoch")
    for ax in axes:
        style(ax)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "training_curves.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4))
    for ax, cell in zip(axes, ("rnn", "lstm")):
        cm = np.array(metrics[cell]["confusion"])
        cmap = matplotlib.colors.LinearSegmentedColormap.from_list("c", ["#fbfaf5", COLORS[cell]])
        ax.imshow(cm / cm.sum(1, keepdims=True), cmap=cmap, vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                frac = cm[i, j] / cm[i].sum()
                ax.text(j, i, f"{cm[i, j]}\n{frac:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if frac > 0.55 else "#222")
        ax.set_xticks(range(3), LABELS)
        ax.set_yticks(range(3), LABELS)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true (from stars)")
        ax.set_title(f"{NAMES[cell]}  (macro-F1 {metrics[cell]['macro_f1']:.2f})")
    fig.tight_layout()
    fig.savefig(FIG / "confusion_matrices.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), gridspec_kw={"width_ratios": [4, 2.4]})
    x = np.arange(len(BUCKETS))
    for k, cell in enumerate(("rnn", "lstm")):
        vals = [metrics[cell]["by_length"][b[2]]["macro_f1"] for b in BUCKETS]
        axes[0].bar(x + (k - 0.5) * 0.38, vals, 0.38, color=COLORS[cell], label=NAMES[cell])
        langs = ["english", "roman_urdu"]
        axes[1].bar(np.arange(2) + (k - 0.5) * 0.38, [metrics[cell]["by_language"][l]["macro_f1"] for l in langs],
                    0.38, color=COLORS[cell], label=NAMES[cell])
    counts = [metrics["rnn"]["by_length"][b[2]]["n"] for b in BUCKETS]
    axes[0].set_xticks(x, [f"{b[2]} tokens\n(n={c})" for b, c in zip(BUCKETS, counts)])
    axes[0].set_title("Macro-F1 by review length")
    lc = [metrics["rnn"]["by_language"][l]["n"] for l in ("english", "roman_urdu")]
    axes[1].set_xticks(range(2), [f"English\n(n={lc[0]})", f"Roman Urdu\n(n={lc[1]})"])
    axes[1].set_title("Macro-F1 by language")
    for ax in axes:
        style(ax)
        ax.set_ylim(0, 1)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "length_and_language.png")
    plt.close(fig)

    for cell in ("rnn", "lstm"):
        m = metrics[cell]
        print(f"{NAMES[cell]:9s} acc {m['accuracy']:.3f}  macroF1 {m['macro_f1']:.3f}  "
              + "  ".join(f"{l} F1 {m['per_class'][l]['f1']:.2f}" for l in LABELS))
    print("agreement", metrics["agreement"])


if __name__ == "__main__":
    main()
