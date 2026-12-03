"""Step 5: export both trained models to ONNX for the website, and check they still agree.

The website runs the models in the browser with onnxruntime-web, one review at a time,
so the exported graph takes a single review of any length (no padding) and returns
the three class probabilities.

Check: every test review is classified by PyTorch (batched, padded) and by ONNX Runtime
(one at a time). The script fails if any label differs or a probability differs by
more than 1e-4.

Run:    python scripts/05_export_onnx.py
Output: models/rnn.onnx, models/lstm.onnx, copies in web/models/, web/models/vocab.json
"""

import json
import shutil

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch

from common import MODELS, PAD, ROOT, DATA, SingleReview, load_model, tokenize

WEB = ROOT / "web" / "models"


def main():
    WEB.mkdir(parents=True, exist_ok=True)
    test = pd.read_csv(DATA / "splits" / "test.csv")
    report = {}
    for cell in ("rnn", "lstm"):
        model, vocab = load_model(cell)
        single = SingleReview(model).eval()
        dummy = torch.tensor([[5, 6, 7, 8]], dtype=torch.long)
        path = MODELS / f"{cell}.onnx"
        torch.onnx.export(single, (dummy,), str(path), input_names=["ids"], output_names=["probs"],
                          dynamic_axes={"ids": {1: "tokens"}}, opset_version=17, dynamo=False)

        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        max_diff, label_mismatch = 0.0, 0
        for s in range(0, len(test), 256):
            texts = test["text"].iloc[s:s + 256].tolist()
            seqs = [vocab.encode(tokenize(t)) for t in texts]
            lengths = torch.tensor([len(q) for q in seqs])
            x = torch.full((len(seqs), int(lengths.max())), PAD, dtype=torch.long)
            for i, q in enumerate(seqs):
                x[i, :len(q)] = torch.tensor(q)
            with torch.no_grad():
                p_torch = torch.softmax(model(x, lengths), dim=1).numpy()
            for i, q in enumerate(seqs):
                p_onnx = sess.run(None, {"ids": np.array([q], dtype=np.int64)})[0][0]
                max_diff = max(max_diff, float(np.abs(p_onnx - p_torch[i]).max()))
                label_mismatch += int(p_onnx.argmax() != p_torch[i].argmax())
        report[cell] = {"max_prob_diff": max_diff, "label_mismatches": label_mismatch,
                        "reviews_checked": len(test), "onnx_kb": round(path.stat().st_size / 1024)}
        print(cell, report[cell])
        assert label_mismatch == 0 and max_diff < 1e-4, f"{cell}: ONNX and PyTorch disagree"
        shutil.copy(path, WEB / path.name)

    shutil.copy(MODELS / "vocab.json", WEB / "vocab.json")
    (ROOT / "results" / "onnx_check.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
