# Pakistani App Review Sentiment: RNN vs LSTM

Deep Learning, Part B. I collected 28,762 Google Play reviews of 23 Pakistani apps, in English and Roman Urdu, and trained a **plain RNN** and an **LSTM** from scratch to label each review **negative, neutral or positive**. Both models use the same data, splits, vocabulary and sizes, so the only real difference is the recurrent cell.

- **Live demo:** [https://app-review-sentiment.vercel.app](https://app-review-sentiment.vercel.app)
- **Report (PDF):** [report/Hassan_Ali_Mehdi_RNN_vs_LSTM_report.pdf](report/Hassan_Ali_Mehdi_RNN_vs_LSTM_report.pdf)
- **Presentation video:** [https://youtu.be/8OMMnl00S2Q](https://youtu.be/8OMMnl00S2Q) (second copy: [MP4 in the v1.0 release](https://github.com/Hassan-Ali-Mehdi-3024/app-review-sentiment/releases/download/v1.0/Pakistani_App_Review_Sentiment_film_1080p60.mp4))
- **Dataset:** [data/reviews_clean.csv](data/reviews_clean.csv) (28,762 reviews, 6.9 MB)

**LinkedIn:** Due to legal commitments with the company where I work, I can't use my LinkedIn for personal use while I'm employed there.

## Results on the test set

Same 4,315 held-out reviews for both models (never used for training or for choosing the best epoch). Macro-F1 is the main score because neutral reviews are only about 5% of the data.

| | Plain RNN | LSTM |
|---|---:|---:|
| Accuracy | 0.760 | 0.794 |
| **Macro-F1** | **0.576** | **0.608** |
| F1 negative | 0.846 | 0.862 |
| F1 neutral | 0.110 | 0.158 |
| F1 positive | 0.771 | 0.804 |
| Macro-F1, Roman Urdu reviews (404) | 0.502 | 0.514 |
| Macro-F1, reviews with a negation word (2,035) | 0.462 | 0.518 |
| Macro-F1, reviews over 50 tokens (1,109) | 0.509 | 0.551 |
| Trainable parameters | 981,027 | 1,069,347 |
| Best epoch / epochs run | 8 / 12 | 9 / 13 |

![Training curves](results/figures/training_curves.png)
![Confusion matrices](results/figures/confusion_matrices.png)
![Scores by length and language](results/figures/length_and_language.png)

## Where each model did well or struggled

- **The LSTM wins overall**: macro-F1 0.608 vs 0.576, accuracy 79.4% vs 76.0%, and it is ahead on all three classes.
- **Long reviews**: the plain RNN falls from 0.563 (3–10 tokens) to 0.509 (over 50 tokens); the LSTM falls less, 0.577 to 0.551. Its biggest lead is on 26–50 tokens (0.599 vs 0.544).
- **Negation** (reviews with not / never / nahi / nhi…, 2,035 of the test reviews): LSTM 0.518, RNN 0.462. Positive reviews that contain a negative word are the hard case (positive F1 0.47 vs 0.38).
- **Roman Urdu** is harder for both (0.502 and 0.514 vs 0.581 and 0.615 in English) and the LSTM's lead almost disappears there.
- **Neutral (3 stars)** defeats both: F1 0.11 and 0.16. Star ratings are a noisy label for this class.
- **The RNN is cheaper**: about 32 s per epoch against 56 s on one CPU thread, and the two agree on 82% of test reviews.
- Both models over-fit quickly: validation loss rises after epoch 2–3 while macro-F1 still improves until epoch 8 (RNN) and 9 (LSTM), which is why early stopping uses macro-F1.

## The data: how I collected it

1. **Apps.** 23 apps people in Pakistan use daily: JazzCash, Easypaisa, SadaPay, NayaPay, Zindigi, UPaisa, HBL Mobile, UBL Digital, Meezan, Alfa, MCB Live, Daraz, OLX, foodpanda, Careem, Bykea, PakWheels, SIMOSA (Jazz World), My Telenor, My Zong, UPTCL, Pak Identity and Pakistan Citizen Portal. Every package id was checked on the Play Store first.
2. **Download.** [`scripts/01_collect_reviews.py`](scripts/01_collect_reviews.py) uses [google-play-scraper](https://pypi.org/project/google-play-scraper/) on the Pakistan store (`country="pk"`, `lang="en"`): up to 1,500 newest and 500 most relevant reviews per app, collected on 3 December 2026. That gave 45,631 unique reviews written between 2018-09-12 and 2026-12-02.
3. **Privacy.** Only the text, stars, date, app and app version are kept. No names, profile pictures, company replies or review ids (the id is only used, as a salted hash, to remove overlap). Links, emails and every number with 7 or more digits (phones, accounts, CNICs, order numbers) are replaced with `<url>`, `<email>` and `<num>`.
4. **Cleaning** ([`scripts/02_prepare_data.py`](scripts/02_prepare_data.py)): drop reviews written mostly in Urdu script (683), drop reviews shorter than 3 tokens (14,043, almost all "good app"-style 5-star one-liners with no sequence to learn from), and drop exact duplicates (2,143). **28,762 reviews remain.**
5. **Labels from stars:** 1–2 = negative, 3 = neutral, 4–5 = positive. That gives 16,721 negative (58%), 1,556 neutral (5%) and 10,485 positive (36%).
6. **Language tag:** a review counts as Roman Urdu if it has at least two common Roman Urdu words (one for reviews under 8 tokens) from the list in [`scripts/common.py`](scripts/common.py). 2,739 reviews (9.5%) are Roman Urdu. It is a rough rule, used only to split the results.
7. **Split:** one fixed stratified 70 / 15 / 15 split with seed 42, saved in [`data/splits/`](data/splits). The vocabulary (9,512 tokens, words seen at least twice) comes from the training split only.

| Split | Negative | Neutral | Positive | Total |
|---|---:|---:|---:|---:|
| Train | 11,705 | 1,089 | 7,339 | 20,133 |
| Validation | 2,508 | 233 | 1,573 | 4,314 |
| Test | 2,508 | 234 | 1,573 | 4,315 |

**Limitations.** Stars are a noisy label: some people complain and still give 5 stars, or praise the app and give 1 star because of one bad day. The sample only covers people who write reviews in English letters on Android, and the newest reviews are over-represented.

## The two models

Both are in [`scripts/common.py`](scripts/common.py) (`ReviewClassifier`), written in PyTorch:

```
tokens -> Embedding(vocab, 100) -> RNN(100 -> 128)  or  LSTM(100 -> 128) -> last hidden state -> Dropout(0.3) -> Linear(128 -> 3)
```

- Embeddings are learned from scratch (no pretrained vectors). Reviews are cut to the first 100 tokens (97% are shorter).
- Padded batches are packed (`pack_padded_sequence`), so the last hidden state is taken at each review's real last token.
- Training ([`scripts/03_train.py`](scripts/03_train.py)): Adam (lr 0.001), batch 64, gradient clipping at 1.0, class-weighted cross-entropy (neutral weighted about 6×), at most 15 epochs, early stopping after 4 epochs without a better validation macro-F1, seed 42, CPU only.

## Reproduce it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
cd scripts
python 01_collect_reviews.py      # optional: downloads fresh reviews (the Play Store changes daily,
                                  # so a new download will not match my CSV exactly)
python 02_prepare_data.py         # clean, label, split, vocabulary (needs data/raw/ from step 1)
python 03_train.py --cell rnn     # about 6 min on one CPU thread
python 03_train.py --cell lstm    # about 12 min
python 04_evaluate.py             # test metrics, figures, example predictions
python 05_export_onnx.py          # ONNX export + check against PyTorch on every test review
python 06_build_site_data.py      # numbers and figures for the website
python check_tokenizer.py         # the browser tokenizer gives the same tokens as Python
```

To retrain on exactly my data, skip steps 1–2: `data/splits/` and `models/vocab.json` are in the repo.

Classify a sentence from the command line:

```bash
python predict.py --model both "paise kat gaye lekin transfer nahi hua"
```

Run the website locally (it is plain HTML, no build step):

```bash
cd web && python -m http.server 8000     # then open http://localhost:8000
```

## Files

| Path | What it is |
|---|---|
| `data/reviews_clean.csv` | the cleaned dataset (text, stars, label, language, app, date, split) |
| `data/splits/` | the exact train / validation / test files both models used |
| `models/rnn.pt`, `models/lstm.pt` | trained PyTorch weights (best validation epoch) |
| `models/rnn.onnx`, `models/lstm.onnx` | the same models for the browser |
| `models/vocab.json` | the vocabulary (from the training split) |
| `results/` | metrics, training histories, figures, example predictions |
| `scripts/` | every step, numbered in the order they run |
| `web/` | the demo site (Vercel root folder) |
| `report/` | the project report (PDF) |

Code is MIT licensed. The review texts belong to their writers; they are shared here only for study, with personal details removed.

Hassan Ali Mehdi · SU92-BSCSM-F23-211 · BS Computer Science (7A), Superior University, Lahore · Deep Learning, Dr. Munir Ahmad
