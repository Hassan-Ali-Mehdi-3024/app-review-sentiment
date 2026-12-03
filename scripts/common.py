"""Code shared by the steps: text cleaning, tokenizer, language tag and the two models."""

import json
import re
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

LABELS = ["negative", "neutral", "positive"]
MAX_LEN = 100          # tokens kept per review (about 97% of reviews are shorter)
PAD, UNK = 0, 1

# ---------------------------------------------------------------- cleaning
_url = re.compile(r"(https?://\S+|www\.\S+)", re.I)
_email = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_longnum = re.compile(r"(?:\+?[0-9][0-9\s-]{5,}[0-9])")     # 7+ digits: phone, account, CNIC, order numbers


def mask_private(text: str) -> str:
    """Hide links, emails and long numbers (phone / account / CNIC) before anything is saved."""
    text = _url.sub(" <url> ", text)
    text = _email.sub(" <email> ", text)
    text = _longnum.sub(" <num> ", text)
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------- tokenizer
# words (letters/digits, with an optional 's / n't style ending), the masks above,
# ! and ?, and emoji / symbols, because "😡" and "👍" say a lot in a review.
_token = re.compile(
    r"<url>|<email>|<num>"
    r"|[a-z0-9]+(?:'[a-z]+)?"
    r"|[!?]"
    r"|[\U0001F300-\U0001FAFF☀-➿⭐❤]"
)


def tokenize(text: str) -> list:
    text = text.lower().replace("’", "'")
    toks = _token.findall(text)
    # "goooood" and "plzzzz" -> at most two repeated letters
    return [re.sub(r"(.)\1{2,}", r"\1\1", t) for t in toks]


# ---------------------------------------------------------------- language tag
# A simple word list. If a review has at least two of these common Roman Urdu
# words (or one, when the review is shorter than 8 tokens) I call it Roman Urdu.
# Mixed reviews ("app is good but payment nahi ho rahi") count as Roman Urdu.
ROMAN_URDU = set("""
hai hain hy hn nahi nhi nai nahin ka ki ke ko se mein main mai mujhe mujhy mera meri mere hum ham
ap aap apka apki apke ye yeh wo woh kar karo karen krna karna kia kya kyun kiun kyu bhi aur par pe
raha rahi rhi rha rahe hoti hota hote gaya gya gayi gai sab bohat bahut boht bht acha achi accha
achha bekar bakwas faltu paisa paise pese kuch kuchh abhi wala wali waly liye lye lekin magar sirf
jab tak ho hu hun hoon theek thik shukriya shukria yar yaar bhai jee ji kab kahan koi kisi sahi
masla maslay chal chalta chalti band khol nikal raqam bilkul zaroor
ha tha thy thi kr krta krty krny krain kiya diya ny ky py pr tu rhe rhy jata jati hui hua hoa hoi gye
kat wapas wapis dena
""".split())


def language_of(tokens: list) -> str:
    hits = sum(1 for t in tokens if t in ROMAN_URDU)
    need = 1 if len(tokens) < 8 else 2
    return "roman_urdu" if hits >= need else "english"


# ---------------------------------------------------------------- vocabulary
class Vocab:
    def __init__(self, itos: list):
        self.itos = itos
        self.stoi = {w: i for i, w in enumerate(itos)}

    @classmethod
    def build(cls, token_lists, min_count=2, max_size=20000):
        from collections import Counter
        c = Counter(t for toks in token_lists for t in toks)
        words = [w for w, n in c.most_common() if n >= min_count][: max_size - 2]
        return cls(["<pad>", "<unk>"] + words)

    def encode(self, tokens: list) -> list:
        ids = [self.stoi.get(t, UNK) for t in tokens[:MAX_LEN]]
        return ids or [UNK]

    def save(self, path):
        Path(path).write_text(json.dumps({"itos": self.itos, "max_len": MAX_LEN}, ensure_ascii=False))

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text())["itos"])


# ---------------------------------------------------------------- models
class ReviewClassifier(nn.Module):
    """Embedding -> one recurrent layer (plain RNN or LSTM) -> last hidden state -> 3 classes.

    Both models use exactly the same sizes so the only difference is the recurrent cell.
    Embeddings are learned from scratch (no pretrained vectors)."""

    def __init__(self, cell: str, vocab_size: int, emb_dim=100, hidden=128, dropout=0.3):
        super().__init__()
        self.cell = cell
        self.embed = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        rnn_cls = {"rnn": nn.RNN, "lstm": nn.LSTM}[cell]
        kwargs = {"nonlinearity": "tanh"} if cell == "rnn" else {}
        self.rnn = rnn_cls(emb_dim, hidden, num_layers=1, batch_first=True, **kwargs)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, len(LABELS))

    def last_hidden(self, x, lengths):
        e = self.embed(x)
        packed = pack_padded_sequence(e, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.rnn(packed)
        if self.cell == "lstm":
            h = h[0]
        return h[-1]                      # (batch, hidden)

    def forward(self, x, lengths):
        return self.out(self.drop(self.last_hidden(x, lengths)))


class SingleReview(nn.Module):
    """Same weights, but takes one un-padded review (shape 1 x T). Used for ONNX export,
    because the browser always classifies one review at a time and needs no padding."""

    def __init__(self, model: ReviewClassifier):
        super().__init__()
        self.m = model

    def forward(self, ids):
        e = self.m.embed(ids)
        _, h = self.m.rnn(e)
        if self.m.cell == "lstm":
            h = h[0]
        return torch.softmax(self.m.out(h[-1]), dim=-1)


def load_model(cell: str, device="cpu") -> tuple:
    vocab = Vocab.load(MODELS / "vocab.json")
    ckpt = torch.load(MODELS / f"{cell}.pt", map_location=device)
    model = ReviewClassifier(cell, len(vocab.itos), **ckpt["sizes"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, vocab
