"""Check that web/tokenizer.js gives exactly the same tokens and language tag as common.py.

Runs every raw review through both (Python here, JavaScript through node) and compares.
    python scripts/check_tokenizer.py
"""

import json
import subprocess
import tempfile

import pandas as pd

from common import DATA, ROOT, language_of, mask_private, tokenize


def main():
    raw = pd.read_json(DATA / "raw" / "reviews_raw.jsonl", lines=True)
    texts = raw["text"].fillna("").tolist()
    py = [[tokenize(mask_private(t)), language_of(tokenize(mask_private(t)))] for t in texts]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(texts, f, ensure_ascii=False)
        src = f.name
    js = subprocess.run(
        ["node", "-e",
         "const T=require(process.argv[1]);const fs=require('fs');"
         "const texts=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));"
         "process.stdout.write(JSON.stringify(texts.map(t=>{const k=T.tokenize(T.maskPrivate(t));return [k,T.languageOf(k)]})))",
         str(ROOT / "web" / "tokenizer.js"), src],
        capture_output=True, text=True, check=True).stdout
    js = json.loads(js)
    bad = [i for i, (a, b) in enumerate(zip(py, js)) if a != b]
    print(f"{len(texts)} reviews compared, {len(bad)} differ")
    for i in bad[:5]:
        print(repr(texts[i][:120]), "\n  py:", py[i], "\n  js:", js[i])


if __name__ == "__main__":
    main()
