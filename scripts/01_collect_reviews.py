"""Step 1: collect Google Play reviews of Pakistani apps.

I picked 23 apps that people in Pakistan use every day (mobile wallets, banks,
telecom, shopping, rides, food and two government apps) and downloaded their
public reviews from the Pakistan Play Store with google-play-scraper.

For every app I ask for two lists:
  - the newest reviews (up to NEWEST_CAP)
  - the "most relevant" reviews (up to RELEVANT_CAP), which Google sorts by
    helpfulness, so they are usually longer and older

Privacy: I do NOT save the reviewer's name, profile picture, the company's
reply, or the review id. The review id is only used to remove the overlap
between the two lists, and it is stored as a salted hash (the salt never
leaves my machine). Phone numbers, emails and links inside the text are
masked later in step 2.

Run:  python scripts/01_collect_reviews.py
Output: data/raw/reviews_raw.jsonl
"""

import hashlib
import json
import os
import secrets
import time
from datetime import datetime, timezone
from pathlib import Path

from google_play_scraper import Sort, reviews

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
SALT_FILE = ROOT / "data" / ".salt"   # gitignored

NEWEST_CAP = 1500
RELEVANT_CAP = 500

# Package ids checked one by one on play.google.com (country=pk) in Dec 2026.
APPS = {
    "JazzCash": "com.techlogix.mobilinkcustomer",
    "Easypaisa": "pk.com.telenor.phoenix",
    "SadaPay": "com.sadapay.app",
    "NayaPay": "com.nayapay.app",
    "Zindigi": "com.wallet.zindigi",
    "UPaisa": "pk.upaisa.com",
    "HBL Mobile": "com.hbl.android.hblmobilebanking",
    "UBL Digital": "app.com.brd",
    "Meezan Mobile": "invo8.meezan.mb",
    "Alfa (Bank Alfalah)": "com.base.bankalfalah",
    "MCB Live": "com.mcb.mcblive",
    "Daraz": "com.daraz.android",
    "OLX Pakistan": "com.olx.pk",
    "foodpanda": "com.global.foodpanda.android",
    "Careem": "com.careem.acma",
    "Bykea": "com.bykea.pk",
    "PakWheels": "com.pakwheels",
    "SIMOSA (Jazz World)": "com.jazz.jazzworld",
    "My Telenor": "com.telenor.pakistan.mytelenor",
    "My Zong": "com.zong.customercare",
    "UPTCL (Ufone/PTCL)": "com.ufoneselfcare",
    "Pak Identity (NADRA)": "pk.gov.nadra.pakid",
    "Pakistan Citizen Portal": "com.govpk.citizensportal",
}


def get_salt() -> str:
    if SALT_FILE.exists():
        return SALT_FILE.read_text().strip()
    salt = secrets.token_hex(16)
    SALT_FILE.parent.mkdir(parents=True, exist_ok=True)
    SALT_FILE.write_text(salt)
    os.chmod(SALT_FILE, 0o600)
    return salt


def fetch(app_id: str, sort: Sort, cap: int) -> list:
    """Page through reviews 200 at a time until cap is reached or they run out."""
    out, token = [], None
    while len(out) < cap:
        batch, token = reviews(app_id, lang="en", country="pk", sort=sort,
                               count=min(200, cap - len(out)), continuation_token=token)
        if not batch:
            break
        out.extend(batch)
        time.sleep(1.0)          # be polite to the Play Store
        if token is None or token.token is None:
            break
    return out


def main():
    salt = get_salt()
    RAW.mkdir(parents=True, exist_ok=True)
    collected_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    seen = set()
    rows = []
    for app_name, app_id in APPS.items():
        got = 0
        for sort, cap, tag in [(Sort.NEWEST, NEWEST_CAP, "newest"), (Sort.MOST_RELEVANT, RELEVANT_CAP, "relevant")]:
            try:
                batch = fetch(app_id, sort, cap)
            except Exception as err:   # one failing app should not stop the run
                print(f"  ! {app_name} ({tag}) failed: {err}")
                continue
            for r in batch:
                key = hashlib.sha256((salt + r["reviewId"]).encode()).hexdigest()[:16]
                if key in seen:
                    continue
                seen.add(key)
                rows.append({
                    "key": key,
                    "app": app_name,
                    "app_id": app_id,
                    "stars": r["score"],
                    "text": r["content"] or "",
                    "date": r["at"].strftime("%Y-%m-%d") if r.get("at") else None,
                    "app_version": r.get("reviewCreatedVersion"),
                    "thumbs_up": r.get("thumbsUpCount", 0),
                    "list": tag,
                    "collected_at": collected_at,
                })
                got += 1
        print(f"{app_name:26s} {got:5d} reviews")
    with open(RAW / "reviews_raw.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"\nTotal: {len(rows)} unique reviews from {len(APPS)} apps, collected {collected_at}")


if __name__ == "__main__":
    main()
