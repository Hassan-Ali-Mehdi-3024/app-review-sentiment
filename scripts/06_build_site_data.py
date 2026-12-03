"""Step 6: gather the numbers, figures and examples the website shows.

Reads results/ and data/summary.json, writes web/data/site.json and copies the
figures and the cleaned dataset into web/ so the deployed site has working links.

Run:  python scripts/06_build_site_data.py
"""

import json
import shutil

from common import DATA, RESULTS, ROOT

WEB = ROOT / "web"

CHIPS = [
    "app acha hai lekin login bohat slow hai",
    "Very easy to use, money transfer in seconds",
    "not good at all, money stuck for three days",
    "pehle acha tha ab bilkul bakwas ho gaya hai",
    "customer support ne masla hal kar diya shukriya",
    "theek hai, kuch features ki kami hai",
    "Worst app ever. OTP never comes 😡",
]


def main():
    summary = json.loads((DATA / "summary.json").read_text())
    metrics = json.loads((RESULTS / "metrics.json").read_text())
    pool = json.loads((RESULTS / "examples_pool.json").read_text())
    picked = json.loads((RESULTS / "examples_picked.json").read_text())
    findings = json.loads((RESULTS / "findings.json").read_text())
    links = json.loads((ROOT / "links.json").read_text())

    by_text = {e["text"]: e for e in pool}
    examples = [by_text[t] for t in picked]

    site = {
        "summary": {
            "reviews": summary["final"],
            "apps": len(summary["apps"]),
            "languages": summary["languages"],
            "labels": summary["labels"],
            "splits": summary["splits"],
            "date_range": summary["date_range"],
        },
        "metrics": metrics,
        "examples": examples,
        "chips": CHIPS,
        "findings": findings,
        "steps": [
            f"Picked {len(summary['apps'])} apps that people in Pakistan use every day: mobile wallets, banks, "
            "telecom, shopping, rides, food delivery and two government apps.",
            "Downloaded their public reviews from the Pakistan Play Store with the google-play-scraper Python "
            f"package on 3 December 2026: up to 1,500 newest and 500 most relevant reviews per app "
            f"({summary['steps']['raw']:,} reviews in total).",
            "Saved only the text, stars, date, app and app version. No names, profile pictures or review ids. "
            "Links, emails and every number of 7 or more digits (phones, accounts, CNICs, order numbers) were masked.",
            f"Removed reviews mostly in Urdu script, reviews shorter than 3 tokens (\"good app\", \"👍\") and exact "
            f"duplicates, leaving {summary['final']:,} reviews.",
            "Turned stars into labels: 1-2 stars negative, 3 neutral, 4-5 positive. Stars are a noisy label: "
            "some people write a complaint and still give 5 stars.",
            "Tagged each review English or Roman Urdu with a simple list of common Roman Urdu words, then made one "
            "fixed 70/15/15 split (stratified by label, seed 42) that both models use.",
        ],
        "links": links["links"],
        "linkedin_note": links["linkedin_note"],
    }
    (WEB / "data").mkdir(exist_ok=True)
    (WEB / "data" / "site.json").write_text(json.dumps(site, ensure_ascii=False, indent=1))

    (WEB / "figures").mkdir(exist_ok=True)
    for png in (RESULTS / "figures").glob("*.png"):
        shutil.copy(png, WEB / "figures" / png.name)
    shutil.copy(DATA / "reviews_clean.csv", WEB / "data" / "reviews_clean.csv")
    print("wrote web/data/site.json with", len(examples), "examples")


if __name__ == "__main__":
    main()
