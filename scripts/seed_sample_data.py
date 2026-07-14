"""
scripts/seed_sample_data.py
----------------------------
Generates synthetic annotation JSON skeletons so you can immediately
run the training pipeline without real data.

!! These are FAKE samples — replace with real annotated certificates
   before training a production model.

Usage:
    python scripts/seed_sample_data.py --count 10 --out data/annotations
"""
import json
import uuid
import random
import argparse
from pathlib import Path
from datetime import date, timedelta

# Fake UP NGO data pools
NGO_NAMES = [
    "Jan Kalyan Sewa Samiti", "Grameen Vikas Sangathan", "Bal Shiksha Manch",
    "Mahila Utthan Parishad", "Swasth Bharat Foundation", "Nai Disha Society",
    "Paryavaran Rakshak Dal", "Kisan Kalyan Trust", "Bal Vikas Kendra",
]
DISTRICTS = [
    "Lucknow", "Varanasi", "Kanpur Nagar", "Agra", "Prayagraj",
    "Gorakhpur", "Meerut", "Ghaziabad", "Mathura", "Bareilly",
]
ACT_NAMES = [
    "Societies Registration Act 1860",
    "Uttar Pradesh Society Registration Act 1860",
    "Indian Trusts Act 1882",
]
ORG_TYPES = ["Society", "Trust", "NGO"]
REGISTRAR_OFFICES = [
    "Registrar Firms Societies and Chits, Lucknow Division",
    "Registrar, Kanpur Division",
    "Registrar, Varanasi Division",
]


def random_date(start_year=2000, end_year=2023) -> str:
    start = date(start_year, 1, 1)
    end = date(end_year, 12, 31)
    delta = (end - start).days
    return (start + timedelta(days=random.randint(0, delta))).strftime("%d/%m/%Y")


def random_pan() -> str:
    import string
    letters = string.ascii_uppercase
    return (
        "".join(random.choices(letters, k=5))
        + "".join(random.choices("0123456789", k=4))
        + random.choice(letters)
    )


def random_mobile() -> str:
    return "9" + "".join([str(random.randint(0, 9)) for _ in range(9)])


def random_pin(district: str) -> str:
    prefix = {
        "Lucknow": "226", "Kanpur Nagar": "208", "Varanasi": "221",
        "Agra": "282", "Prayagraj": "211", "Gorakhpur": "273",
    }.get(district, "20")
    suffix = "".join([str(random.randint(0, 9)) for _ in range(6 - len(prefix))])
    return prefix + suffix


def make_sample(index: int) -> dict:
    ngo = random.choice(NGO_NAMES)
    district = random.choice(DISTRICTS)
    reg_date = random_date(2005, 2022)
    validity = random_date(2023, 2028)
    reg_no = f"REG/UP/{random.randint(10000, 99999)}"
    cert_no = str(random.randint(100000, 999999))

    # Build a fake word sequence with IOB2 labels
    # Format: [(word, label), ...]
    seq = [
        ("Government", "O"), ("of", "O"), ("Uttar", "O"), ("Pradesh", "O"),
        ("Registration", "O"), ("Certificate", "O"),
        ("Registrar", "O"), ("Firms", "O"), ("Societies", "O"), ("and", "O"), ("Chits", "O"),
        ("NGO", "O"), ("Name", "O"), (":","O"),
    ]

    # Add NGO name
    ngo_words = ngo.split()
    for i, w in enumerate(ngo_words):
        seq.append((w, "B-NGO_NAME" if i == 0 else "I-NGO_NAME"))

    seq += [("Registration", "O"), ("No", "O"), (":", "O")]
    for i, w in enumerate(reg_no.split("/")):
        seq.append((w if i > 0 else reg_no, "B-REG_NO"))
    seq += [("/","O")] if "/" in reg_no else []

    seq += [("Registration", "O"), ("Date", "O"), (":", "O"), (reg_date, "B-REG_DATE")]
    seq += [("Valid", "O"), ("upto", "O"), (validity, "B-VALIDITY_DATE")]

    # Address
    addr_words = [f"123", "Civil", "Lines", district, "Uttar", "Pradesh"]
    for i, w in enumerate(addr_words):
        seq.append((w, "B-ADDRESS" if i == 0 else "I-ADDRESS"))

    seq += [("District", "O"), ":","O"]
    seq.append((district, "B-DISTRICT"))
    seq += [("PIN", "O"), (random_pin(district), "B-PIN_CODE")]

    seq += [("Act", "O"), ":","O"]
    act = random.choice(ACT_NAMES)
    for i, w in enumerate(act.split()):
        seq.append((w, "B-ACT_NAME" if i == 0 else "I-ACT_NAME"))

    seq += [("PAN", "O"), (random_pan(), "B-PAN")]
    seq += [("Mobile", "O"), (random_mobile(), "B-MOBILE")]

    # Normalise: filter out lone "O" tuples that are just punctuation strings
    words = [item[0] if isinstance(item, tuple) else item for item in seq]
    labels = [item[1] if isinstance(item, tuple) else "O" for item in seq]

    # Fake bounding boxes (evenly spaced across a 1000x1000 normalised space)
    boxes = []
    row_height = min(30, 1000 // max(len(words), 1))
    for i in range(len(words)):
        col = (i % 10) * 100
        row = (i // 10) * row_height
        boxes.append([col, row, col + 90, row + row_height - 2])

    return {
        "image_path": f"sample_{index:04d}.jpg",
        "image_width": 1000,
        "image_height": 1000,
        "words": words,
        "boxes": boxes,
        "labels": labels,
        "_synthetic": True,
        "_note": "SYNTHETIC SAMPLE — replace with real annotated certificates for production",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=10, help="Number of samples to generate")
    parser.add_argument("--out", type=str, default="data/annotations", help="Output directory")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for i in range(args.count):
        sample = make_sample(i)
        out_file = out_dir / f"sample_{i:04d}.json"
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(sample, f, ensure_ascii=False, indent=2)

    print(f"Generated {args.count} synthetic annotation samples → {out_dir}/")
    print("IMPORTANT: These are fake samples. Annotate real certificates before training.")


if __name__ == "__main__":
    main()