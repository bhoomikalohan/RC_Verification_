"""
scripts/data_pipeline/step2_ocr_skeletons.py
=============================================
Step 2 of 5 in the training data pipeline.

Runs Tesseract (Hindi + English) on every processed image and
produces a JSON annotation skeleton for each one.

The skeleton has:
  - words       : every word Tesseract found
  - boxes       : LayoutLMv3-format bounding boxes (0–1000 normalised)
  - labels      : all initialised to "O"

YOU then open each JSON and change "O" → the correct IOB2 label.
Step 3 (LabelStudio setup) shows you how to do this visually.

Why run OCR first?
  → You correct labels on existing words, not retype everything.
  → 100 certificates × ~80 target words = ~8,000 label assignments.
  → At 2 seconds per label change: ~4–5 hours total annotation time.

Usage:
    python -m scripts.data_pipeline.step2_ocr_skeletons \
        --input data/processed \
        --output data/annotations

Outputs one JSON per image: data/annotations/cert_001.json
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


# ── IOB2 label reference (shown as comment in every skeleton) ─────────────────

LABEL_GUIDE = {
    "B-NGO_NAME / I-NGO_NAME":           "Full name of the NGO / Society",
    "B-REG_NO":                           "Registration number (e.g. REG/UP/12345)",
    "B-REG_DATE":                         "Date of registration",
    "B-VALIDITY_DATE":                    "Valid up to / validity date",
    "B-ADDRESS / I-ADDRESS":             "Full address (multi-word)",
    "B-DISTRICT":                         "District name",
    "B-PIN_CODE":                         "6-digit PIN code",
    "B-FOUNDER / I-FOUNDER":             "Founder name",
    "B-PRESIDENT / I-PRESIDENT":         "President name",
    "B-SECRETARY / I-SECRETARY":         "Secretary name",
    "B-TREASURER / I-TREASURER":         "Treasurer name",
    "B-ORG_TYPE":                         "Society / Trust / NGO",
    "B-ACT_NAME / I-ACT_NAME":           "Governing act name",
    "B-CERT_NO":                          "Certificate serial number",
    "B-REGISTRAR_OFFICE / I-...":        "Registrar office name",
    "B-MOBILE":                           "10-digit mobile number",
    "B-EMAIL":                            "Email address",
    "B-PAN":                              "PAN number (AAAAA9999A format)",
    "B-AADHAAR":                          "Aadhaar (mask: xxxx-xxxx-1234)",
    "O":                                  "Not a target field — leave as O",
}


def run_tesseract_on_image(image_path: str) -> list[dict]:
    """
    Run Tesseract in Hindi+English mode, return word-level data.
    Each entry: {text, x1, y1, x2, y2, conf}
    Boxes are in absolute pixels.
    """
    try:
        import pytesseract
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Cannot read {image_path}")

        data = pytesseract.image_to_data(
            img,
            lang="hin+eng",
            config="--oem 3 --psm 6 -c preserve_interword_spaces=1",
            output_type=pytesseract.Output.DICT,
        )
        h, w = img.shape[:2]
        words = []
        for i, word in enumerate(data["text"]):
            conf = int(data["conf"][i])
            if conf < 30 or not word.strip():
                continue
            x = data["left"][i]
            y = data["top"][i]
            bw = data["width"][i]
            bh = data["height"][i]
            # Normalise to 0-1000 as required by LayoutLMv3
            words.append({
                "text": word,
                "box": [
                    int(x / w * 1000),
                    int(y / h * 1000),
                    int((x + bw) / w * 1000),
                    int((y + bh) / h * 1000),
                ],
                "conf": round(conf / 100, 2),
            })
        return words

    except ImportError:
        print("ERROR: pytesseract not installed. Run: pip install pytesseract")
        print("       Also ensure Tesseract binary is installed with Hindi language pack:")
        print("       Ubuntu/Debian: sudo apt install tesseract-ocr tesseract-ocr-hin")
        sys.exit(1)


def make_skeleton(image_path: Path, words: list[dict]) -> dict:
    """Build a JSON skeleton from OCR word data."""
    img = cv2.imread(str(image_path))
    h, w = img.shape[:2] if img is not None else (0, 0)

    return {
        # ── Metadata ──────────────────────────────────────
        "image_path": image_path.name,
        "image_width": w,
        "image_height": h,
        "_annotation_guide": LABEL_GUIDE,
        "_instructions": (
            "Change 'O' labels to the correct IOB2 label for each word. "
            "First token of a field → B-FIELD, continuation tokens → I-FIELD. "
            "Everything else stays O."
        ),
        # ── Words, boxes, labels ───────────────────────────
        "words":  [w["text"] for w in words],
        "boxes":  [w["box"]  for w in words],
        "labels": ["O" for _ in words],
        # ── OCR confidence (for your reference) ───────────
        "_ocr_confidence": [w["conf"] for w in words],
    }


def main():
    parser = argparse.ArgumentParser(
        description="Step 2: Generate OCR annotation skeletons"
    )
    parser.add_argument("--input",  default="data/processed",   help="Processed images from Step 1")
    parser.add_argument("--output", default="data/annotations", help="Output folder for JSON skeletons")
    args = parser.parse_args()

    input_dir  = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    images = sorted([
        f for f in input_dir.iterdir()
        if f.suffix.lower() in {".png", ".jpg", ".jpeg"}
    ])

    if not images:
        print(f"ERROR: No images found in '{input_dir}'. Run step1_ingest first.")
        sys.exit(1)

    print(f"\n{'='*55}")
    print(f"  UP NGO Certificate Pipeline — Step 2: OCR Skeletons")
    print(f"{'='*55}")
    print(f"  Processing {len(images)} image(s)...\n")

    ok = failed = 0
    total_words = 0

    for i, img_path in enumerate(images, 1):
        out_path = output_dir / (img_path.stem + ".json")

        # Skip if already done (allows resuming after interruption)
        if out_path.exists():
            print(f"  [{i:3d}/{len(images)}] {img_path.name:<35} ⏭  Already exists — skipped")
            ok += 1
            continue

        print(f"  [{i:3d}/{len(images)}] {img_path.name:<35}", end="", flush=True)

        try:
            words = run_tesseract_on_image(str(img_path))
            skeleton = make_skeleton(img_path, words)

            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(skeleton, f, ensure_ascii=False, indent=2)

            total_words += len(words)
            ok += 1
            print(f" ✓  {len(words)} words extracted")
        except Exception as e:
            failed += 1
            print(f" ✗  FAILED — {e}")

    avg_words = total_words // max(ok, 1)

    print(f"\n{'='*55}")
    print(f"  Results:   {ok} skeletons  |  {failed} failed")
    print(f"  Avg words: {avg_words} per certificate")
    print(f"  Output:    {output_dir}/")
    print(f"\n  Estimated annotation time:")
    print(f"    ~{total_words} label assignments at ~2 sec each")
    print(f"    = ~{total_words * 2 // 3600:.0f}h {(total_words * 2 % 3600) // 60:.0f}min total")
    print(f"\n  TIP: You don't label every word — only the ~15-20 target")
    print(f"       field tokens per certificate. Everything else stays 'O'.")
    print(f"       Real time: ~3-5 min per certificate = ~6-8 hours total.")
    print(f"\n  Next step:")
    print(f"  python -m scripts.data_pipeline.step3_labelstudio_setup")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()