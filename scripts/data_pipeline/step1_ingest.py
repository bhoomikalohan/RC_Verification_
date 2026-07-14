"""
scripts/data_pipeline/step1_ingest.py
======================================
Step 1 of 5 in the training data pipeline.

Takes your 100 raw mobile phone JPG/PNG photos and:
  1. Validates each file (readable, correct format, not corrupt)
  2. Normalises to a consistent resolution (1800px wide, 300 DPI equivalent)
  3. Corrects EXIF orientation (mobile photos often come rotated 90°)
  4. Deskews (corrects slight tilt from hand-held shots)
  5. Enhances contrast for OCR
  6. Saves processed images to data/processed/
  7. Produces a quality report: quality_report.json

Usage:
    python -m scripts.data_pipeline.step1_ingest \
        --input data/raw \
        --output data/processed

Put all your 100 JPG/PNG files inside  data/raw/  before running.
"""
import argparse
import json
import os
import sys
import shutil
from pathlib import Path
from dataclasses import dataclass, asdict

import cv2
import numpy as np
from PIL import Image, ExifTags


# ── Constants ─────────────────────────────────────────────────────────────────

TARGET_WIDTH = 1800          # normalised output width in pixels
MIN_WIDTH = 600              # reject if smaller — too low-res for OCR
MIN_FILE_SIZE_KB = 20        # reject if too small — probably corrupt/blank
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class ImageReport:
    filename: str
    status: str          # "ok" | "skipped" | "failed"
    reason: str = ""
    original_size: tuple = (0, 0)
    processed_size: tuple = (0, 0)
    exif_rotation_applied: bool = False
    deskew_angle: float = 0.0
    output_path: str = ""


# ── EXIF orientation fix ──────────────────────────────────────────────────────

EXIF_ORIENTATION_TAG = next(
    k for k, v in ExifTags.TAGS.items() if v == "Orientation"
)

EXIF_ROTATION_MAP = {
    3: 180,
    6: 270,   # phone held upright → image is rotated 90° CW in file
    8: 90,
}


def fix_exif_rotation(pil_img: Image.Image) -> tuple[Image.Image, bool]:
    """Rotate image to match its EXIF orientation tag."""
    try:
        exif = pil_img._getexif()
        if exif is None:
            return pil_img, False
        orientation = exif.get(EXIF_ORIENTATION_TAG)
        degrees = EXIF_ROTATION_MAP.get(orientation)
        if degrees:
            return pil_img.rotate(degrees, expand=True), True
    except Exception:
        pass
    return pil_img, False


# ── Deskew ────────────────────────────────────────────────────────────────────

def deskew(image: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Detect and correct skew angle using Hough line detection.
    Mobile photos typically have < 5° tilt — only correct if > 0.5°.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=100,
                             minLineLength=100, maxLineGap=10)
    if lines is None:
        return image, 0.0

    angles = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        if x2 != x1:
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            if -20 < angle < 20:   # ignore near-vertical lines
                angles.append(angle)

    if not angles:
        return image, 0.0

    median_angle = float(np.median(angles))
    if abs(median_angle) < 0.5:
        return image, median_angle

    h, w = image.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), median_angle, 1.0)
    corrected = cv2.warpAffine(image, M, (w, h),
                                flags=cv2.INTER_CUBIC,
                                borderMode=cv2.BORDER_REPLICATE)
    return corrected, median_angle


# ── Contrast enhancement ──────────────────────────────────────────────────────

def enhance_contrast(image: np.ndarray) -> np.ndarray:
    """CLAHE on the L channel of LAB colour space — preserves colour, boosts local contrast."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    enhanced = cv2.merge([l, a, b])
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


# ── Main processing function ──────────────────────────────────────────────────

def process_image(input_path: Path, output_dir: Path) -> ImageReport:
    report = ImageReport(filename=input_path.name, status="ok")

    # ── Basic file checks ─────────────────────────────────
    if input_path.suffix.lower() not in ALLOWED_EXTENSIONS:
        report.status = "skipped"
        report.reason = f"Extension '{input_path.suffix}' not in allowed list"
        return report

    size_kb = input_path.stat().st_size / 1024
    if size_kb < MIN_FILE_SIZE_KB:
        report.status = "skipped"
        report.reason = f"File too small ({size_kb:.0f} KB) — may be corrupt or blank"
        return report

    # ── Load with PIL (handles EXIF) ──────────────────────
    try:
        pil_img = Image.open(input_path)
        pil_img, exif_rotated = fix_exif_rotation(pil_img)
        report.exif_rotation_applied = exif_rotated
        report.original_size = pil_img.size  # (W, H)
    except Exception as e:
        report.status = "failed"
        report.reason = f"PIL open failed: {e}"
        return report

    # ── Resolution check ──────────────────────────────────
    if pil_img.width < MIN_WIDTH:
        report.status = "skipped"
        report.reason = f"Image too small: {pil_img.width}px wide (min {MIN_WIDTH}px)"
        return report

    # ── Convert to BGR numpy for OpenCV ───────────────────
    img = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)

    # ── Resize to target width (keep aspect ratio) ────────
    h, w = img.shape[:2]
    if w != TARGET_WIDTH:
        scale = TARGET_WIDTH / w
        new_h = int(h * scale)
        img = cv2.resize(img, (TARGET_WIDTH, new_h),
                         interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)

    # ── Deskew ────────────────────────────────────────────
    img, angle = deskew(img)
    report.deskew_angle = round(angle, 2)

    # ── Contrast enhancement ──────────────────────────────
    img = enhance_contrast(img)

    # ── Save as PNG (lossless for training data) ──────────
    out_name = input_path.stem + ".png"
    out_path = output_dir / out_name
    cv2.imwrite(str(out_path), img, [cv2.IMWRITE_PNG_COMPRESSION, 3])

    report.processed_size = (img.shape[1], img.shape[0])
    report.output_path = str(out_path)
    return report


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Step 1: Ingest and normalise raw certificate images"
    )
    parser.add_argument("--input",  default="data/raw",       help="Folder with raw JPG/PNG files")
    parser.add_argument("--output", default="data/processed", help="Output folder for normalised images")
    parser.add_argument("--report", default="data/quality_report.json", help="Path to write quality report")
    args = parser.parse_args()

    input_dir  = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_dir.exists():
        print(f"ERROR: Input directory '{input_dir}' does not exist.")
        print(f"       Put your 100 certificate images inside '{input_dir}/' and re-run.")
        sys.exit(1)

    files = sorted([
        f for f in input_dir.iterdir()
        if f.suffix.lower() in ALLOWED_EXTENSIONS
    ])

    if not files:
        print(f"ERROR: No image files found in '{input_dir}'.")
        sys.exit(1)

    print(f"\n{'='*55}")
    print(f"  UP NGO Certificate Pipeline — Step 1: Ingest")
    print(f"{'='*55}")
    print(f"  Found {len(files)} image(s) in {input_dir}\n")

    reports = []
    ok = skipped = failed = 0

    for i, f in enumerate(files, 1):
        print(f"  [{i:3d}/{len(files)}] {f.name:<40}", end="", flush=True)
        r = process_image(f, output_dir)
        reports.append(asdict(r))

        if r.status == "ok":
            ok += 1
            rot_note = " (EXIF fixed)" if r.exif_rotation_applied else ""
            skew_note = f" (deskewed {r.deskew_angle:+.1f}°)" if abs(r.deskew_angle) > 0.5 else ""
            print(f" ✓  {r.processed_size[0]}×{r.processed_size[1]}px{rot_note}{skew_note}")
        elif r.status == "skipped":
            skipped += 1
            print(f" ⚠  SKIPPED — {r.reason}")
        else:
            failed += 1
            print(f" ✗  FAILED  — {r.reason}")

    # ── Summary ───────────────────────────────────────────
    print(f"\n{'='*55}")
    print(f"  Results: {ok} processed  |  {skipped} skipped  |  {failed} failed")
    print(f"  Output:  {output_dir}/")

    if ok < 50:
        print(f"\n  ⚠  WARNING: Only {ok} images processed.")
        print(f"     You need at least 50 for usable training.")
        print(f"     Check skipped/failed files above.")

    # ── Save report ───────────────────────────────────────
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump({"summary": {"ok": ok, "skipped": skipped, "failed": failed},
                   "files": reports}, f, indent=2)
    print(f"  Report:  {report_path}")
    print(f"{'='*55}\n")
    print("  Next step:")
    print("  python -m scripts.data_pipeline.step2_ocr_skeletons --input data/processed --output data/annotations\n")


if __name__ == "__main__":
    main()