"""
scripts/data_pipeline/step5_split_and_augment.py
=================================================
Step 5 of 5 — Splits annotations 80/10/10 and augments training set.

With 100 real certificates:
  80 → training  (augmented ×4 = 320 effective training samples)
  10 → validation (NOT augmented — keep real-world distribution)
  10 → test       (NOT augmented — final accuracy measurement)

Augmentation techniques (certificate-appropriate):
  1. Brightness jitter    — simulate different scan/lighting conditions
  2. JPEG compression artefacts — simulate WhatsApp-forwarded photos
  3. Gaussian noise       — simulate slightly grainy camera shots
  4. Mild rotation ±3°    — simulate hand-held tilt (beyond deskew threshold)
  5. Perspective warp     — simulate table-top photo angle
  6. Random crop + pad    — simulate slightly mis-framed shots

Each augmentation produces a new image + a COPY of the annotation
(boxes stay valid because transformations are applied consistently).

Usage:
    python -m scripts.data_pipeline.step5_split_and_augment \
        --annotations data/annotations \
        --images data/processed \
        --out-dir data/splits
"""
import argparse
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


# ── Augmentation functions ────────────────────────────────────────────────────

def aug_brightness(img: np.ndarray, factor_range=(0.6, 1.4)) -> np.ndarray:
    """Randomly brighten or darken the image."""
    factor = random.uniform(*factor_range)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * factor, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def aug_jpeg_compression(img: np.ndarray, quality_range=(30, 75)) -> np.ndarray:
    """Simulate JPEG compression artefacts."""
    quality = random.randint(*quality_range)
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def aug_gaussian_noise(img: np.ndarray, std_range=(5, 20)) -> np.ndarray:
    """Add Gaussian noise."""
    std = random.uniform(*std_range)
    noise = np.random.randn(*img.shape).astype(np.float32) * std
    noisy = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return noisy


def aug_rotate(img: np.ndarray, boxes: list[list[int]],
               angle_range=(-3.0, 3.0)) -> tuple[np.ndarray, list[list[int]]]:
    """
    Rotate image by a small random angle.
    Updates bounding boxes to match the rotation.
    Boxes are in 0-1000 normalised coords.
    """
    angle = random.uniform(*angle_range)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    rotated = cv2.warpAffine(img, M, (w, h),
                              flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)

    # Rotate box centres
    new_boxes = []
    for box in boxes:
        x1, y1, x2, y2 = box
        # Convert to pixel coords
        cx = (x1 + x2) / 2 / 1000 * w
        cy = (y1 + y2) / 2 / 1000 * h
        bw = (x2 - x1) / 1000 * w
        bh = (y2 - y1) / 1000 * h

        # Apply rotation to centre
        cos_a = np.cos(np.radians(-angle))
        sin_a = np.sin(np.radians(-angle))
        cx2 = cos_a * (cx - w/2) - sin_a * (cy - h/2) + w/2
        cy2 = sin_a * (cx - w/2) + cos_a * (cy - h/2) + h/2

        # Rebuild box (axis-aligned after rotation)
        nx1 = int(max(0, (cx2 - bw/2) / w * 1000))
        ny1 = int(max(0, (cy2 - bh/2) / h * 1000))
        nx2 = int(min(1000, (cx2 + bw/2) / w * 1000))
        ny2 = int(min(1000, (cy2 + bh/2) / h * 1000))
        new_boxes.append([nx1, ny1, nx2, ny2])

    return rotated, new_boxes


def aug_perspective(img: np.ndarray, boxes: list[list[int]],
                    max_shift=0.03) -> tuple[np.ndarray, list[list[int]]]:
    """
    Apply mild perspective warp (table-top photo simulation).
    max_shift: max corner displacement as fraction of image size.
    """
    h, w = img.shape[:2]
    shift = max_shift
    src = np.float32([
        [0, 0], [w, 0], [w, h], [0, h]
    ])
    dst = np.float32([
        [random.uniform(0, shift*w), random.uniform(0, shift*h)],
        [w - random.uniform(0, shift*w), random.uniform(0, shift*h)],
        [w - random.uniform(0, shift*w), h - random.uniform(0, shift*h)],
        [random.uniform(0, shift*w), h - random.uniform(0, shift*h)],
    ])
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

    # Transform box corners through the perspective matrix
    new_boxes = []
    for box in boxes:
        x1, y1, x2, y2 = [v / 1000 for v in box]
        corners = np.float32([
            [[x1*w, y1*h]], [[x2*w, y1*h]],
            [[x2*w, y2*h]], [[x1*w, y2*h]],
        ])
        transformed = cv2.perspectiveTransform(corners, M).reshape(4, 2)
        xs, ys = transformed[:, 0], transformed[:, 1]
        nx1 = int(max(0, min(xs) / w * 1000))
        ny1 = int(max(0, min(ys) / h * 1000))
        nx2 = int(min(1000, max(xs) / w * 1000))
        ny2 = int(min(1000, max(ys) / h * 1000))
        new_boxes.append([nx1, ny1, nx2, ny2])

    return warped, new_boxes


AUGMENTATIONS = [
    ("brightness",   lambda img, boxes: (aug_brightness(img), boxes)),
    ("jpeg",         lambda img, boxes: (aug_jpeg_compression(img), boxes)),
    ("noise",        lambda img, boxes: (aug_gaussian_noise(img), boxes)),
    ("rotate",       aug_rotate),
    ("perspective",  aug_perspective),
]


def augment_sample(
    img: np.ndarray,
    annotation: dict,
    aug_name: str,
    aug_fn,
) -> tuple[np.ndarray, dict]:
    """Apply one augmentation, return new image + updated annotation."""
    new_img, new_boxes = aug_fn(img, annotation["boxes"])
    new_ann = {**annotation, "boxes": new_boxes}
    return new_img, new_ann


# ── Split and augment ─────────────────────────────────────────────────────────

def run(annotations_dir: Path, images_dir: Path, out_dir: Path, seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)

    # Load all valid annotation files
    ann_files = sorted(annotations_dir.glob("*.json"))
    ann_files = [f for f in ann_files if not f.stem.startswith("sample_")]  # skip synthetics

    if len(ann_files) < 10:
        print(f"ERROR: Only {len(ann_files)} annotation files found.")
        print(f"       Complete Steps 1-4 first to generate real annotations.")
        sys.exit(1)

    print(f"  Found {len(ann_files)} annotated certificates")

    # ── Load and verify all samples ───────────────────────
    valid_samples = []
    for ann_path in ann_files:
        img_path = images_dir / ann_path.with_suffix(".png").name
        if not img_path.exists():
            img_path = images_dir / ann_path.with_suffix(".jpg").name
        if not img_path.exists():
            print(f"  ⚠  Image not found for {ann_path.name} — skipping")
            continue
        with open(ann_path, encoding="utf-8") as f:
            ann = json.load(f)
        if not ann.get("words"):
            print(f"  ⚠  Empty annotation: {ann_path.name} — skipping")
            continue
        valid_samples.append((img_path, ann_path, ann))

    n = len(valid_samples)
    print(f"  {n} valid samples ready for splitting")

    if n < 10:
        print("ERROR: Need at least 10 valid annotated samples.")
        sys.exit(1)

    # ── Stratified-ish split ──────────────────────────────
    random.shuffle(valid_samples)
    n_test = max(1, int(n * 0.10))
    n_val  = max(1, int(n * 0.10))
    n_train = n - n_test - n_val

    test_samples  = valid_samples[:n_test]
    val_samples   = valid_samples[n_test: n_test + n_val]
    train_samples = valid_samples[n_test + n_val:]

    print(f"  Split: train={n_train}  val={n_val}  test={n_test}")

    # ── Create output directories ─────────────────────────
    for split in ("train", "val", "test"):
        (out_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (out_dir / split / "annotations").mkdir(parents=True, exist_ok=True)

    # ── Copy val + test (no augmentation) ────────────────
    for split_name, split_samples in [("val", val_samples), ("test", test_samples)]:
        for img_path, ann_path, ann in split_samples:
            shutil.copy(img_path, out_dir / split_name / "images" / img_path.name)
            shutil.copy(ann_path, out_dir / split_name / "annotations" / ann_path.name)
        print(f"  ✓ {split_name}: {len(split_samples)} samples copied")

    # ── Augment training set ──────────────────────────────
    print(f"\n  Augmenting {n_train} training samples × {len(AUGMENTATIONS)} = "
          f"{n_train * len(AUGMENTATIONS)} augmented + {n_train} originals "
          f"= {n_train * (len(AUGMENTATIONS) + 1)} total train samples\n")

    train_count = 0
    for img_path, ann_path, ann in train_samples:
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"  ✗ Cannot read {img_path.name}")
            continue

        # Copy original
        shutil.copy(img_path, out_dir / "train" / "images" / img_path.name)
        shutil.copy(ann_path, out_dir / "train" / "annotations" / ann_path.name)
        train_count += 1

        # Apply each augmentation
        for aug_name, aug_fn in AUGMENTATIONS:
            try:
                new_img, new_ann = augment_sample(img, ann, aug_name, aug_fn)
                stem = img_path.stem + f"_aug_{aug_name}"
                new_ann["image_path"] = stem + ".png"

                cv2.imwrite(
                    str(out_dir / "train" / "images" / (stem + ".png")),
                    new_img,
                    [cv2.IMWRITE_PNG_COMPRESSION, 3],
                )
                with open(out_dir / "train" / "annotations" / (stem + ".json"), "w") as f:
                    json.dump(new_ann, f, ensure_ascii=False, indent=2)
                train_count += 1
            except Exception as e:
                print(f"  ⚠  Augmentation '{aug_name}' failed for {img_path.name}: {e}")

    # ── Write split manifest ──────────────────────────────
    manifest = {
        "seed": seed,
        "total_originals": n,
        "splits": {
            "train": {"original": n_train, "augmented": train_count},
            "val":   {"original": n_val,   "augmented": n_val},
            "test":  {"original": n_test,  "augmented": n_test},
        },
    }
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\n  ✓ Training samples (incl. augmented): {train_count}")
    print(f"  ✓ Val samples:  {n_val}")
    print(f"  ✓ Test samples: {n_test}")
    print(f"  ✓ Manifest: {out_dir}/manifest.json")


def main():
    parser = argparse.ArgumentParser(
        description="Step 5: Split and augment annotations for training"
    )
    parser.add_argument("--annotations", default="data/annotations")
    parser.add_argument("--images",      default="data/processed")
    parser.add_argument("--out-dir",     default="data/splits")
    parser.add_argument("--seed",        default=42, type=int)
    args = parser.parse_args()

    print(f"\n{'='*55}")
    print(f"  UP NGO Pipeline — Step 5: Split & Augment")
    print(f"{'='*55}\n")

    run(
        Path(args.annotations),
        Path(args.images),
        Path(args.out_dir),
        seed=args.seed,
    )

    print(f"\n  Next step — start training:")
    print(f"  python -m ml.training.train_layoutlm \\")
    print(f"      --train-dir data/splits/train \\")
    print(f"      --val-dir   data/splits/val")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()