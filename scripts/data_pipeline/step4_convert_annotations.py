"""
scripts/data_pipeline/step4_convert_annotations.py
====================================================
Step 4 of 5 — Converts LabelStudio export → LayoutLMv3 training format.

After you finish annotating in LabelStudio:
  Project → Export → JSON-MIN → save as data/labelstudio_export.json

This script:
  1. Parses the LabelStudio export
  2. Matches drawn bounding boxes back to OCR word tokens
  3. Assigns IOB2 labels to each token
  4. Validates: length consistency, IOB2 rules, box ranges
  5. Saves one JSON per certificate to data/annotations/
  6. Prints a per-field annotation coverage report

Usage:
    python -m scripts.data_pipeline.step4_convert_annotations \
        --export data/labelstudio_export.json \
        --images data/processed \
        --skeletons data/annotations \
        --out data/annotations
"""
import argparse
import json
import sys
from pathlib import Path
from collections import defaultdict


# ── IOB2 field → label mapping ───────────────────────────────────────────────
LABEL_FIELDS = [
    "NGO_NAME",
    "REGISTRATION_NUMBER",
    "DATE_OF_REGISTRATION",
    "VALIDITY",
    "ISSUE_DATE",
    "ADDRESS",
    "AUTHORITY"
]


VALID_LABELS = {"O"} | {f"{p}-{f}" for f in LABEL_FIELDS for p in ("B", "I")}


# ── Box overlap (IoU-style) ───────────────────────────────────────────────────

def box_overlap_ratio(word_box: list, region_box: list) -> float:
    """
    Returns what fraction of word_box is covered by region_box.
    Both boxes in 0-1000 normalised coordinates [x1, y1, x2, y2].
    """
    wx1, wy1, wx2, wy2 = word_box
    rx1, ry1, rx2, ry2 = region_box

    inter_x1 = max(wx1, rx1)
    inter_y1 = max(wy1, ry1)
    inter_x2 = min(wx2, rx2)
    inter_y2 = min(wy2, ry2)

    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0

    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    word_area  = max((wx2 - wx1) * (wy2 - wy1), 1)
    return inter_area / word_area


# ── LabelStudio → annotation box converter ───────────────────────────────────

def ls_result_to_box_1000(result: dict, img_w: int, img_h: int) -> list[int]:
    """
    Convert a LabelStudio result value (% coords) to 0-1000 normalised box.
    """
    v = result["value"]
    x1 = int(v["x"] / 100 * 1000)
    y1 = int(v["y"] / 100 * 1000)
    x2 = int((v["x"] + v["width"]) / 100 * 1000)
    y2 = int((v["y"] + v["height"]) / 100 * 1000)
    return [
        max(0, min(x1, 1000)),
        max(0, min(y1, 1000)),
        max(0, min(x2, 1000)),
        max(0, min(y2, 1000)),
    ]


# ── IOB2 label assignment ─────────────────────────────────────────────────────

def assign_iob2_labels(
    words: list[str],
    boxes: list[list[int]],
    labeled_regions: list[dict],   # [{box: [...], field: "NGO_NAME"}]
    overlap_threshold: float = 0.5,
) -> list[str]:
    """
    For each word token, find the labeled region that covers it most.
    Assign B- for the first token in a region, I- for continuations.
    """
    labels = ["O"] * len(words)
    field_active: dict[str, bool] = {}   # tracks whether we've seen B- for this field

    # Sort regions top-to-bottom, left-to-right for consistent IOB2 assignment
    labeled_regions = sorted(
        labeled_regions,
        key=lambda r: (r["box"][1], r["box"][0])
    )

    for region in labeled_regions:
        field = region["field"]
        region_box = region["box"]
        first_in_region = True

        for i, (word, word_box) in enumerate(zip(words, boxes)):
            if box_overlap_ratio(word_box, region_box) >= overlap_threshold:
                if first_in_region:
                    labels[i] = f"B-{field}"
                    first_in_region = False
                else:
                    labels[i] = f"I-{field}"

    return labels


# ── Validation ────────────────────────────────────────────────────────────────

def validate_annotation(ann: dict) -> list[str]:
    errors = []
    words  = ann.get("words", [])
    boxes  = ann.get("boxes", [])
    labels = ann.get("labels", [])

    if not (len(words) == len(boxes) == len(labels)):
        errors.append(
            f"Length mismatch: words={len(words)}, boxes={len(boxes)}, labels={len(labels)}"
        )
        return errors  # can't check further

    for i, label in enumerate(labels):
        if label not in VALID_LABELS:
            errors.append(f"Token {i} ('{words[i]}'): unknown label '{label}'")

    for i, box in enumerate(boxes):
        if len(box) != 4:
            errors.append(f"Box {i}: wrong length {len(box)}")
        elif not all(0 <= v <= 1000 for v in box):
            errors.append(f"Box {i}: out of 0-1000 range: {box}")

    # IOB2 continuity: I-X must follow B-X or I-X
    prev_field = None
    for i, label in enumerate(labels):
        if label.startswith("I-"):
            field = label[2:]
            if prev_field != field:
                errors.append(
                    f"Token {i} ('{words[i]}'): I-{field} without preceding B-{field}"
                )
        prev_field = label[2:] if label != "O" else None

    return errors


# ── Main converter ────────────────────────────────────────────────────────────

def convert(export_path: Path, skeletons_dir: Path, out_dir: Path) -> dict:
    with open(export_path, encoding="utf-8") as f:
        ls_data = json.load(f)

    out_dir.mkdir(parents=True, exist_ok=True)
    stats = defaultdict(int)
    field_coverage = defaultdict(int)
    converted, errors_total = 0, 0

    for item in ls_data:
        # ── Identify image ────────────────────────────────
        image_url = item.get("data", {}).get("image", "")
        image_name = Path(image_url.split("?d=")[-1]).name if "?d=" in image_url else Path(image_url).name
        stem = Path(image_name).stem

        skeleton_path = skeletons_dir / (stem + ".json")
        if not skeleton_path.exists():
            print(f"  ⚠  Skeleton not found for '{image_name}' — skipping")
            stats["skipped"] += 1
            continue

        with open(skeleton_path, encoding="utf-8") as f:
            skeleton = json.load(f)

        img_w = skeleton.get("image_width", 1000)
        img_h = skeleton.get("image_height", 1000)

        # ── Parse LabelStudio annotations ─────────────────
        labeled_regions = []
        for ann in item.get("annotations", []):
            for result in ann.get("result", []):
                if result.get("type") != "rectanglelabels":
                    continue
                labels_list = result["value"].get("rectanglelabels", [])
                if not labels_list:
                    continue
                field = labels_list[0]   # e.g. "NGO_NAME"
                box = ls_result_to_box_1000(result, img_w, img_h)
                labeled_regions.append({"field": field, "box": box})
                field_coverage[field] += 1

        if not labeled_regions:
            print(f"  ⚠  No annotations found for '{image_name}' — check LabelStudio export")
            stats["no_labels"] += 1
            continue

        # ── Assign IOB2 labels to OCR tokens ──────────────
        iob2_labels = assign_iob2_labels(
            skeleton["words"],
            skeleton["boxes"],
            labeled_regions,
        )

        annotation = {
            "image_path": image_name,
            "image_width": img_w,
            "image_height": img_h,
            "words": skeleton["words"],
            "boxes": skeleton["boxes"],
            "labels": iob2_labels,
        }

        # ── Validate ──────────────────────────────────────
        errs = validate_annotation(annotation)
        if errs:
            print(f"  ✗  {image_name}: {len(errs)} validation error(s)")
            for e in errs[:3]:
                print(f"       {e}")
            errors_total += len(errs)
            stats["validation_errors"] += 1
            # Still save — annotator can fix manually
        
        out_path = out_dir / (stem + ".json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(annotation, f, ensure_ascii=False, indent=2)

        converted += 1
        stats["converted"] += 1
        print(f"  ✓  {image_name:<40} {len(labeled_regions)} regions → {sum(1 for l in iob2_labels if l != 'O')} labeled tokens")

    return dict(stats), dict(field_coverage), converted, errors_total


def print_coverage_report(field_coverage: dict, total: int):
    print(f"\n  Field coverage across {total} certificates:")
    print(f"  {'Field':<25} {'Count':>6}  {'Coverage':>8}")
    print(f"  {'-'*45}")
    for field in LABEL_FIELDS:
        count = field_coverage.get(field, 0)
        pct = count / max(total, 1) * 100
        bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
        status = "✓" if pct >= 50 else "⚠" if pct > 0 else "✗"
        print(f"  {status} {field:<23} {count:>6}  {pct:>7.0f}%  {bar}")

    low = [f for f in LABEL_FIELDS if field_coverage.get(f, 0) / max(total, 1) < 0.3]
    if low:
        print(f"\n  ⚠  Low coverage fields (< 30%): {', '.join(low)}")
        print(f"     These fields may not train well. Add more examples if possible.")


def main():
    parser = argparse.ArgumentParser(
        description="Step 4: Convert LabelStudio export to training annotations"
    )
    parser.add_argument("--export",    default="data/labelstudio_export.json")
    parser.add_argument("--skeletons", default="data/annotations")
    parser.add_argument("--images",    default="data/processed")
    parser.add_argument("--out",       default="data/annotations")
    args = parser.parse_args()

    export_path = Path(args.export)
    if not export_path.exists():
        print(f"ERROR: Export file not found: {export_path}")
        print("  Export from LabelStudio: Project → Export → JSON-MIN")
        sys.exit(1)

    print(f"\n{'='*55}")
    print(f"  UP NGO Pipeline — Step 4: Convert Annotations")
    print(f"{'='*55}\n")

    stats, field_coverage, converted, errors_total = convert(
        export_path,
        Path(args.skeletons),
        Path(args.out),
    )

    print_coverage_report(field_coverage, converted)

    print(f"\n{'='*55}")
    print(f"  Converted:  {converted} annotations")
    print(f"  Validation: {errors_total} error(s) across {stats.get('validation_errors', 0)} files")
    print(f"  Output:     {args.out}/")
    print(f"\n  Next step:")
    print(f"  python -m scripts.data_pipeline.step5_split_and_augment \\")
    print(f"      --annotations data/annotations \\")
    print(f"      --images data/processed")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()