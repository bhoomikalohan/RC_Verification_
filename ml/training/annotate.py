"""
Annotation Pipeline Helper
---------------------------
Assists in creating training annotations for LayoutLMv3 fine-tuning.

Workflow:
  1. Run OCR on a raw certificate image to get word-box candidates
  2. Dump a JSON skeleton with words, boxes, and empty labels
  3. A human annotator fills in the labels (B-NGO_NAME, I-NGO_NAME, B-REG_NO, ...)
  4. Validated annotations are saved to data/annotations/

Run:
    python -m ml.training.annotate --image data/images/cert_001.jpg --out data/annotations/

For bulk annotation, use LabelStudio with the custom NER template.
Export format from LabelStudio: JSON-MIN → then run convert_labelstudio_export().
"""
import json
import argparse
import sys
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# IOB2 label set — must match train_layoutlm.py LABEL_LIST
VALID_LABELS = {
    "O",
    "B-NGO_NAME", "I-NGO_NAME",
    "B-REG_NO", "I-REG_NO",
    "B-REG_DATE", "I-REG_DATE",
    "B-VALIDITY_DATE", "I-VALIDITY_DATE",
    "B-ADDRESS", "I-ADDRESS",
    "B-DISTRICT", "I-DISTRICT",
    "B-PIN_CODE", "I-PIN_CODE",
    "B-FOUNDER", "I-FOUNDER",
    "B-PRESIDENT", "I-PRESIDENT",
    "B-SECRETARY", "I-SECRETARY",
    "B-TREASURER", "I-TREASURER",
    "B-ORG_TYPE", "I-ORG_TYPE",
    "B-ACT_NAME", "I-ACT_NAME",
    "B-CERT_NO", "I-CERT_NO",
    "B-REGISTRAR_OFFICE", "I-REGISTRAR_OFFICE",
    "B-MOBILE", "I-MOBILE",
    "B-EMAIL", "I-EMAIL",
    "B-PAN", "I-PAN",
    "B-AADHAAR", "I-AADHAAR",
}


def ocr_image_to_skeleton(image_path: str) -> dict:
    """
    Run Tesseract on the image and produce a JSON skeleton
    with all words/boxes filled in and labels set to "O".
    The annotator replaces "O" with real IOB2 labels.
    """
    try:
        import pytesseract
        import cv2
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Cannot read: {image_path}")

        data = pytesseract.image_to_data(
            img, lang="hin+eng",
            config="--oem 3 --psm 6",
            output_type=pytesseract.Output.DICT,
        )

        h, w = img.shape[:2]
        words, boxes, labels = [], [], []

        for i, word in enumerate(data["text"]):
            if int(data["conf"][i]) < 40 or not word.strip():
                continue
            x, y, bw, bh = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
            # Normalise to 0-1000 for LayoutLMv3
            norm_box = [
                int(x / w * 1000),
                int(y / h * 1000),
                int((x + bw) / w * 1000),
                int((y + bh) / h * 1000),
            ]
            words.append(word)
            boxes.append(norm_box)
            labels.append("O")

        return {
            "image_path": Path(image_path).name,
            "image_width": w,
            "image_height": h,
            "words": words,
            "boxes": boxes,
            "labels": labels,
        }

    except ImportError:
        logger.error("pytesseract and opencv are required. Install them first.")
        sys.exit(1)


def validate_annotation(annotation: dict) -> list[str]:
    """
    Validate an annotation dict. Returns list of error strings (empty = valid).
    """
    errors = []
    words = annotation.get("words", [])
    boxes = annotation.get("boxes", [])
    labels = annotation.get("labels", [])

    if not (len(words) == len(boxes) == len(labels)):
        errors.append(f"Length mismatch: words={len(words)}, boxes={len(boxes)}, labels={len(labels)}")

    for i, label in enumerate(labels):
        if label not in VALID_LABELS:
            errors.append(f"Word {i} ('{words[i]}'): invalid label '{label}'")

    for i, box in enumerate(boxes):
        if len(box) != 4:
            errors.append(f"Box {i}: expected [x1,y1,x2,y2], got {box}")
        elif not all(0 <= v <= 1000 for v in box):
            errors.append(f"Box {i}: values out of 0-1000 range: {box}")

    # IOB2 consistency: I-X must follow B-X or I-X
    prev_base = None
    for i, label in enumerate(labels):
        if label.startswith("I-"):
            base = label[2:]
            if prev_base != base:
                errors.append(f"Token {i}: I-{base} without preceding B-{base}")
        prev_base = label[2:] if label != "O" else None

    return errors


def convert_labelstudio_export(export_path: str, image_dir: str, out_dir: str):
    """
    Convert a LabelStudio JSON-MIN export to our annotation format.

    LabelStudio export schema (NER on OCR task):
    [
      {
        "data": {"image": "/data/cert_001.jpg"},
        "annotations": [{
          "result": [
            {
              "type": "rectanglelabels",
              "value": {"x": 10, "y": 20, "width": 15, "height": 3,
                        "rotation": 0, "rectanglelabels": ["NGO_NAME"]},
              "meta": {"text": ["Jan Kalyan"]}
            }
          ]
        }]
      }
    ]
    """
    import os
    with open(export_path) as f:
        ls_data = json.load(f)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    converted = 0

    for item in ls_data:
        image_name = Path(item["data"]["image"]).name
        image_path = os.path.join(image_dir, image_name)

        # First get the skeleton (words + boxes from OCR)
        if not os.path.exists(image_path):
            logger.warning(f"Image not found: {image_path}")
            continue

        skeleton = ocr_image_to_skeleton(image_path)
        iw, ih = skeleton["image_width"], skeleton["image_height"]

        # Build a lookup: box_region → label
        labeled_regions = []
        for ann in item.get("annotations", [{}]):
            for r in ann.get("result", []):
                if r["type"] != "rectanglelabels":
                    continue
                v = r["value"]
                ls_label = v["rectanglelabels"][0]  # e.g. "NGO_NAME"
                # Convert % coords to 0-1000 normalised
                x1 = int(v["x"] / 100 * 1000)
                y1 = int(v["y"] / 100 * 1000)
                x2 = int((v["x"] + v["width"]) / 100 * 1000)
                y2 = int((v["y"] + v["height"]) / 100 * 1000)
                labeled_regions.append((x1, y1, x2, y2, ls_label))

        # Assign IOB2 labels to OCR words by box overlap
        def overlaps(word_box, region):
            wx1, wy1, wx2, wy2 = word_box
            rx1, ry1, rx2, ry2, _ = region
            return not (wx2 < rx1 or wx1 > rx2 or wy2 < ry1 or wy1 > ry2)

        labels = []
        seen_labels: dict[str, bool] = {}  # label → seen_B flag
        for box in skeleton["boxes"]:
            assigned = "O"
            for region in labeled_regions:
                if overlaps(box, region):
                    ls_label = region[4]
                    if not seen_labels.get(ls_label):
                        assigned = f"B-{ls_label}"
                        seen_labels[ls_label] = True
                    else:
                        assigned = f"I-{ls_label}"
                    break
            else:
                # Reset seen flags for labels whose regions ended
                seen_labels = {}
            labels.append(assigned)

        skeleton["labels"] = labels

        # Validate before saving
        errors = validate_annotation(skeleton)
        if errors:
            logger.warning(f"{image_name}: {len(errors)} validation error(s) — skipping")
            for e in errors:
                logger.warning(f"  {e}")
            continue

        out_file = out_path / (Path(image_name).stem + ".json")
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(skeleton, f, ensure_ascii=False, indent=2)
        converted += 1

    logger.info(f"Converted {converted}/{len(ls_data)} annotations → {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="UP NGO Certificate annotation tool")
    sub = parser.add_subparsers(dest="command")

    # Skeleton generation
    sk = sub.add_parser("skeleton", help="Generate annotation skeleton from image")
    sk.add_argument("--image", required=True, help="Path to certificate image")
    sk.add_argument("--out", required=True, help="Output directory for JSON skeleton")

    # LabelStudio conversion
    ls = sub.add_parser("convert-ls", help="Convert LabelStudio export to annotation format")
    ls.add_argument("--export", required=True, help="LabelStudio JSON export file")
    ls.add_argument("--images", required=True, help="Directory containing certificate images")
    ls.add_argument("--out", required=True, help="Output directory for annotation JSONs")

    # Validate
    val = sub.add_parser("validate", help="Validate an annotation JSON file")
    val.add_argument("--file", required=True, help="Annotation JSON to validate")

    args = parser.parse_args()

    if args.command == "skeleton":
        skeleton = ocr_image_to_skeleton(args.image)
        out = Path(args.out) / (Path(args.image).stem + ".json")
        Path(args.out).mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(skeleton, f, ensure_ascii=False, indent=2)
        logger.info(f"Skeleton saved: {out} ({len(skeleton['words'])} words)")

    elif args.command == "convert-ls":
        convert_labelstudio_export(args.export, args.images, args.out)

    elif args.command == "validate":
        with open(args.file, encoding="utf-8") as f:
            ann = json.load(f)
        errors = validate_annotation(ann)
        if errors:
            logger.error(f"{len(errors)} error(s):")
            for e in errors:
                logger.error(f"  {e}")
            sys.exit(1)
        logger.info("Annotation is valid ✓")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()