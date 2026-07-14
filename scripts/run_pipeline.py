#!/usr/bin/env python3
"""
scripts/run_pipeline.py
========================
Master script — runs all 5 data preparation steps in sequence.

Usage:
    # Run everything from scratch:
    python scripts/run_pipeline.py --input data/raw

    # Resume from a specific step (1-5):
    python scripts/run_pipeline.py --from-step 4

    # Check status only (shows what's done):
    python scripts/run_pipeline.py --status
"""
import argparse
import subprocess
import sys
import json
from pathlib import Path
from datetime import datetime
from pdf2image import convert_from_path

def convert_pdfs_to_images(input_dir):
    pdfs = list(Path(input_dir).glob("*.pdf"))

    for pdf in pdfs:
        print(f"Converting PDF: {pdf}")

        images = convert_from_path(pdf)

        for i, img in enumerate(images):
            out_path = pdf.parent / f"{pdf.stem}_{i}.png"
            img.save(out_path, "PNG")

        pdf.unlink()  # optional: remove original PDF

STEPS = [
    {
        "number": 1,
        "name":   "Ingest & Normalise",
        "module": "scripts.data_pipeline.step1_ingest",
        "done_marker": "data/quality_report.json",
        "description": "Fixes EXIF rotation, deskews, enhances contrast on raw phone photos",
    },
    {
        "number": 2,
        "name":   "OCR Skeletons",
        "module": "scripts.data_pipeline.step2_ocr_skeletons",
        "done_marker": "data/annotations",
        "description": "Runs Tesseract Hindi+English on processed images, creates annotation JSONs",
    },
    {
        "number": 3,
        "name":   "LabelStudio Setup",
        "module": "scripts.data_pipeline.step3_labelstudio_setup",
        "done_marker": "data/labelstudio_import.json",
        "description": "Sets up annotation tool — YOU annotate manually after this step",
        "manual_step": True,
        "manual_instructions": """
  ┌─────────────────────────────────────────────────────┐
  │  MANUAL STEP — Human Annotation Required            │
  └─────────────────────────────────────────────────────┘

  After LabelStudio opens in your browser:
    1. Create a project, paste the label config
    2. Import data/labelstudio_import.json
    3. Annotate all 100 certificates (draw boxes around field values)
    4. Export: Project → Export → JSON-MIN
    5. Save as: data/labelstudio_export.json
    6. Come back and run: python scripts/run_pipeline.py --from-step 4
  """,
    },
    {
        "number": 4,
        "name":   "Convert Annotations",
        "module": "scripts.data_pipeline.step4_convert_annotations",
        "done_marker": "data/annotations",
        "description": "Converts LabelStudio export to IOB2-labelled LayoutLMv3 format",
        "requires_file": "data/labelstudio_export.json",
    },
    {
        "number": 5,
        "name":   "Split & Augment",
        "module": "scripts.data_pipeline.step5_split_and_augment",
        "done_marker": "data/splits/manifest.json",
        "description": "80/10/10 split + 5× augmentation → ~400 effective training samples",
    },
]


def check_status():
    print(f"\n  UP NGO Training Pipeline — Status")
    print(f"  {'Step':<5} {'Name':<25} {'Status':<12} Description")
    print(f"  {'-'*75}")

    for step in STEPS:
        marker = Path(step["done_marker"])
        if marker.exists():
            status = "✓ Done"
        elif step.get("manual_step"):
            ls_export = Path("data/labelstudio_export.json")
            status = "✓ Done" if ls_export.exists() else "⏳ Manual"
        else:
            status = "○ Pending"

        print(f"  {step['number']:<5} {step['name']:<25} {status:<12} {step['description']}")

    print()
    ann_count = len(list(Path("data/annotations").glob("*.json"))) if Path("data/annotations").exists() else 0
    split_manifest = Path("data/splits/manifest.json")
    if split_manifest.exists():
        with open(split_manifest) as f:
            manifest = json.load(f)
        print(f"  Splits ready:")
        print(f"    Train: {manifest['splits']['train']['augmented']} samples (incl. augmented)")
        print(f"    Val:   {manifest['splits']['val']['original']} samples")
        print(f"    Test:  {manifest['splits']['test']['original']} samples")
    elif ann_count > 0:
        print(f"  Annotations: {ann_count} files in data/annotations/")


def run_step(step: dict, extra_args: list = None):
    print(f"\n{'='*60}")
    print(f"  STEP {step['number']}: {step['name']}")
    print(f"{'='*60}")

    # Check for required input files
    if "requires_file" in step:
        req = Path(step["requires_file"])
        if not req.exists():
            print(f"\n  ✗ Required file not found: {req}")
            print(f"    Complete Step 3 (annotation) first.")
            return False

    if step.get("manual_step"):
        # Run LabelStudio setup, then pause for human annotation
        cmd = [sys.executable, "-m", step["module"]]
        subprocess.run(cmd)
        print(step["manual_instructions"])
        return False  # Signal: pipeline paused for human input

    cmd = [sys.executable, "-m", step["module"]] + (extra_args or [])
    result = subprocess.run(cmd)
    return result.returncode == 0


def main():
    parser = argparse.ArgumentParser(description="UP NGO Training Pipeline Master Runner")
    parser.add_argument("--input",      default="data/raw",  help="Directory with raw certificate images")
    parser.add_argument("--from-step",  default=1, type=int, help="Start from this step number (1-5)")
    parser.add_argument("--only-step",  default=None, type=int, help="Run only this step")
    parser.add_argument("--status",     action="store_true",  help="Show pipeline status and exit")
    args = parser.parse_args()

    if args.status:
        check_status()
        return

    print(f"\n{'='*60}")
    print(f"  UP NGO Certificate — Training Data Pipeline")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'='*60}")

    

    # Ensure data/raw exists
    raw_dir = Path(args.input)
    convert_pdfs_to_images(raw_dir)
    if not raw_dir.exists():
        raw_dir.mkdir(parents=True)
        print(f"\n  Created {raw_dir}/")
        print(f"  ➜ Put your 100 certificate JPG/PNG files in {raw_dir}/")
        print(f"    Then re-run this script.\n")
        return

    raw_images = list(raw_dir.glob("*.jpg")) + list(raw_dir.glob("*.jpeg")) + list(raw_dir.glob("*.png"))
    if not raw_images:
        print(f"\n  No images found in {raw_dir}/")
        print(f"  ➜ Copy your 100 certificate images there and re-run.\n")
        return

    print(f"\n  Found {len(raw_images)} images in {raw_dir}/\n")

    start_step = args.only_step or args.from_step
    end_step   = args.only_step or 5

    for step in STEPS:
        n = step["number"]
        if n < start_step or n > end_step:
            continue

        success = run_step(step)

        if not success:
            if step.get("manual_step"):
                print(f"\n  Pipeline paused at Step {n} for manual annotation.")
                print(f"  After annotating, resume with:")
                print(f"    python scripts/run_pipeline.py --from-step 4\n")
            else:
                print(f"\n  ✗ Step {n} failed. Check errors above.")
            break
    else:
        print(f"\n{'='*60}")
        print(f"  ✓ All steps complete!")
        print(f"\n  Start training:")
        print(f"    python -m ml.training.train_layoutlm \\")
        print(f"        --train-dir data/splits/train \\")
        print(f"        --val-dir   data/splits/val")
        print(f"\n  Smoke test (no GPU, 5 steps):")
        print(f"    python -m ml.training.train_layoutlm --smoke-test")
        print(f"{'='*60}\n")


if __name__ == "__main__":
    main()