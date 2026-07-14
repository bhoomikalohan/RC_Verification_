"""
scripts/evaluate_accuracy.py
=============================
Measures extraction accuracy against ground truth certificates.

HOW TO USE:
  1. Create data/ground_truth.json (template printed when you run with --template)
  2. Fill in the correct values for each certificate you have
  3. Run: python scripts/evaluate_accuracy.py

Output:
  - Per-field accuracy table
  - Overall accuracy score
  - Which fields are weak and why
  - Specific fixes recommended

Usage:
    # First time — generate template from your raw images:
    python scripts/evaluate_accuracy.py --template --images data/raw

    # After filling in ground_truth.json:
    python scripts/evaluate_accuracy.py --ground-truth data/ground_truth.json
"""
import argparse
import json
import os
import sys
import re
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ── Ground truth schema ───────────────────────────────────────────────────────

FIELDS = [
    "ngo_name", "registration_number", "renewal_number",
    "registration_date", "validity_date",
    "district", "address", "pin_code",
    "president_name", "secretary_name", "treasurer_name", "founder_name",
    "organization_type", "act_name",
    "mobile_number", "email", "pan_number",
    "certificate_number", "registrar_office",
]

# Fields where partial match counts (e.g. name transliteration may differ slightly)
FUZZY_FIELDS = {
    "ngo_name", "address", "president_name", "secretary_name",
    "treasurer_name", "founder_name", "registrar_office",
}

# Fields where exact match required
EXACT_FIELDS = {
    "registration_number", "renewal_number", "pin_code",
    "mobile_number", "email", "pan_number", "certificate_number",
    "registration_date", "validity_date",
}

# Fields that are often absent in renewal certs — don't penalise if both null
OPTIONAL_FIELDS = {
    "founder_name", "email", "pan_number", "certificate_number",
    "registrar_office", "address", "pin_code",
}


# ── Matching logic ────────────────────────────────────────────────────────────

def normalise_for_compare(value: str) -> str:
    """Strip punctuation, lowercase, collapse spaces for comparison."""
    if not value:
        return ""
    v = value.lower().strip()
    v = re.sub(r"[^a-z0-9\s]", "", v)
    v = re.sub(r"\s+", " ", v).strip()
    return v


def exact_match(predicted: str, truth: str) -> bool:
    return normalise_for_compare(predicted) == normalise_for_compare(truth)


def fuzzy_match(predicted: str, truth: str, threshold: float = 0.6) -> tuple[bool, float]:
    """
    Token overlap similarity.
    "Tarai Khadi Gramodyog" vs "Tarai Khadi Gramodyog Sansthan" → 0.75 → match
    """
    p_tokens = set(normalise_for_compare(predicted).split())
    t_tokens = set(normalise_for_compare(truth).split())
    if not p_tokens or not t_tokens:
        return False, 0.0
    overlap = len(p_tokens & t_tokens)
    similarity = overlap / max(len(p_tokens), len(t_tokens))
    return similarity >= threshold, round(similarity, 3)


def date_match(predicted: str, truth: str) -> bool:
    """Normalise date separators before comparing."""
    def norm_date(d):
        return re.sub(r"[/\-\.]", "/", d.strip()) if d else ""
    return norm_date(predicted) == norm_date(truth)


def is_match(field: str, predicted: Optional[str], truth: Optional[str]) -> tuple[bool, str]:
    """
    Returns (matched, reason).
    """
    # Both null/missing → not counted (especially for optional fields)
    if not predicted and not truth:
        return True, "both_null"

    # One null, one has value → miss
    if not predicted and truth:
        return False, "not_extracted"
    if predicted and not truth:
        return False, "false_positive"

    # Date fields
    if "date" in field:
        ok = date_match(predicted, truth)
        return ok, "exact" if ok else "date_mismatch"

    # Exact-match fields
    if field in EXACT_FIELDS:
        ok = exact_match(predicted, truth)
        return ok, "exact" if ok else "wrong_value"

    # Fuzzy-match fields
    if field in FUZZY_FIELDS:
        ok, sim = fuzzy_match(predicted, truth)
        return ok, f"fuzzy_{sim:.0%}" if ok else f"partial_{sim:.0%}"

    # Default: exact
    ok = exact_match(predicted, truth)
    return ok, "exact" if ok else "wrong_value"


# ── Run extraction on an image ────────────────────────────────────────────────

def extract_from_image(image_path: str) -> dict:
    """Run the actual extraction pipeline and return field values."""
    from ml.ocr.pipeline import run_ocr
    from ml.extraction.engine import ExtractionEngine
    from ml.extraction.normaliser import normalise_all

    words, boxes = run_ocr(image_path)
    if not words:
        return {}

    ocr_text  = " ".join(words)
    word_boxes = [{"text": w, "box": b, "y": b[1]} for w, b in zip(words, boxes)]

    engine = ExtractionEngine()
    result = engine.extract(
        ocr_text=ocr_text,
        languages_detected=["Hindi", "English"],
        image_path=image_path,
        word_boxes=word_boxes,
    )

    raw = {f: getattr(result, f, None) for f in FIELDS
           if hasattr(result, f)}
    # Also check renewal_number
    raw["renewal_number"] = getattr(result, "renewal_number", None)

    return {k: v for k, v in raw.items() if v}


# ── Evaluation ────────────────────────────────────────────────────────────────

@dataclass
class FieldResult:
    field:      str
    correct:    int = 0
    total:      int = 0
    skipped:    int = 0    # both null
    reasons:    list = field(default_factory=list)

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total > 0 else 0.0


def evaluate(ground_truth_path: str) -> dict:
    with open(ground_truth_path, encoding="utf-8") as f:
        gt_data = json.load(f)

    field_results = {f: FieldResult(field=f) for f in FIELDS}
    cert_scores   = []
    errors        = []

    print(f"\n{'='*60}")
    print(f"  Evaluating {len(gt_data['certificates'])} certificates")
    print(f"{'='*60}\n")

    for cert in gt_data["certificates"]:
        image_path = cert["image_path"]
        truth      = cert["ground_truth"]

        if not Path(image_path).exists():
            errors.append(f"Image not found: {image_path}")
            continue

        print(f"  Processing: {Path(image_path).name} ...", end="", flush=True)

        try:
            predicted = extract_from_image(image_path)
        except Exception as e:
            errors.append(f"{image_path}: {e}")
            print(f" ERROR: {e}")
            continue

        cert_correct = 0
        cert_total   = 0

        for field_name in FIELDS:
            pred_val  = predicted.get(field_name)
            truth_val = truth.get(field_name)

            matched, reason = is_match(field_name, pred_val, truth_val)

            if reason == "both_null":
                field_results[field_name].skipped += 1
                continue

            field_results[field_name].total += 1
            cert_total += 1

            if matched:
                field_results[field_name].correct += 1
                cert_correct += 1
            else:
                field_results[field_name].reasons.append({
                    "image":     Path(image_path).name,
                    "predicted": pred_val,
                    "truth":     truth_val,
                    "reason":    reason,
                })

        cert_acc = cert_correct / cert_total if cert_total > 0 else 0.0
        cert_scores.append(cert_acc)
        print(f" {cert_correct}/{cert_total} fields ({cert_acc:.0%})")

    return {
        "field_results":  field_results,
        "cert_scores":    cert_scores,
        "errors":         errors,
    }


# ── Report ────────────────────────────────────────────────────────────────────

def print_report(eval_results: dict):
    field_results = eval_results["field_results"]
    cert_scores   = eval_results["cert_scores"]
    errors        = eval_results["errors"]

    print(f"\n{'='*60}")
    print(f"  ACCURACY REPORT")
    print(f"{'='*60}\n")

    # Per-field table
    print(f"  {'Field':<28} {'Acc':>6}  {'Correct':>8}  {'Total':>6}  Bar")
    print(f"  {'-'*70}")

    overall_correct = 0
    overall_total   = 0
    weak_fields     = []

    for fname, fr in sorted(field_results.items(), key=lambda x: -x[1].accuracy):
        if fr.total == 0:
            continue
        acc  = fr.accuracy
        bar  = "█" * int(acc * 20) + "░" * (20 - int(acc * 20))
        flag = "" if acc >= 0.80 else ("⚠" if acc >= 0.50 else "✗")
        print(f"  {fname:<28} {acc:>5.0%}   {fr.correct:>6}/{fr.total:<6}  {bar} {flag}")
        overall_correct += fr.correct
        overall_total   += fr.total
        if acc < 0.80:
            weak_fields.append((fname, fr))

    overall_acc = overall_correct / overall_total if overall_total > 0 else 0.0
    cert_avg    = sum(cert_scores) / len(cert_scores) if cert_scores else 0.0

    print(f"\n  {'─'*70}")
    print(f"  {'OVERALL':<28} {overall_acc:>5.0%}   {overall_correct:>6}/{overall_total:<6}")
    print(f"\n  Average per-certificate accuracy: {cert_avg:.0%}")
    print(f"  Certificates evaluated: {len(cert_scores)}")

    # Weak field diagnosis
    if weak_fields:
        print(f"\n{'='*60}")
        print(f"  WEAK FIELDS — DIAGNOSIS & FIXES")
        print(f"{'='*60}")

        FIXES = {
            "ngo_name": [
                "NGO name pattern often picks up document title instead of actual name.",
                "Fix: add the specific certificate's preamble phrase to TITLE_PHRASES list.",
                "Fix: run --show-full-text on the certificate to see raw OCR, then add pattern.",
            ],
            "registration_date": [
                "OCR misreads '1' as 'i' or 'l' in dates (i0/03/i992 → 10/03/1992).",
                "Fix: preprocessor.fix_ocr_digits() should handle this — verify it's being called.",
                "Fix: add the exact date context phrase from the certificate to REG_DATE_CTX list.",
            ],
            "validity_date": [
                "Renewal certs use 'नवीकृत' or year-range (2006-2007) instead of a standard date.",
                "Fix: add the specific phrase that precedes validity date in your certificates.",
            ],
            "address": [
                "Address extraction is hardest — multi-line, no standard label in all certs.",
                "Fix: if address has a consistent anchor phrase, add it to _address() in engine.py.",
                "Improvement: annotate addresses in LabelStudio and retrain LayoutLMv3.",
            ],
            "president_name": [
                "Name anchor regex requires 'president' or 'अध्यक्ष' label in the text.",
                "Fix: check if your certificates use a different label — add it to NAME_ANCHORS.",
            ],
            "secretary_name": [
                "Same as president — check the exact label used in your certificate format.",
            ],
        }

        for fname, fr in weak_fields:
            print(f"\n  ⚠  {fname.upper()} — accuracy: {fr.accuracy:.0%}")
            fixes = FIXES.get(fname, ["No specific fix available — consider adding more regex patterns."])
            for fix in fixes:
                print(f"     • {fix}")
            # Show examples of what went wrong
            if fr.reasons:
                print(f"     Examples of mismatches:")
                for ex in fr.reasons[:2]:
                    print(f"       {ex['image']}: predicted='{ex['predicted']}' | truth='{ex['truth']}'")

    # Errors
    if errors:
        print(f"\n  ERRORS:")
        for e in errors:
            print(f"    ✗ {e}")

    print(f"\n{'='*60}\n")
    return overall_acc


# ── Template generator ────────────────────────────────────────────────────────

def generate_template(image_dir: str, output_path: str = "data/ground_truth.json"):
    images = sorted([
        str(f) for f in Path(image_dir).iterdir()
        if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    ])
    if not images:
        print(f"No images found in {image_dir}")
        return

    template = {
        "_instructions": (
            "Fill in the ground_truth for each certificate. "
            "Use null for fields not present in the certificate. "
            "Use English values (transliterated if needed). "
            "Dates in DD/MM/YYYY format."
        ),
        "certificates": [
            {
                "image_path": img,
                "ground_truth": {f: None for f in FIELDS}
            }
            for img in images
        ]
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(template, f, ensure_ascii=False, indent=2)

    print(f"\nTemplate created: {output_path}")
    print(f"Fill in the ground_truth values for {len(images)} certificates.")
    print(f"Then run: python scripts/evaluate_accuracy.py --ground-truth {output_path}\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Evaluate extraction accuracy")
    parser.add_argument("--ground-truth", default="data/ground_truth.json")
    parser.add_argument("--template",     action="store_true",
                        help="Generate empty ground truth template")
    parser.add_argument("--images",       default="data/raw",
                        help="Image dir for template generation")
    parser.add_argument("--save-report",  default="data/accuracy_report.json")
    args = parser.parse_args()

    if args.template:
        generate_template(args.images, args.ground_truth)
        return

    if not Path(args.ground_truth).exists():
        print(f"\nGround truth file not found: {args.ground_truth}")
        print(f"Generate a template first:")
        print(f"  python scripts/evaluate_accuracy.py --template --images data/raw\n")
        sys.exit(1)

    results = evaluate(args.ground_truth)
    overall = print_report(results)

    # Save JSON report
    report = {
        "overall_accuracy": overall,
        "per_field": {
            fname: {
                "accuracy": fr.accuracy,
                "correct":  fr.correct,
                "total":    fr.total,
                "failures": fr.reasons[:5],
            }
            for fname, fr in results["field_results"].items()
            if fr.total > 0
        },
        "per_certificate": results["cert_scores"],
    }
    with open(args.save_report, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  Report saved: {args.save_report}\n")


if __name__ == "__main__":
    main()