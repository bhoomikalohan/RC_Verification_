"""
scripts/data_pipeline/step3_labelstudio_setup.py
=================================================
Step 3 of 5 — Sets up LabelStudio for visual annotation of your certificates.

LabelStudio is a free, open-source web annotation tool.
It shows you the certificate image + all OCR word boxes side by side.
You click on a word and assign it a label — no typing required.

What this script does:
  1. Installs LabelStudio (if not already installed)
  2. Creates a project with the correct label configuration
  3. Imports your 100 processed images + OCR skeletons as pre-annotations
  4. Opens the browser at the annotation interface

Usage:
    python -m scripts.data_pipeline.step3_labelstudio_setup \
        --images data/processed \
        --annotations data/annotations \
        --port 8080
"""
import argparse
import json
import os
import subprocess
import sys
import webbrowser
from pathlib import Path
import time


# ── LabelStudio label config (XML) ───────────────────────────────────────────
# This defines the annotation interface: image + bounding box labels.

LABEL_CONFIG = """
<View>
  <Image name="image" value="$image" zoom="true" zoomControl="true"/>
  <RectangleLabels name="label" toName="image" strokeWidth="2">
    <!-- NGO Details -->
    <Label value="NGO_NAME"          background="#3B82F6"/>
    <Label value="REG_NO"            background="#8B5CF6"/>
    <Label value="REG_DATE"          background="#06B6D4"/>
    <Label value="VALIDITY_DATE"     background="#0EA5E9"/>
    <!-- Location -->
    <Label value="ADDRESS"           background="#10B981"/>
    <Label value="DISTRICT"          background="#34D399"/>
    <Label value="PIN_CODE"          background="#6EE7B7"/>
    <!-- Officials -->
    <Label value="FOUNDER"           background="#F59E0B"/>
    <Label value="PRESIDENT"         background="#FBBF24"/>
    <Label value="SECRETARY"         background="#FCD34D"/>
    <Label value="TREASURER"         background="#FDE68A"/>
    <!-- Legal -->
    <Label value="ORG_TYPE"          background="#EF4444"/>
    <Label value="ACT_NAME"          background="#F87171"/>
    <Label value="CERT_NO"           background="#FCA5A5"/>
    <Label value="REGISTRAR_OFFICE"  background="#DC2626"/>
    <!-- Contact / IDs -->
    <Label value="MOBILE"            background="#EC4899"/>
    <Label value="EMAIL"             background="#F472B6"/>
    <Label value="PAN"               background="#9333EA"/>
    <Label value="AADHAAR"           background="#C084FC"/>
  </RectangleLabels>
</View>
"""

# ── Annotation quick-reference guide (printed in terminal) ───────────────────

ANNOTATION_GUIDE = """
╔══════════════════════════════════════════════════════════════════╗
║         ANNOTATION GUIDE — UP NGO Registration Certificates      ║
╠══════════════════════════════════════════════════════════════════╣
║  COLOUR   LABEL              WHAT TO SELECT                      ║
╠══════════════════════════════════════════════════════════════════╣
║  BLUE     NGO_NAME           Full society/NGO name               ║
║  PURPLE   REG_NO             Registration number (REG/UP/XXXXX)  ║
║  CYAN     REG_DATE           Date of registration                ║
║  TEAL     VALIDITY_DATE      Valid up to / validity date         ║
╠══════════════════════════════════════════════════════════════════╣
║  GREEN    ADDRESS            Full address (draw around all lines) ║
║  L.GREEN  DISTRICT           District name only                  ║
║  MINT     PIN_CODE           6-digit PIN code                    ║
╠══════════════════════════════════════════════════════════════════╣
║  AMBER    FOUNDER            Founder / संस्थापक name             ║
║  YELLOW   PRESIDENT          President / अध्यक्ष name            ║
║  L.YEL    SECRETARY          Secretary / सचिव name               ║
║  CREAM    TREASURER          Treasurer / कोषाध्यक्ष name         ║
╠══════════════════════════════════════════════════════════════════╣
║  RED      ORG_TYPE           Society / Trust / NGO               ║
║  L.RED    ACT_NAME           e.g. "Societies Registration Act"   ║
║  PINK     CERT_NO            Certificate serial number           ║
║  D.RED    REGISTRAR_OFFICE   Registrar office full name          ║
╠══════════════════════════════════════════════════════════════════╣
║  PINK2    MOBILE             10-digit mobile number              ║
║  ROSE     EMAIL              Email address                       ║
║  VIOLET   PAN                PAN number (AAAAA9999A)             ║
║  LAVNDR   AADHAAR            Aadhaar (masked ok: xxxx-xxxx-1234)║
╠══════════════════════════════════════════════════════════════════╣
║  RULES:                                                          ║
║  • Draw boxes TIGHTLY around the VALUE, not the label text       ║
║  • For multi-line addresses: draw ONE large box around all lines  ║
║  • Ignore stamps, seals, signatures — don't label them           ║
║  • If a field is absent, skip it — don't force a label           ║
║  • Hindi and English — annotate both the same way                ║
╚══════════════════════════════════════════════════════════════════╝
"""


def check_labelstudio_installed() -> bool:
    try:
        result = subprocess.run(
            ["label-studio", "version"],
            capture_output=True, text=True
        )
        return result.returncode == 0
    except FileNotFoundError:
        return False


def install_labelstudio():
    print("  Installing LabelStudio...")
    subprocess.check_call([
        sys.executable, "-m", "pip", "install",
        "label-studio==1.12.0", "--quiet"
    ])
    print("  ✓ LabelStudio installed")


def create_project_config(output_dir: Path):
    """Write the LabelStudio project config files."""
    config_path = output_dir / "labelstudio_project.json"
    config = {
        "title": "UP NGO Certificates — Field Annotation",
        "label_config": LABEL_CONFIG,
        "description": "Annotate field boundaries on UP NGO Registration Certificates for LayoutLMv3 training.",
        "instructions": (
            "Draw bounding boxes around field VALUES (not labels). "
            "Refer to the colour guide. Multi-line fields: one large box."
        ),
    }
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    print(f"  ✓ Project config written: {config_path}")
    return config_path


def generate_import_json(images_dir: Path, annotations_dir: Path, output_dir: Path) -> Path:
    """
    Create a LabelStudio import JSON that pre-populates OCR boxes
    as pre-annotations so annotators don't start from scratch.
    """
    tasks = []
    images = sorted(images_dir.glob("*.png")) + sorted(images_dir.glob("*.jpg"))

    for img_path in images:
        ann_path = annotations_dir / (img_path.stem + ".json")
        if not ann_path.exists():
            print(f"  ⚠  No skeleton for {img_path.name} — importing image only")
            tasks.append({"data": {"image": f"/data/local-files/?d={img_path}"}})
            continue

        with open(ann_path, encoding="utf-8") as f:
            skeleton = json.load(f)

        w = skeleton.get("image_width", 1000)
        h = skeleton.get("image_height", 1000)

        # Convert LayoutLMv3 boxes (0-1000) → LabelStudio % format
        pre_annotations = []
        for i, (word, box) in enumerate(zip(skeleton["words"], skeleton["boxes"])):
            x1, y1, x2, y2 = box
            # Convert 0-1000 → percentage
            pre_annotations.append({
                "id": f"word_{i}",
                "type": "rectanglelabels",
                "from_name": "label",
                "to_name": "image",
                "value": {
                    "x":      round(x1 / 10, 2),   # 0-1000 → 0-100%
                    "y":      round(y1 / 10, 2),
                    "width":  round((x2 - x1) / 10, 2),
                    "height": round((y2 - y1) / 10, 2),
                    "rotation": 0,
                    "rectanglelabels": [],    # empty — annotator fills this
                    "_text": word,            # shown as tooltip
                },
            })

        tasks.append({
            "data": {"image": f"/data/local-files/?d={img_path}"},
            "annotations": [],
            "predictions": [{"result": pre_annotations}],
        })

    import_path = output_dir / "labelstudio_import.json"
    with open(import_path, "w", encoding="utf-8") as f:
        json.dump(tasks, f, ensure_ascii=False, indent=2)

    print(f"  ✓ Import file written: {import_path} ({len(tasks)} tasks)")
    return import_path


def print_manual_setup_instructions(import_path: Path, config_path: Path, port: int):
    """Print step-by-step browser instructions for users who can't use the API."""
    print(f"""
  ┌─────────────────────────────────────────────────────┐
  │  LabelStudio Manual Setup (takes ~3 minutes)        │
  └─────────────────────────────────────────────────────┘

  1. Open your browser: http://localhost:{port}
  2. Create a free account (local — no data leaves your machine)
  3. Click "Create Project" → name it "UP NGO Certificates"
  4. Under "Labeling Setup":
       → Choose "Computer Vision" → "Object Detection with Bounding Boxes"
       → Click "Code" tab and PASTE the contents of:
         {config_path}
  5. Under "Data Import":
       → Click "Import" → Upload file:
         {import_path}
  6. Start annotating! See the colour guide above.

  ──────────────────────────────────────────────────────
  AFTER ANNOTATION:
  Export: Project → Export → "JSON-MIN" format
  Save as: data/labelstudio_export.json

  Then run:
  python -m scripts.data_pipeline.step4_convert_annotations \\
      --export data/labelstudio_export.json \\
      --images data/processed \\
      --out data/annotations
  ──────────────────────────────────────────────────────
""")


def main():
    parser = argparse.ArgumentParser(
        description="Step 3: Set up LabelStudio for annotation"
    )
    parser.add_argument("--images",      default="data/processed",   help="Processed images")
    parser.add_argument("--annotations", default="data/annotations", help="OCR skeleton JSONs")
    parser.add_argument("--output",      default="data",             help="Where to write config files")
    parser.add_argument("--port",        default=8080, type=int,     help="LabelStudio port")
    parser.add_argument("--no-install",  action="store_true",        help="Skip installation check")
    args = parser.parse_args()

    print(ANNOTATION_GUIDE)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Install LabelStudio ───────────────────────────────
    if not args.no_install:
        if not check_labelstudio_installed():
            install_labelstudio()
        else:
            print("  ✓ LabelStudio already installed")

    # ── Generate project files ────────────────────────────
    config_path = create_project_config(output_dir)
    import_path = generate_import_json(
        Path(args.images),
        Path(args.annotations),
        output_dir,
    )

    # ── Print setup instructions ──────────────────────────
    print_manual_setup_instructions(import_path, config_path, args.port)

    # ── Launch LabelStudio ────────────────────────────────
    print(f"  Launching LabelStudio on port {args.port}...")
    print(f"  (Press Ctrl+C to stop)\n")

    env = os.environ.copy()
    env["LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED"] = "true"
    env["LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT"] = str(Path(args.images).resolve().parent)

    try:
        time.sleep(2)
        webbrowser.open(f"http://localhost:{args.port}")
        subprocess.run(
            ["label-studio", "start", "--port", str(args.port)],
            env=env,
        )
    except KeyboardInterrupt:
        print("\n  LabelStudio stopped.")
    except FileNotFoundError:
        print("  Could not launch LabelStudio automatically.")
        print(f"  Run manually: label-studio start --port {args.port}")


if __name__ == "__main__":
    main()