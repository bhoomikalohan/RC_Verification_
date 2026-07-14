# Training Guide — 100 Mobile Phone Certificate Photos

Complete walkthrough for training the UP NGO Certificate extraction model
on your 100 real certificates.

---

## Overview

```
Your 100 JPGs
     │
     ▼
Step 1 — Ingest        Fix rotation, deskew, enhance contrast
     │                 Output: data/processed/  (100 PNGs)
     ▼
Step 2 — OCR           Tesseract extracts words + boxes automatically
     │                 Output: data/annotations/  (100 JSON skeletons)
     ▼
Step 3 — Annotate      YOU draw boxes in LabelStudio (~6-8 hours total)
     │                 Output: data/labelstudio_export.json
     ▼
Step 4 — Convert       LabelStudio export → LayoutLMv3 IOB2 format
     │                 Output: data/annotations/  (updated JSONs)
     ▼
Step 5 — Split         80/10/10 split + 5× augmentation
     │                 Output: data/splits/  (train: ~400, val: 10, test: 10)
     ▼
Train — Fine-tune      LayoutLMv3 on your data
                       Output: models/layoutlmv3_ngo/
```

---

## Prerequisites

### Install Python dependencies

```bash
cd up_ngo_system/backend
pip install -r requirements.txt --break-system-packages
```

### Install Tesseract with Hindi language pack

**Ubuntu / Debian (recommended):**
```bash
sudo apt update
sudo apt install -y tesseract-ocr tesseract-ocr-hin tesseract-ocr-eng
tesseract --version   # should show 4.x or 5.x
```

**macOS (Homebrew):**
```bash
brew install tesseract
brew install tesseract-lang   # installs all language packs including Hindi
```

**Windows:**
1. Download installer from: https://github.com/UB-Mannheim/tesseract/wiki
2. Select "Hindi" language during installation
3. Add Tesseract to PATH

**Verify Hindi is installed:**
```bash
tesseract --list-langs | grep hin
# Should output: hin
```

### LabelStudio (installed automatically by Step 3)
```bash
pip install label-studio==1.12.0
```

---

## Step-by-step

### Before you start — copy your images

```
up_ngo_system/
└── data/
    └── raw/          ← PUT ALL 100 JPGS/PNGS HERE
```

Images can be named anything: `cert_001.jpg`, `IMG_20240115.jpg`, etc.

---

### Option A — Run everything at once (recommended)

```bash
cd up_ngo_system
python scripts/run_pipeline.py --input data/raw
```

The script will:
- Auto-run Steps 1 and 2
- Launch LabelStudio and PAUSE for you to annotate
- After you annotate and export, resume with:

```bash
python scripts/run_pipeline.py --from-step 4
```

---

### Option B — Run each step manually

#### Step 1 — Ingest and normalise images
```bash
python -m scripts.data_pipeline.step1_ingest \
    --input  data/raw \
    --output data/processed
```

Check `data/quality_report.json` — every image should show `"status": "ok"`.

---

#### Step 2 — Generate OCR skeletons
```bash
python -m scripts.data_pipeline.step2_ocr_skeletons \
    --input  data/processed \
    --output data/annotations
```

This creates one JSON per certificate. Open any of them — you'll see:
```json
{
  "words":  ["Registration", "Certificate", "उत्तर", "प्रदेश", ...],
  "boxes":  [[10, 5, 120, 20], ...],
  "labels": ["O", "O", "O", "O", ...]
}
```

All labels start as "O". Your job is to change them to the right field labels.

---

#### Step 3 — Set up LabelStudio and annotate
```bash
python -m scripts.data_pipeline.step3_labelstudio_setup \
    --images      data/processed \
    --annotations data/annotations \
    --port        8080
```

LabelStudio will open at http://localhost:8080.

**Annotation workflow (per certificate, ~3-5 minutes each):**

1. The certificate image is shown on the left
2. Select a label colour from the right panel (e.g. blue = NGO_NAME)
3. Draw a tight rectangle around the field VALUE (not the label text)
4. For multi-line fields (address), draw one large box around all lines
5. Click Submit → move to next certificate

**Colour guide:**

| Colour | Label | What to select |
|--------|-------|----------------|
| 🔵 Blue | NGO_NAME | Full society name |
| 🟣 Purple | REG_NO | Registration number |
| 🔵 Cyan | REG_DATE | Date of registration |
| 🟢 Green | ADDRESS | Full address block |
| 🟢 L.Green | DISTRICT | District name only |
| 🟢 Mint | PIN_CODE | 6-digit PIN |
| 🟡 Amber | FOUNDER | Founder name |
| 🟡 Yellow | PRESIDENT | President name |
| 🟡 L.Yellow | SECRETARY | Secretary name |
| 🟡 Cream | TREASURER | Treasurer name |
| 🔴 Red | ORG_TYPE | Society / Trust |
| 🔴 L.Red | ACT_NAME | Act name |
| 🔴 Pink | CERT_NO | Certificate number |
| 🔴 D.Red | REGISTRAR_OFFICE | Registrar office |
| 🩷 Pink | MOBILE | Mobile number |
| 🩷 Rose | EMAIL | Email address |
| 🟣 Violet | PAN | PAN number |
| 🟣 Lavender | AADHAAR | Aadhaar (partial ok) |

**Rules:**
- Annotate the VALUE only, not the label (e.g. box around "Jan Kalyan Sewa Samiti", not "Name:")
- If a field is absent in a certificate, skip it — don't force a box
- Hindi and English — annotate identically

**When done:**
```
Project → Export → JSON-MIN
Save as: data/labelstudio_export.json
```

---

#### Step 4 — Convert LabelStudio export
```bash
python -m scripts.data_pipeline.step4_convert_annotations \
    --export    data/labelstudio_export.json \
    --skeletons data/annotations \
    --out       data/annotations
```

This will print a field coverage report. You want most fields above 50%.
Fields below 30% may not train well — consider annotating more examples.

---

#### Step 5 — Split and augment
```bash
python -m scripts.data_pipeline.step5_split_and_augment \
    --annotations data/annotations \
    --images      data/processed \
    --out-dir     data/splits
```

Output:
```
data/splits/
├── train/
│   ├── images/        (~400 PNGs incl. augmented)
│   └── annotations/   (~400 JSONs)
├── val/
│   ├── images/        (10 originals)
│   └── annotations/   (10 JSONs)
├── test/
│   ├── images/        (10 originals)
│   └── annotations/   (10 JSONs)
└── manifest.json
```

---

### Train the model

#### With GPU (recommended)
```bash
python -m ml.training.train_layoutlm \
    --train-dir  data/splits/train \
    --val-dir    data/splits/val \
    --output-dir models/layoutlmv3_ngo \
    --epochs     25 \
    --batch-size 4
```

Expected time:
- NVIDIA T4 (16 GB): ~6 hours
- NVIDIA A100 (40 GB): ~2 hours

#### Google Colab (free GPU)
Upload `data/splits/` to Google Drive, then:
```python
# In Colab
!git clone https://github.com/yourorg/up-ngo-cert-system
%cd up-ngo-cert-system
!pip install -r backend/requirements.txt
from google.colab import drive
drive.mount('/content/drive')
!python -m ml.training.train_layoutlm \
    --train-dir /content/drive/MyDrive/up_ngo/splits/train \
    --val-dir   /content/drive/MyDrive/up_ngo/splits/val \
    --output-dir /content/drive/MyDrive/up_ngo/model
```

#### Smoke test (CPU, no GPU, just verify setup works)
```bash
python -m ml.training.train_layoutlm --smoke-test
# Runs 5 steps only, takes ~2 minutes on CPU
```

---

### After training — plug model into the system

Edit `backend/app/core/config.py`:
```python
LAYOUTLM_MODEL: str = "models/layoutlmv3_ngo"   # ← point to your trained model
```

Or in `.env`:
```
LAYOUTLM_MODEL=models/layoutlmv3_ngo
```

---

## Expected accuracy with 100 samples

| Field | Expected F1 | Notes |
|-------|-------------|-------|
| REG_NO | 0.90–0.96 | Very consistent format |
| NGO_NAME | 0.80–0.88 | Varies — Hindi/English both |
| PIN_CODE | 0.92–0.97 | Always 6 digits |
| MOBILE | 0.90–0.96 | Always 10 digits |
| PAN | 0.92–0.97 | Fixed pattern |
| ADDRESS | 0.65–0.78 | Multi-line — hardest |
| REGISTRAR_OFFICE | 0.70–0.82 | Varies by issuing office |
| AADHAAR | 0.85–0.92 | If present |

Overall micro-F1 target: **0.80+** with 100 samples.
With 200+ samples: **0.88+**.

---

## Improving accuracy later

1. **More data** — every 50 additional certificates improves results noticeably
2. **Fix low-coverage fields** — annotate more examples of rare fields
3. **Hard negatives** — add 10-20 invalid/unrelated documents to training
4. **Retrain monthly** — as you process real certificates, add verified ones back to training data

---

## Check pipeline status anytime

```bash
python scripts/run_pipeline.py --status
```