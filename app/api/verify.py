"""
backend/app/api/verify.py
"""
from fastapi import APIRouter, UploadFile, File, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
import shutil, os, uuid
from pathlib import Path

from app.db.session import get_db
from app.models.certificate import Certificate, Extraction
from ml.ocr.pipeline import run_ocr
from ml.extraction.engine import ExtractionEngine
from ml.verification.engine import VerificationEngine

router = APIRouter()


def pdf_to_image(pdf_path: str) -> str:
    try:
        from pdf2image import convert_from_path
        images = convert_from_path(pdf_path, first_page=1, last_page=1)
        out = str(Path(pdf_path).with_suffix(".png"))
        images[0].save(out, "PNG")
        return out
    except Exception as e:
        raise HTTPException(500, f"PDF conversion failed: {e}")


@router.post("/verify", tags=["Verification"])
async def verify_certificate(
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
):
    # ── Save file ─────────────────────────────────────
    file_id    = str(uuid.uuid4())
    upload_dir = "data/uploads"
    os.makedirs(upload_dir, exist_ok=True)
    file_path  = os.path.join(upload_dir, f"{file_id}_{file.filename}")

    with open(file_path, "wb") as buf:
        shutil.copyfileobj(file.file, buf)

    if file.filename.lower().endswith(".pdf"):
        file_path = pdf_to_image(file_path)

    # ── Save certificate record ───────────────────────
    cert = Certificate(
        original_filename=file.filename,
        file_path=file_path,
        file_hash=file_id,
        file_size_bytes=os.path.getsize(file_path),
        mime_type=file.content_type or "image/jpeg",
    )
    db.add(cert)
    await db.commit()
    await db.refresh(cert)

    # ── OCR ───────────────────────────────────────────
    try:
        words, boxes = run_ocr(file_path)
    except Exception as e:
        raise HTTPException(500, f"OCR failed: {e}")

    if not words:
        raise HTTPException(422, "OCR extracted zero words — check image quality")

    ocr_text = " ".join(words)
    print(f"[OCR] {len(words)} words | preview: {ocr_text[:150]}")

    # ── Build word_boxes in the format engine.py expects ─
    # VerificationEngine.LayoutMarker expects dicts with key "y"
    # ExtractionEngine expects dicts with keys "text" and "box"
    # We satisfy both with one format: {"text", "box", "y"}
    word_boxes = [
        {
            "text": w,
            "box":  b,          # [x1,y1,x2,y2] normalised 0-1000
            "y":    b[1],       # top-y for LayoutMarker
        }
        for w, b in zip(words, boxes)
    ]

    # ── Verification ──────────────────────────────────
    ver_engine = VerificationEngine()
    ver_result = ver_engine.verify(
        ocr_text=ocr_text,
        word_boxes=word_boxes,
        image_path=file_path,
        ocr_confidence=0.7,
    )
    print(f"[VERIFY] {ver_result.status} | score={ver_result.confidence_score:.2f}")

    if ver_result.status == "invalid":
        return {
            "message":        "Document rejected — not a UP NGO certificate",
            "certificate_id": str(cert.id),
            "is_valid":       False,
            "status":         "invalid",
            "confidence":     ver_result.confidence_score,
            "reasons":        ver_result.failed_gates,
            "ocr_words":      len(words),
            "extracted":      {},
        }

    # ── Extraction ────────────────────────────────────
    ext_engine = ExtractionEngine()
    result = ext_engine.extract(
        ocr_text=ocr_text,
        languages_detected=["Hindi", "English"],
        stamp_present=None,
        signature_present=None,
        image_path=file_path,
        word_boxes=word_boxes,
    )
    print(f"[EXTRACT] layers={result.extraction_layers_used}")
    print(f"[EXTRACT] ngo_name={result.ngo_name!r}")
    print(f"[EXTRACT] reg_no={result.registration_number!r}")
    print(f"[EXTRACT] district={result.district!r}")

    # ── Save extraction ───────────────────────────────
    extraction = Extraction(
        certificate_id=        cert.id,
        ngo_name=              result.ngo_name,
        registration_number=   result.registration_number,
        registration_date=     result.registration_date,
        validity_date=         result.validity_date,
        address=               result.address,
        district=              result.district,
        pin_code=              result.pin_code,
        founder_name=          result.founder_name,
        president_name=        result.president_name,
        secretary_name=        result.secretary_name,
        treasurer_name=        result.treasurer_name,
        organization_type=     result.organization_type,
        act_name=              result.act_name,
        certificate_number=    result.certificate_number,
        registrar_office=      result.registrar_office,
        mobile_number=         result.mobile_number,
        email=                 result.email,
        pan_number=            result.pan_number,
        aadhaar_number=        getattr(result, "aadhaar_number", None),
        stamp_present=         result.stamp_present,
        signature_present=     result.signature_present,
        language_detected=     result.language_detected,
        confidence_scores=     result.confidence_scores,
        low_confidence_fields= result.low_confidence_fields,
    )
    db.add(extraction)
    await db.commit()

    # ── Response ──────────────────────────────────────
    extracted = {k: v for k, v in {
        "NGO_NAME":   result.ngo_name,
        "REG_NO":     result.registration_number,
        "RENEWAL_NO": getattr(result, "renewal_number", None),
        "REG_DATE":   result.registration_date,
        "VALID_TILL": result.validity_date,
        "DISTRICT":   result.district,
        "STATE":      result.state,
        "PIN_CODE":   result.pin_code,
        "PRESIDENT":  result.president_name,
        "SECRETARY":  result.secretary_name,
        "TREASURER":  result.treasurer_name,
        "ORG_TYPE":   result.organization_type,
        "ACT_NAME":   result.act_name,
        "ADDRESS":    result.address,
        "MOBILE":     result.mobile_number,
        "EMAIL":      result.email,
        "PAN":        result.pan_number,
    }.items() if v is not None}

    return {
        "message":        "Processed successfully",
        "certificate_id": str(cert.id),
        "is_valid":       ver_result.status in ("valid", "unclear"),
        "status":         ver_result.status,
        "confidence":     ver_result.confidence_score,
        "ocr_words":      len(words),
        "layers_used":    result.extraction_layers_used,
        "low_confidence": result.low_confidence_fields,
        "extracted":      extracted,
    }