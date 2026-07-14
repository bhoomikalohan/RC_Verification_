"""
extract.py — API router for extraction-only endpoints.

The main extraction GET/POST logic lives in verify.py (they share a router).
This module exists so main.py can import a dedicated `extract` router,
keeping the OpenAPI tag grouping clean.

We re-use the same router object — FastAPI allows multiple includes
under different tag labels.
"""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.db.session import get_db
from app.models.certificate import Extraction, Certificate

router = APIRouter()


@router.get(
    "/extractions",
    summary="List all extractions (paginated)",
    tags=["Extraction"],
)
async def list_extractions(
    skip: int = 0,
    limit: int = 20,
    district: str | None = None,
    human_reviewed: bool | None = None,
    db: AsyncSession = Depends(get_db),
):
    """
    Returns a paginated list of all extraction records.
    Optionally filter by district or human_reviewed status.
    Useful for admin dashboards and bulk export.
    """
    query = select(Extraction)
    if district:
        query = query.where(Extraction.district.ilike(f"%{district}%"))
    if human_reviewed is not None:
        query = query.where(Extraction.human_reviewed == human_reviewed)

    query = query.offset(skip).limit(limit)
    result = await db.execute(query)
    records = result.scalars().all()

    return {
        "total": len(records),
        "skip": skip,
        "limit": limit,
        "items": [
            {
                "certificate_id": str(r.certificate_id),
                "ngo_name": r.ngo_name,
                "registration_number": r.registration_number,
                "district": r.district,
                "human_reviewed": r.human_reviewed,
                "low_confidence_fields": r.low_confidence_fields,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in records
        ],
    }


@router.get(
    "/extractions/export",
    summary="Export all verified extractions as JSON",
    tags=["Extraction"],
)
async def export_extractions(
    verified_only: bool = True,
    db: AsyncSession = Depends(get_db),
):
    """
    Bulk export of all extraction records for downstream use
    (e.g. populating a government NGO database, audit reports).
    """
    query = select(Extraction)
    if verified_only:
        # Join to verifications and filter valid only
        from app.models.certificate import Verification
        query = (
            select(Extraction)
            .join(Verification, Verification.certificate_id == Extraction.certificate_id)
            .where(Verification.status == "valid")
        )

    result = await db.execute(query)
    records = result.scalars().all()

    export = []
    for r in records:
        export.append({
            "certificate_id": str(r.certificate_id),
            "ngo_name": r.ngo_name,
            "registration_number": r.registration_number,
            "registration_date": r.registration_date,
            "validity_date": r.validity_date,
            "address": r.address,
            "district": r.district,
            "state": r.state,
            "pin_code": r.pin_code,
            "founder_name": r.founder_name,
            "president_name": r.president_name,
            "secretary_name": r.secretary_name,
            "treasurer_name": r.treasurer_name,
            "organization_type": r.organization_type,
            "act_name": r.act_name,
            "certificate_number": r.certificate_number,
            "registrar_office": r.registrar_office,
            "mobile_number": r.mobile_number,
            "email": r.email,
            "pan_number": r.pan_number,
            "stamp_present": r.stamp_present,
            "signature_present": r.signature_present,
            "language_detected": r.language_detected,
            "human_reviewed": r.human_reviewed,
            "confidence_scores": r.confidence_scores,
        })

    return {"count": len(export), "records": export}