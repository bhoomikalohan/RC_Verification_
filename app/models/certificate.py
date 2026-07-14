"""
SQLAlchemy ORM models — PostgreSQL schema
Stores certificates, OCR results, verifications, extractions, and audit logs.
"""
from sqlalchemy import (
    Column, String, Float, Boolean, DateTime, JSON, Integer,
    Text, ForeignKey, Enum as SAEnum
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
import uuid
import enum

from app.db.session import Base


class VerificationStatus(str, enum.Enum):
    valid = "valid"
    invalid = "invalid"
    unclear = "unclear"
    pending = "pending"


class Certificate(Base):
    """
    Central record for each uploaded certificate document.
    All downstream records (OCR, verification, extraction) hang off this.
    """
    __tablename__ = "certificates"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, index=True)
    user_id = Column(String(128), nullable=True, index=True)
    original_filename = Column(String(512), nullable=False)
    file_path = Column(String(1024), nullable=False)
    file_hash = Column(String(64), nullable=False, unique=True,
                       comment="SHA-256 of the file — used for duplicate detection")
    file_size_bytes = Column(Integer, nullable=False)
    mime_type = Column(String(128), nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    # Relationships
    ocr_result = relationship("OCRResult", back_populates="certificate", uselist=False, cascade="all, delete-orphan")
    verification = relationship("Verification", back_populates="certificate", uselist=False, cascade="all, delete-orphan")
    extraction = relationship("Extraction", back_populates="certificate", uselist=False, cascade="all, delete-orphan")
    audit_logs = relationship("AuditLog", back_populates="certificate", cascade="all, delete-orphan")


class OCRResult(Base):
    """
    Raw and cleaned OCR output for a certificate.
    Multiple OCR engines are run; results fused here.
    """
    __tablename__ = "ocr_results"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    certificate_id = Column(UUID(as_uuid=True), ForeignKey("certificates.id", ondelete="CASCADE"), unique=True)

    raw_text_tesseract = Column(Text, nullable=True)
    raw_text_paddle = Column(Text, nullable=True)
    raw_text_easy = Column(Text, nullable=True)
    raw_text_trocr = Column(Text, nullable=True)    # handwritten regions
    fused_text = Column(Text, nullable=True)         # consensus-merged output

    detected_languages = Column(JSON, default=list)  # ["Hindi", "English"]
    word_boxes = Column(JSON, default=list)          # [{text, x, y, w, h, confidence}]
    preprocessing_steps = Column(JSON, default=list) # audit of image ops applied
    ocr_confidence = Column(Float, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    certificate = relationship("Certificate", back_populates="ocr_result")


class Verification(Base):
    """
    Phase 1 output — is this a genuine UP NGO Registration Certificate?
    """
    __tablename__ = "verifications"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    certificate_id = Column(UUID(as_uuid=True), ForeignKey("certificates.id", ondelete="CASCADE"), unique=True)

    status = Column(SAEnum(VerificationStatus), default=VerificationStatus.pending, index=True)
    confidence_score = Column(Float, nullable=True)
    document_type = Column(String(256), nullable=True)

    # Individual marker scores
    header_score = Column(Float, nullable=True)
    seal_score = Column(Float, nullable=True)
    layout_score = Column(Float, nullable=True)
    reg_number_score = Column(Float, nullable=True)
    signature_score = Column(Float, nullable=True)

    verification_reasons = Column(JSON, default=list)  # human-readable reasons list
    model_version = Column(String(64), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    certificate = relationship("Certificate", back_populates="verification")


class Extraction(Base):
    """
    Phase 2 output — 23 structured fields extracted from a verified certificate.
    confidence_scores is a dict keyed by field name.
    """
    __tablename__ = "extractions"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    certificate_id = Column(UUID(as_uuid=True), ForeignKey("certificates.id", ondelete="CASCADE"), unique=True)

    # Core NGO fields
    ngo_name = Column(String(512), nullable=True)
    registration_number = Column(String(128), nullable=True, index=True)
    registration_date = Column(String(32), nullable=True)
    validity_date = Column(String(32), nullable=True)
    address = Column(Text, nullable=True)
    district = Column(String(128), nullable=True)
    state = Column(String(128), default="Uttar Pradesh")
    pin_code = Column(String(10), nullable=True)

    # Officials
    founder_name = Column(String(256), nullable=True)
    president_name = Column(String(256), nullable=True)
    secretary_name = Column(String(256), nullable=True)
    treasurer_name = Column(String(256), nullable=True)

    # Legal
    organization_type = Column(String(256), nullable=True)
    act_name = Column(String(512), nullable=True)
    certificate_number = Column(String(128), nullable=True)
    registrar_office = Column(String(512), nullable=True)

    # Contact
    mobile_number = Column(String(20), nullable=True)
    email = Column(String(256), nullable=True)
    pan_number = Column(String(20), nullable=True)
    aadhaar_number = Column(String(20), nullable=True)  # masked/partial only

    # Document metadata
    stamp_present = Column(Boolean, nullable=True)
    signature_present = Column(Boolean, nullable=True)
    language_detected = Column(JSON, default=list)

    # Quality
    confidence_scores = Column(JSON, default=dict)   # {field_name: 0.0–1.0}
    low_confidence_fields = Column(JSON, default=list)
    human_reviewed = Column(Boolean, default=False)
    reviewed_by = Column(String(128), nullable=True)
    reviewed_at = Column(DateTime(timezone=True), nullable=True)

    model_version = Column(String(64), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    certificate = relationship("Certificate", back_populates="extraction")


class AuditLog(Base):
    """
    Immutable append-only trail — every action taken on a certificate is recorded.
    """
    __tablename__ = "audit_logs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    certificate_id = Column(UUID(as_uuid=True), ForeignKey("certificates.id", ondelete="CASCADE"), index=True)

    action = Column(String(128), nullable=False)   # e.g. "upload", "ocr", "verify", "extract", "human_review"
    actor = Column(String(128), nullable=True)      # user_id or "system"
    details = Column(JSON, default=dict)
    ip_address = Column(String(64), nullable=True)
    user_agent = Column(String(512), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    certificate = relationship("Certificate", back_populates="audit_logs")