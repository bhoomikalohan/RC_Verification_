"""
File utilities
--------------
Helpers for safe file handling:
  - Magic-byte MIME validation (beyond Content-Type header — headers can be spoofed)
  - UUID-based safe path generation
  - PDF → image conversion helper
  - File size formatter
"""
import hashlib
import uuid
from pathlib import Path
from typing import Optional


# ── Magic byte signatures ─────────────────────────────────────────────────────

MAGIC_BYTES: dict[bytes, str] = {
    b"\xff\xd8\xff":           "image/jpeg",
    b"\x89PNG\r\n\x1a\n":     "image/png",
    b"RIFF":                   "image/webp",   # RIFF....WEBP
    b"%PDF":                   "application/pdf",
    b"\x47\x49\x46\x38":      "image/gif",    # GIF87a / GIF89a — blocked at API level
}

ALLOWED_MIME_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp",
    "application/pdf",
}


def detect_mime_type(data: bytes) -> Optional[str]:
    """
    Detect MIME type from magic bytes (first 8 bytes).
    Returns None if the file is not a recognised / allowed type.
    """
    header = data[:8]
    for magic, mime in MAGIC_BYTES.items():
        if header.startswith(magic):
            # Extra check for WebP: bytes 8-11 must be "WEBP"
            if mime == "image/webp" and data[8:12] != b"WEBP":
                continue
            return mime
    return None


def validate_file(data: bytes) -> tuple[bool, str]:
    """
    Returns (is_valid, reason).
    Validates magic bytes AND that the MIME is in the allow-list.
    """
    detected = detect_mime_type(data)
    if detected is None:
        return False, "Unrecognised file type — only JPEG, PNG, WebP, and PDF are accepted"
    if detected not in ALLOWED_MIME_TYPES:
        return False, f"File type '{detected}' is not allowed"
    return True, detected


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safe_upload_path(upload_dir: str, cert_id: uuid.UUID, original_filename: str) -> Path:
    """
    Build a filesystem path that is:
    - UUID-keyed (not derived from user-supplied filename)
    - Preserves original extension for MIME inference by downstream tools
    - Guaranteed to stay within upload_dir (no path traversal)
    """
    suffix = Path(original_filename).suffix.lower()
    # Whitelist extensions
    allowed_suffixes = {".jpg", ".jpeg", ".png", ".webp", ".pdf"}
    if suffix not in allowed_suffixes:
        suffix = ".bin"

    cert_dir = Path(upload_dir) / str(cert_id)
    cert_dir.mkdir(parents=True, exist_ok=True)
    return cert_dir / f"original{suffix}"


def format_file_size(size_bytes: int) -> str:
    """Human-readable file size string."""
    for unit in ["B", "KB", "MB", "GB"]:
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} TB"


def is_pdf(data: bytes) -> bool:
    return data[:4] == b"%PDF"


def convert_pdf_page_to_image(pdf_path: str, page_number: int = 0, dpi: int = 300) -> Optional[str]:
    """
    Convert a single PDF page to a temporary PNG file.
    Returns the path to the PNG or None on failure.
    """
    try:
        import tempfile
        from pdf2image import convert_from_path
        pages = convert_from_path(pdf_path, dpi=dpi, first_page=page_number + 1,
                                  last_page=page_number + 1)
        if not pages:
            return None
        tmp = tempfile.NamedTemporaryFile(suffix=f"_p{page_number}.png", delete=False)
        pages[0].save(tmp.name, "PNG")
        return tmp.name
    except Exception:
        return None


def count_pdf_pages(pdf_path: str) -> int:
    """Return the number of pages in a PDF without loading all pages into memory."""
    try:
        from pdf2image.pdf2image import pdfinfo_from_path
        info = pdfinfo_from_path(pdf_path)
        return info.get("Pages", 1)
    except Exception:
        return 1