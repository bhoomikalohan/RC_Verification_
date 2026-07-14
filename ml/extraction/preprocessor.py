"""
ml/extraction/preprocessor.py  v3
===================================
Added: strips numeric/noise prefixes that OCR attaches to NGO names
e.g. "इल संख्या. १-१०७०६० तराई खादी..." → "तराई खादी..."
"""
import re


def fix_ocr_digits(text: str) -> str:
    """Fix i/l/O misread as digits inside date and number patterns."""
    def fix_date(m):
        s = m.group(0)
        s = re.sub(r'(?<![a-zA-Z\u0900-\u097F])[iIlL](?![a-zA-Z\u0900-\u097F])', '1', s)
        s = re.sub(r'(?<![a-zA-Z\u0900-\u097F])[oO](?![a-zA-Z\u0900-\u097F])', '0', s)
        return s

    text = re.sub(
        r'[iIlLoO0-9]{1,2}[/\-\.][iIlLoO0-9]{1,2}[/\-\.][iIlLoO0-9]{2,4}',
        fix_date, text
    )
    def fix_reg(m):
        s = m.group(0)
        s = re.sub(r'(?<![a-zA-Z\u0900-\u097F])[iIlL](?=\d)', '1', s)
        s = re.sub(r'(?<=\d)[iIlL](?![a-zA-Z\u0900-\u097F])', '1', s)
        return s
    text = re.sub(r'\d[\w/\-]{3,20}', fix_reg, text)
    return text


def clean_ocr_text(raw: str) -> str:
    text = raw
    text = fix_ocr_digits(text)
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]', ' ', text)
    text = re.sub(r'[^\w\s\u0900-\u097F\u0966-\u096F।॥,./\-:@()\[\]|%]', ' ', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)

    clean_lines = []
    for line in text.split('\n'):
        s = line.strip()
        if not s:
            clean_lines.append('')
            continue
        alpha = len(re.findall(r'[a-zA-Z\u0900-\u097F0-9]', s))
        if alpha / max(len(s), 1) > 0.25:
            clean_lines.append(s)
    return '\n'.join(clean_lines).strip()


def trim_preamble(name: str) -> str:
    """
    Remove preamble phrases AND file number noise before the actual NGO name.

    Examples of what gets stripped:
      "एतद्द्वारा प्रमाणित किया जाता है कि तराई..." → "तराई..."
      "इल संख्या. १-१०७०६० तराई खादी..."            → "तराई खादी..."
      "फाइल संख्या -07060 oy तराई..."                → "तराई..."
    """
    # 1. Standard certification preambles
    preambles = [
        r"एतद्द्वारा\s+प्रमाणित\s+किया\s+जाता\s+है\s+कि\.?\s*",
        r"प्रमाणित\s+किया\s+जाता\s+है\s+कि\.?\s*",
        r"this\s+is\s+to\s+certify\s+that\.?\s*",
        r"certified\s+that\.?\s*",
        r"it\s+is\s+hereby\s+certified\s+that\.?\s*",
    ]
    for pat in preambles:
        name = re.sub(pat, '', name, flags=re.IGNORECASE | re.UNICODE).strip()

    # 2. File/serial number noise at the start
    # Patterns like: "इल संख्या. १-१०७०६०", "फाइल संख्या -07060", "UT. -07060"
    noise_prefixes = [
        r"^[a-zA-Z\s]{0,5}संख्या\.?\s*[\d\-\u0966-\u096F।]+\s*",
        r"^(?:इल|eil|e\s+aad)\s+",
        r"^(?:फाइल|file)\s+(?:संख्या|नं|no\.?)\s*[\w\-]+\s*",
        r"^[\W\d\u0966-\u096F\-\.]+\s+",   # leading numbers/punctuation
    ]
    for pat in noise_prefixes:
        name = re.sub(pat, '', name, flags=re.IGNORECASE | re.UNICODE).strip()

    return name.strip(".,;: ।_-")


def detect_certificate_type(text: str) -> str:
    if re.search(r'नवीनीकरण|नवीकरण|renewal', text, re.IGNORECASE):
        return "renewal"
    if re.search(r'पंजीकरण\s+प्रमाण|registration\s+certificate', text, re.IGNORECASE):
        return "original"
    return "unknown"