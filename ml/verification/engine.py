"""
ml/verification/engine.py  — defensive dict handling
"""
import re, cv2, numpy as np
from dataclasses import dataclass, field
import logging

logger = logging.getLogger(__name__)


@dataclass
class VerificationResult:
    is_valid_document:    bool
    confidence_score:     float
    document_type:        str
    verification_reasons: list
    status:               str
    marker_scores:        dict = field(default_factory=dict)
    failed_gates:         list = field(default_factory=list)


class HeaderMarker:
    KEYWORDS = [
        (r"registrar\s+firms?\s+societies?\s+and\s+chits?",     0.35, "en"),
        (r"society\s+registration\s+act",                       0.30, "en"),
        (r"पंजीकरण\s+प्रमाण[\s-]*पत्र",                        0.35, "hi"),
        (r"रजिस्ट्रार\s+फर्म",                                  0.30, "hi"),
        (r"नवीनीकरण\s+(?:का\s+)?प्रमाण[\s-]*पत्र",            0.30, "hi"),
        (r"नवीकरण\s+संख्या",                                    0.25, "hi"),
        (r"रजिस्ट्रीकरण\s+प्रमाण",                             0.28, "hi"),
        (r"registration\s+certificate",                          0.18, "en"),
        (r"government\s+of\s+uttar\s+pradesh",                  0.18, "en"),
        (r"uttar\s+pradesh",                                     0.10, "en"),
        (r"उत्तर\s+प्रदेश",                                     0.10, "hi"),
        (r"प्रमाणित\s+किया\s+जाता\s+है",                       0.15, "hi"),
        (r"एतद्द्वारा\s+प्रमाणित",                             0.18, "hi"),
        (r"समिति|संस्था|संस्थान|सोसाइटी",                      0.08, "hi"),
        (r"\bngo\b",                                             0.05, "en"),
    ]
    GATE_MINIMUM = 0.20

    def score(self, text):
        tl = text.lower()
        total, reasons = 0.0, []
        for pat, w, lang in self.KEYWORDS:
            if re.search(pat, tl, re.IGNORECASE | re.UNICODE):
                total += w
                reasons.append(f"Keyword [{lang}]: '{pat}'")
        return min(total, 1.0), reasons


class SealDetector:
    def score(self, image_path):
        try:
            img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if img is None: return 0.0, []
            blurred = cv2.GaussianBlur(img, (9,9), 2)
            circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT,
                dp=1.2, minDist=80, param1=60, param2=35, minRadius=40, maxRadius=200)
            if circles is not None:
                n = len(circles[0])
                return min(n * 0.20, 0.60), [f"Circular seal detected ({n})"]
            return 0.0, []
        except Exception as e:
            logger.warning(f"Seal: {e}"); return 0.0, []


class LayoutMarker:
    LABEL_PATTERNS = [
        r"(?:name|नाम)\s*[:/।]\s*\S",
        r"(?:address|पता)\s*[:/।]\s*\S",
        r"(?:registration|पंजीकरण)\s*(?:no|number|नं)\s*[:/।]\s*\S",
        r"(?:date|दिनांक)\s*[:/।]\s*\d",
        r"(?:district|जिला)\s*[:/।]\s*\S",
        r"(?:valid|वैधता|validity)\s*[:/।]",
        r"(?:secretary|सचिव|president|अध्यक्ष)\s*[:/।]",
    ]

    def score(self, text, word_boxes):
        score, reasons = 0.0, []
        matches = sum(1 for p in self.LABEL_PATTERNS
                      if re.search(p, text, re.IGNORECASE | re.UNICODE))
        if matches >= 3:
            score += min(matches * 0.10, 0.40)
            reasons.append(f"Label-value pairs found ({matches})")
        elif matches >= 1:
            score += matches * 0.08

        # Safely extract y coordinate — handles both dict formats
        if word_boxes:
            ys = []
            for b in word_boxes:
                if isinstance(b, dict):
                    # Format 1: {"y": int, ...}
                    if "y" in b:
                        ys.append(b["y"])
                    # Format 2: {"box": [x1,y1,x2,y2], ...}
                    elif "box" in b and len(b["box"]) >= 2:
                        ys.append(b["box"][1])
                elif isinstance(b, (list, tuple)) and len(b) >= 2:
                    ys.append(b[1])

            if ys:
                max_y = max(ys) or 1
                bottom = [y for y in ys if y > max_y * 0.75]
                if len(bottom) >= 3:
                    score += 0.20
                    reasons.append("Text in footer/signature region")

        gov_cues = [
            (r"\bno\b\.?\s*\d", "Serial number"),
            (r"seal\s+of|मुहर", "Seal reference"),
            (r"issued\s+by|जारी", "Issued-by"),
            (r"certified\s+that|प्रमाणित", "Certification phrase"),
        ]
        for pat, label in gov_cues:
            if re.search(pat, text, re.IGNORECASE | re.UNICODE):
                score += 0.08
                reasons.append(f"Gov cue: {label}")

        return min(score, 1.0), reasons


class RegistrationNumberMarker:
    PATTERNS = [
        (r"\bREG/UP/\d{3,8}\b",                                              0.95),
        (r"(?:नवीकरण|नवीनीकरण)\s*संख्या\s*[\w/\-]{3,20}",                 0.90),
        (r"(?:पंजीकरण\s*संख्या|registration\s*no)\s*[:/।]?\s*[\w/\-]{4,}", 0.88),
        (r"(?:रजिस्ट्री?करण\s+प्रमाण[\s-]*पत्र\s+संख्या)\s*[\w/\-]{3,}",  0.88),
        (r"\b\d{3,6}[-/]\d{4}[-/]\d{4}\b",                                  0.82),
        (r"(?:reg|registration)\s*\.?\s*no\s*\.?\s*[:/]?\s*[\w/\-]+",       0.75),
    ]

    def score(self, text):
        score, reasons = 0.0, []
        for pat, w in self.PATTERNS:
            if re.search(pat, text, re.IGNORECASE | re.UNICODE):
                score = max(score, w)
                reasons.append(f"Reg number pattern: {pat[:40]}")
        return score, reasons


class SignatureDetector:
    def score(self, image_path):
        try:
            img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if img is None: return 0.0, []
            h, w = img.shape
            bottom = img[int(h * 0.75):, :]
            _, binary = cv2.threshold(bottom, 0, 255,
                                      cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            sigs = [c for c in contours
                    if 500 < cv2.contourArea(c) < 30000
                    and 1.5 < cv2.boundingRect(c)[2] / max(cv2.boundingRect(c)[3], 1) < 10]
            if sigs:
                return 0.80, [f"Signature region ({len(sigs)})"]
            return 0.0, []
        except Exception as e:
            logger.warning(f"Sig: {e}"); return 0.0, []


class OCRQualityMarker:
    def score(self, text, ocr_confidence):
        meaningful = [w for w in text.split()
                      if re.search(r'[a-zA-Z\u0900-\u097F]{2,}', w)]
        if len(meaningful) < 15:
            return 0.0, [f"Too few words ({len(meaningful)})"]
        if ocr_confidence < 0.25:
            return 0.10, ["Very low OCR confidence"]
        return min(ocr_confidence, 0.80), [f"OCR ok (words={len(meaningful)})"]


class VerificationEngine:
    WEIGHTS = {
        "header":      0.35,
        "seal":        0.15,
        "layout":      0.18,
        "reg_number":  0.22,
        "signature":   0.05,
        "ocr_quality": 0.05,
    }
    GATE_KEYWORD_MIN  = 0.20
    GATE_BREADTH_MIN  = 3
    GATE_WEIGHTED_MIN = 0.72
    UNCLEAR_THRESHOLD = 0.40

    def __init__(self):
        self.header   = HeaderMarker()
        self.seal     = SealDetector()
        self.layout   = LayoutMarker()
        self.reg_num  = RegistrationNumberMarker()
        self.sig      = SignatureDetector()
        self.ocr_qual = OCRQualityMarker()

    def verify(self, ocr_text, word_boxes, image_path, ocr_confidence):
        reasons, scores = [], {}

        h_s,   h_r   = self.header.score(ocr_text)
        s_s,   s_r   = self.seal.score(image_path)
        l_s,   l_r   = self.layout.score(ocr_text, word_boxes)
        r_s,   r_r   = self.reg_num.score(ocr_text)
        sig_s, sig_r = self.sig.score(image_path)
        q_s,   q_r   = self.ocr_qual.score(ocr_text, ocr_confidence)

        scores = {
            "header":      round(h_s,   4),
            "seal":        round(s_s,   4),
            "layout":      round(l_s,   4),
            "reg_number":  round(r_s,   4),
            "signature":   round(sig_s, 4),
            "ocr_quality": round(q_s,   4),
        }
        for rs in [h_r, s_r, l_r, r_r, sig_r, q_r]:
            reasons.extend(rs)

        weighted       = sum(self.WEIGHTS[k] * scores[k] for k in self.WEIGHTS)
        active_markers = sum(1 for v in scores.values() if v > 0.10)

        failed_gates = []
        if h_s < self.GATE_KEYWORD_MIN:
            failed_gates.append(
                f"No certificate keywords found (score={h_s:.2f}, min={self.GATE_KEYWORD_MIN})")
        if active_markers < self.GATE_BREADTH_MIN:
            failed_gates.append(
                f"Only {active_markers} markers triggered (min={self.GATE_BREADTH_MIN})")
        if weighted < self.GATE_WEIGHTED_MIN:
            failed_gates.append(
                f"Overall score too low ({weighted:.2f}, min={self.GATE_WEIGHTED_MIN})")

        if not failed_gates:
            status, is_valid = "valid", True
            doc_type = "UP NGO Registration Certificate"
        elif len(failed_gates) == 1 and weighted >= self.UNCLEAR_THRESHOLD:
            status, is_valid = "unclear", False
            doc_type = "Possibly UP NGO Certificate (manual review required)"
        else:
            status, is_valid = "invalid", False
            doc_type = "Not a UP NGO Certificate"

        logger.info(f"Verify: {status} score={weighted:.3f} keyword={h_s:.2f} "
                    f"markers={active_markers} gates_failed={len(failed_gates)}")

        return VerificationResult(
            is_valid_document=is_valid,
            confidence_score=round(weighted, 4),
            document_type=doc_type,
            verification_reasons=reasons,
            status=status,
            marker_scores=scores,
            failed_gates=failed_gates,
        )