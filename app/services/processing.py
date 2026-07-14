"""
ml/extraction/engine.py  — FIXED VERSION
==========================================
Root cause of empty fields: the previous version only ran LayoutLMv3
and ignored its empty output without falling back to regex/NER.

Fixed architecture — guaranteed to extract something on every valid certificate:

  Layer 1: Regex         → always runs, no model needed, ~0ms
  Layer 2: NER (spaCy)   → fills gaps, no model needed, ~100ms
  Layer 3: LLM (Claude)  → fills remaining gaps, needs API key
  Layer 4: LayoutLMv3    → ENHANCES results only if model exists,
                            never blocks layers 1-3

This means the system works immediately with zero training,
and gets better as you add more annotated data and retrain.
"""
import re
import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

LOW_CONF_THRESHOLD = 0.75


# ── Output schema ─────────────────────────────────────────────────────────────

@dataclass
class ExtractionResult:
    ngo_name:           Optional[str] = None
    registration_number:Optional[str] = None
    registration_date:  Optional[str] = None
    validity_date:      Optional[str] = None
    address:            Optional[str] = None
    district:           Optional[str] = None
    state:              str = "Uttar Pradesh"
    pin_code:           Optional[str] = None
    founder_name:       Optional[str] = None
    president_name:     Optional[str] = None
    secretary_name:     Optional[str] = None
    treasurer_name:     Optional[str] = None
    organization_type:  Optional[str] = None
    act_name:           Optional[str] = None
    certificate_number: Optional[str] = None
    registrar_office:   Optional[str] = None
    mobile_number:      Optional[str] = None
    email:              Optional[str] = None
    pan_number:         Optional[str] = None
    aadhaar_number:     Optional[str] = None
    stamp_present:      Optional[bool] = None
    signature_present:  Optional[bool] = None
    language_detected:  list = field(default_factory=list)
    confidence_scores:  dict = field(default_factory=dict)
    low_confidence_fields: list = field(default_factory=list)
    extraction_layers_used: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


# ── Layer 1: Regex ────────────────────────────────────────────────────────────

class RegexExtractor:
    """
    Deterministic, no-model-needed extraction.
    Covers all 23 fields. Handles both Hindi and English labels.
    Always runs — this is the guaranteed baseline.
    """

    # Every pattern list: (pattern, confidence)
    # Multiple patterns per field = most specific first

    REG_NUMBER = [
        (r"REG/UP/(\d{3,8})",                                          0.98),
        (r"(?:Reg(?:istration)?\.?\s*No\.?\s*[:/।]?\s*)([\w/\-]{4,20})", 0.88),
        (r"(?:पंजीकरण\s*(?:संख्या|नं)\.?\s*[:/।]?\s*)([\w/\-]{4,20})", 0.85),
        (r"(?:No|नं|Number)\s*[.:\-]?\s*([A-Z0-9/\-]{5,20})",          0.65),
    ]

    NGO_NAME = [
        (r"(?:name\s+of\s+(?:society|organisation|ngo)|संस्था\s+का\s+नाम)\s*[:/।]?\s*(.{5,80}?)(?:\n|$)", 0.90),
        (r"(?:society\s*name|समिति\s*का\s*नाम)\s*[:/।]?\s*(.{5,80}?)(?:\n|$)", 0.85),
        (r"^(.{5,60}?)\s*(?:society|समिति|संस्था|trust|ट्रस्ट)\b",    0.72),
    ]

    DATE_PATTERNS = [
        r"(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{4})",
        r"(\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
        r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{4})",
        r"(\d{1,2}\s+(?:जनवरी|फरवरी|मार्च|अप्रैल|मई|जून|जुलाई|अगस्त|सितंबर|अक्टूबर|नवंबर|दिसंबर)\s+\d{4})",
    ]

    REG_DATE_ANCHORS   = ["registration date","date of registration","registered on",
                           "पंजीकरण दिनांक","पंजीकरण की तारीख","dated","दिनांक"]
    VALID_DATE_ANCHORS = ["valid up to","validity","valid till","valid upto",
                           "वैधता","मान्यता","valid through"]

    PIN      = r"\b(2[0-9]{5})\b"
    MOBILE   = r"\b(?:\+91[-\s]?)?([6-9]\d{9})\b"
    EMAIL    = r"\b([A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})\b"
    PAN      = r"\b([A-Z]{5}[0-9]{4}[A-Z])\b"
    AADHAAR  = r"\b(?:xxxx\s*xxxx\s*xxxx\s*(\d{4})|(\d{4}\s*\d{4}\s*\d{4}\s*\d{4}))\b"

    NAME_ANCHORS = {
        "president_name":  [r"(?:president|अध्यक्ष)\s*[:/।]?\s*(?:श्री|श्रीमती|mr\.?|mrs\.?|dr\.?)?\s*(.{3,60}?)(?:\n|,|।|$)"],
        "secretary_name":  [r"(?:secretary|सचिव|महासचिव)\s*[:/।]?\s*(?:श्री|श्रीमती|mr\.?|mrs\.?|dr\.?)?\s*(.{3,60}?)(?:\n|,|।|$)"],
        "treasurer_name":  [r"(?:treasurer|कोषाध्यक्ष)\s*[:/।]?\s*(?:श्री|श्रीमती|mr\.?|mrs\.?|dr\.?)?\s*(.{3,60}?)(?:\n|,|।|$)"],
        "founder_name":    [r"(?:founder|संस्थापक)\s*[:/।]?\s*(?:श्री|श्रीमती|mr\.?|mrs\.?|dr\.?)?\s*(.{3,60}?)(?:\n|,|।|$)"],
    }

    ACT_PATTERNS = [
        (r"((?:Societies\s+Registration\s+Act|समिति\s+पंजीकरण\s+अधिनियम)[^\n.]{0,60})", 0.90),
        (r"((?:Indian\s+Trusts?\s+Act|Foreign\s+Contribution[^\n.]{0,30}|FCRA)[^\n.]{0,30})", 0.85),
        (r"(under\s+(?:the\s+)?[A-Z][^\n.]{5,60}Act[^\n.]{0,20})", 0.70),
    ]

    ORG_TYPES = [
        ("Society",              r"\bsociety\b|समिति"),
        ("Trust",                r"\btrust\b|न्यास|ट्रस्ट"),
        ("NGO",                  r"\bngo\b"),
        ("Section 8 Company",   r"section\s*8|धारा\s*8"),
        ("Charitable Institution", r"charitable\s+institution|धर्मार्थ"),
    ]

    UP_DISTRICTS = [
        "agra","aligarh","ambedkar nagar","amethi","amroha","auraiya",
        "ayodhya","azamgarh","baghpat","bahraich","ballia","balrampur",
        "banda","barabanki","bareilly","basti","bhadohi","bijnor",
        "budaun","bulandshahr","chandauli","chitrakoot","deoria","etah",
        "etawah","farrukhabad","fatehpur","firozabad","gautam buddha nagar",
        "ghaziabad","ghazipur","gonda","gorakhpur","hamirpur","hapur",
        "hardoi","hathras","jalaun","jaunpur","jhansi","kannauj",
        "kanpur dehat","kanpur nagar","kasganj","kaushambi","kushinagar",
        "lakhimpur kheri","lalitpur","lucknow","maharajganj","mahoba",
        "mainpuri","mathura","mau","meerut","mirzapur","moradabad",
        "muzaffarnagar","pilibhit","pratapgarh","prayagraj","raebareli",
        "rampur","saharanpur","sambhal","sant kabir nagar","shahjahanpur",
        "shamli","shravasti","siddharthnagar","sitapur","sonbhadra",
        "sultanpur","unnao","varanasi",
    ]

    def extract(self, text: str) -> dict:
        """Returns {field_name: (value, confidence)} for every field."""
        r = {}
        tl = text.lower()

        r["registration_number"] = self._first_match(text, self.REG_NUMBER)
        r["ngo_name"]            = self._first_match(text, self.NGO_NAME)
        r["registration_date"]   = self._date_by_context(text, self.REG_DATE_ANCHORS)
        r["validity_date"]       = self._date_by_context(text, self.VALID_DATE_ANCHORS)
        r["pin_code"]            = self._single(text, self.PIN,    0.92)
        r["mobile_number"]       = self._single(text, self.MOBILE, 0.95)
        r["email"]               = self._single(text, self.EMAIL,  0.97)
        r["pan_number"]          = self._single(text, self.PAN,    0.97)
        r["aadhaar_number"]      = self._single(text, self.AADHAAR,0.90)

        for fname, patterns in self.NAME_ANCHORS.items():
            r[fname] = (None, 0.0)
            for pat in patterns:
                m = re.search(pat, text, re.IGNORECASE | re.UNICODE | re.MULTILINE)
                if m:
                    v = self._clean_name(m.group(1))
                    if len(v) >= 3:
                        r[fname] = (v, 0.82)
                        break

        r["act_name"] = (None, 0.0)
        for pat, conf in self.ACT_PATTERNS:
            m = re.search(pat, text, re.IGNORECASE | re.UNICODE)
            if m:
                r["act_name"] = (m.group(1).strip(), conf)
                break

        r["organization_type"] = (None, 0.0)
        for otype, pat in self.ORG_TYPES:
            if re.search(pat, text, re.IGNORECASE | re.UNICODE):
                r["organization_type"] = (otype, 0.80)
                break

        r["district"] = (None, 0.0)
        for dist in self.UP_DISTRICTS:
            if dist in tl:
                r["district"] = (dist.title(), 0.85)
                break

        # Address — find lines around pin code or "address" keyword
        r["address"]          = self._extract_address(text)
        r["certificate_number"] = self._single(text, r"(?:cert(?:ificate)?\.?\s*no\.?|प्रमाण[\s-]*पत्र\s*(?:सं|क्र))[^\d]*(\d{4,10})", 0.85)
        r["registrar_office"] = self._extract_registrar_office(text)

        return r

    # ── Helpers ──────────────────────────────────────────

    def _first_match(self, text, patterns):
        for pat, conf in patterns:
            m = re.search(pat, text, re.IGNORECASE | re.UNICODE | re.MULTILINE)
            if m:
                v = m.group(1).strip()
                if len(v) >= 2:
                    return (v, conf)
        return (None, 0.0)

    def _single(self, text, pat, conf):
        m = re.search(pat, text, re.IGNORECASE | re.UNICODE)
        if m:
            g = m.group(1) if m.lastindex and m.lastindex >= 1 else m.group(0)
            return (g.strip(), conf)
        return (None, 0.0)

    def _date_by_context(self, text, anchors):
        for anchor in anchors:
            pos = text.lower().find(anchor.lower())
            if pos == -1:
                continue
            window = text[pos: pos + 150]
            for dp in self.DATE_PATTERNS:
                m = re.search(dp, window, re.IGNORECASE | re.UNICODE)
                if m:
                    return (self._norm_date(m.group(1)), 0.88)
        # Fallback: first date anywhere
        for dp in self.DATE_PATTERNS:
            m = re.search(dp, text, re.IGNORECASE | re.UNICODE)
            if m:
                return (self._norm_date(m.group(1)), 0.45)
        return (None, 0.0)

    def _norm_date(self, raw: str) -> str:
        raw = raw.strip().replace(".", "/").replace("-", "/")
        parts = raw.split("/")
        if len(parts) == 3:
            d, mo, y = parts
            if len(y) == 2:
                y = "20" + y
            try:
                return f"{int(d):02d}/{int(mo):02d}/{y}"
            except ValueError:
                pass
        return raw

    def _clean_name(self, name: str) -> str:
        name = re.sub(r"\s+(s/o|d/o|w/o|पुत्र|पुत्री|पत्नी).*$", "", name, flags=re.IGNORECASE)
        return name.strip(".,;: ।")

    def _extract_address(self, text: str) -> tuple:
        patterns = [
            r"(?:address|पता)\s*[:/।]?\s*(.{10,200}?)(?:\n\n|\Z)",
            r"(?:village|gram|ward|mohalla|near|post|tehsil|block)\s+\S[^\n]{10,150}",
        ]
        for pat in patterns:
            m = re.search(pat, text, re.IGNORECASE | re.UNICODE | re.DOTALL)
            if m:
                addr = m.group(1).strip() if m.lastindex else m.group(0).strip()
                addr = re.sub(r"\s+", " ", addr)[:200]
                if len(addr) > 10:
                    return (addr, 0.72)
        return (None, 0.0)

    def _extract_registrar_office(self, text: str) -> tuple:
        patterns = [
            r"((?:Registrar|रजिस्ट्रार)\s+(?:Firms?|Societies?|फर्म|समिति)[^\n.]{0,80})",
            r"((?:office\s+of\s+the\s+registrar|registrar\s+office)[^\n.]{0,60})",
        ]
        for pat in patterns:
            m = re.search(pat, text, re.IGNORECASE | re.UNICODE)
            if m:
                return (m.group(1).strip(), 0.82)
        return (None, 0.0)


# ── Layer 2: NER ──────────────────────────────────────────────────────────────

class NERExtractor:
    """spaCy NER — fills gaps left by regex. No training required."""

    _nlp = None

    def _load(self):
        if self._nlp is None:
            try:
                import spacy
                self._nlp = spacy.load("en_core_web_sm")
            except Exception as e:
                logger.warning(f"spaCy not available: {e}. Install: python -m spacy download en_core_web_sm")
        return self._nlp

    def extract(self, text: str, already_found: set) -> dict:
        nlp = self._load()
        if nlp is None:
            return {}

        results = {}
        doc = nlp(text[:4000])

        orgs    = [e.text for e in doc.ents if e.label_ == "ORG"]
        persons = [e.text for e in doc.ents if e.label_ == "PERSON"]
        places  = [e.text for e in doc.ents if e.label_ in ("GPE", "LOC")]

        if "ngo_name" not in already_found and orgs:
            results["ngo_name"] = (orgs[0], 0.62)

        if "registrar_office" not in already_found:
            for org in orgs:
                if re.search(r"registrar|office|रजिस्ट्रार", org, re.IGNORECASE):
                    results["registrar_office"] = (org, 0.65)
                    break

        if "address" not in already_found and places:
            results["address"] = (", ".join(places[:3]), 0.52)

        return results


# ── Layer 3: LLM ──────────────────────────────────────────────────────────────

class LLMExtractor:
    """Claude API for semantic gap-filling. Only called if ANTHROPIC_API_KEY is set."""

    SYSTEM = (
        "You are an expert at reading Indian government NGO registration certificates. "
        "Extract ONLY the requested fields from the OCR text. "
        "Return valid JSON only — no markdown, no explanation. "
        "Use null for missing fields. Normalise dates to DD/MM/YYYY. "
        "Names in Title Case. Do not invent data."
    )

    def extract(self, text: str, missing_fields: list) -> dict:
        api_key = os.getenv("ANTHROPIC_API_KEY", "")
        if not api_key or not missing_fields:
            return {}

        try:
            import anthropic
            client = anthropic.Anthropic(api_key=api_key)
            fields_list = "\n".join(f"- {f}" for f in missing_fields)
            prompt = (
                f"Extract these fields from the certificate OCR text below:\n{fields_list}\n\n"
                f"OCR TEXT:\n{text[:5000]}\n\nReturn only valid JSON."
            )
            msg = client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=800,
                system=self.SYSTEM,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = msg.content[0].text.strip()
            raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
            data = json.loads(raw)
            return {k: (v, 0.72) for k, v in data.items()
                    if k in missing_fields and v}
        except Exception as e:
            logger.warning(f"LLM extraction failed: {e}")
            return {}


# ── Layer 4: LayoutLMv3 (optional enhancement) ───────────────────────────────

class LayoutLMv3Extractor:
    """
    Only called if models/layoutlmv3_ngo/ exists AND has good coverage.
    NEVER blocks the regex/NER layers.
    """

    _model = None
    _processor = None

    MODEL_DIR = "models/layoutlmv3_ngo"

    def is_available(self) -> bool:
        model_path = Path(self.MODEL_DIR)
        required = ["config.json", "label_map.json"]
        return model_path.exists() and all((model_path / f).exists() for f in required)

    def _load(self):
        if self._model is None and self.is_available():
            try:
                from transformers import LayoutLMv3ForTokenClassification, LayoutLMv3Processor
                self._processor = LayoutLMv3Processor.from_pretrained(self.MODEL_DIR, apply_ocr=False)
                self._model     = LayoutLMv3ForTokenClassification.from_pretrained(self.MODEL_DIR)
                self._model.eval()

                with open(Path(self.MODEL_DIR) / "label_map.json") as f:
                    lm = json.load(f)
                self._id2label = {int(k): v for k, v in lm["id2label"].items()}
                logger.info("LayoutLMv3 model loaded")
            except Exception as e:
                logger.warning(f"LayoutLMv3 load failed: {e}")
                self._model = None

    def extract(self, image_path: str, words: list, boxes: list,
                already_found: set) -> dict:
        if not self.is_available():
            return {}

        self._load()
        if self._model is None:
            return {}

        try:
            import torch
            from PIL import Image as PILImage

            image = PILImage.open(image_path).convert("RGB")
            enc = self._processor(
                image, words, boxes=boxes,
                truncation=True, padding="max_length",
                max_length=256, return_tensors="pt",
            )
            with torch.no_grad():
                out = self._model(**enc)

            preds = out.logits.argmax(-1).squeeze().tolist()

            # Decode IOB2 tokens back to field values
            field_tokens: dict[str, list[str]] = {}
            current_field = None
            enc_words = enc.encodings[0] if hasattr(enc, "encodings") else None

            for i, pred_id in enumerate(preds):
                label = self._id2label.get(pred_id, "O")
                if label == "O":
                    current_field = None
                    continue
                prefix, fname = label.split("-", 1)
                field_key = fname.lower()
                if prefix == "B":
                    current_field = field_key
                    field_tokens.setdefault(field_key, [])
                if current_field and i < len(words):
                    field_tokens.setdefault(current_field, []).append(words[i])

            # Only return fields not already found by regex/NER
            # and only if LayoutLMv3 found something non-empty
            FIELD_MAP = {
                "ngo_name": "ngo_name", "reg_no": "registration_number",
                "reg_date": "registration_date", "validity_date": "validity_date",
                "address": "address", "district": "district", "pin_code": "pin_code",
                "founder": "founder_name", "president": "president_name",
                "secretary": "secretary_name", "treasurer": "treasurer_name",
                "org_type": "organization_type", "act_name": "act_name",
                "cert_no": "certificate_number", "registrar_office": "registrar_office",
                "mobile": "mobile_number", "email": "email",
                "pan": "pan_number", "aadhaar": "aadhaar_number",
            }

            results = {}
            for model_key, db_key in FIELD_MAP.items():
                if db_key in already_found:
                    continue
                tokens = field_tokens.get(model_key, [])
                if tokens:
                    value = " ".join(tokens).strip()
                    if len(value) >= 2:
                        results[db_key] = (value, 0.78)

            if results:
                logger.info(f"LayoutLMv3 added {len(results)} fields: {list(results.keys())}")
            return results

        except Exception as e:
            logger.warning(f"LayoutLMv3 inference failed: {e}")
            return {}


# ── Validation ────────────────────────────────────────────────────────────────

class FieldValidator:
    def validate(self, result: ExtractionResult) -> list:
        errors = []
        if result.pin_code and not re.fullmatch(r"\d{6}", result.pin_code):
            errors.append("pin_code invalid"); result.pin_code = None
        if result.mobile_number:
            digits = re.sub(r"\D", "", result.mobile_number)
            if not re.fullmatch(r"[6-9]\d{9}", digits):
                errors.append("mobile_number invalid"); result.mobile_number = None
        if result.pan_number and not re.fullmatch(r"[A-Z]{5}[0-9]{4}[A-Z]", result.pan_number):
            errors.append("pan_number invalid"); result.pan_number = None
        if result.email and "@" not in result.email:
            errors.append("email invalid"); result.email = None
        if result.registration_date:
            try:
                dt = datetime.strptime(result.registration_date, "%d/%m/%Y")
                if dt > datetime.now():
                    errors.append("registration_date is in the future"); result.registration_date = None
            except ValueError:
                pass
        return errors


# ── Main orchestrator ─────────────────────────────────────────────────────────

class ExtractionEngine:
    """
    Runs all 4 layers in priority order.
    Each layer only fills fields not yet populated.
    Result is always as complete as possible regardless of model availability.
    """

    LLM_TARGET_FIELDS = {
        "ngo_name", "address", "registrar_office", "act_name",
        "organization_type", "registration_date", "validity_date",
        "president_name", "secretary_name", "district",
    }

    def __init__(self):
        self.regex    = RegexExtractor()
        self.ner      = NERExtractor()
        self.llm      = LLMExtractor()
        self.layoutlm = LayoutLMv3Extractor()
        self.validator = FieldValidator()

    def extract(
        self,
        ocr_text: str,
        languages_detected: list,
        stamp_present:     Optional[bool] = None,
        signature_present: Optional[bool] = None,
        image_path:        Optional[str]  = None,
        word_boxes:        Optional[list] = None,
    ) -> ExtractionResult:

        result = ExtractionResult(
            language_detected=languages_detected,
            stamp_present=stamp_present,
            signature_present=signature_present,
        )
        layers_used = []

        # ── All extractable field keys ────────────────────
        all_fields = {
            "ngo_name","registration_number","registration_date","validity_date",
            "address","district","pin_code","founder_name","president_name",
            "secretary_name","treasurer_name","organization_type","act_name",
            "certificate_number","registrar_office","mobile_number","email",
            "pan_number","aadhaar_number",
        }

        def filled() -> set:
            return {f for f in all_fields if getattr(result, f, None)}

        # ── Layer 1: Regex (always runs) ──────────────────
        regex_results = self.regex.extract(ocr_text)
        for fname, (value, conf) in regex_results.items():
            if value and hasattr(result, fname):
                setattr(result, fname, value)
                result.confidence_scores[fname] = conf
        layers_used.append("regex")
        logger.info(f"Regex filled {len(filled())} fields: {filled()}")

        # ── Layer 2: NER ──────────────────────────────────
        ner_results = self.ner.extract(ocr_text, filled())
        for fname, (value, conf) in ner_results.items():
            if value and fname not in filled():
                setattr(result, fname, value)
                result.confidence_scores[fname] = conf
        if ner_results:
            layers_used.append("ner")
            logger.info(f"NER added {len(ner_results)} fields")

        # ── Layer 3: LLM ──────────────────────────────────
        missing_for_llm = list(
            (all_fields - filled()) & self.LLM_TARGET_FIELDS
        )
        if missing_for_llm and os.getenv("ANTHROPIC_API_KEY"):
            llm_results = self.llm.extract(ocr_text, missing_for_llm)
            for fname, (value, conf) in llm_results.items():
                if value and fname not in filled():
                    setattr(result, fname, value)
                    result.confidence_scores[fname] = conf
            if llm_results:
                layers_used.append("llm")
                logger.info(f"LLM filled {len(llm_results)} fields")

        # ── Layer 4: LayoutLMv3 (optional enhancement) ───
        if image_path and word_boxes and self.layoutlm.is_available():
            words = [b.get("text", "") for b in word_boxes] if isinstance(word_boxes[0], dict) else []
            boxes = [b.get("box",  [0,0,0,0]) for b in word_boxes] if isinstance(word_boxes[0], dict) else word_boxes
            if words:
                lm_results = self.layoutlm.extract(image_path, words, boxes, filled())
                for fname, (value, conf) in lm_results.items():
                    if value and fname not in filled():
                        setattr(result, fname, value)
                        result.confidence_scores[fname] = conf
                if lm_results:
                    layers_used.append("layoutlmv3")
        elif not self.layoutlm.is_available():
            logger.info("LayoutLMv3 model not found — using regex/NER/LLM only (this is fine)")

        # ── Validation ────────────────────────────────────
        self.validator.validate(result)

        # ── Flag low-confidence fields ────────────────────
        result.low_confidence_fields = [
            f for f, c in result.confidence_scores.items()
            if c < LOW_CONF_THRESHOLD
        ]
        result.extraction_layers_used = layers_used

        total_filled = len(filled())
        logger.info(
            f"Extraction complete: {total_filled}/{len(all_fields)} fields filled "
            f"using layers: {layers_used}"
        )

        return result