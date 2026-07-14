"""
ml/extraction/engine.py  v4
============================
Key fixes:
  1. NGO name extractor now explicitly SKIPS document title phrases
     like "सोसाइटी के नवीनीकरण का प्रमाण पत्र"
  2. All extracted values normalised to English before returning
  3. Renewal number stored separately from original reg number
  4. NGO name: "प्रमाणित किया जाता है कि X" → extracts X correctly
"""
import re, json, logging, os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from ml.extraction.preprocessor import (
    clean_ocr_text, detect_certificate_type, trim_preamble
)
from ml.extraction.normaliser import normalise_all

logger = logging.getLogger(__name__)
LOW_CONF = 0.75


# ── Phrases that look like NGO names but are actually document titles ─────────
# Any extracted "name" matching these is rejected and the next pattern tried.

TITLE_PHRASES = [
    r"सोसाइटी\s+के\s+नवीनीकरण\s+का\s+प्रमाण",
    r"नवीनीकरण\s+का\s+प्रमाण[\s-]*पत्र",
    r"पंजीकरण\s+प्रमाण[\s-]*पत्र",
    r"registration\s+certificate",
    r"renewal\s+certificate",
    r"प्रमाण[\s-]*पत्र",
    r"government\s+of",
    r"उत्तर\s+प्रदेश\s+शासन",
    r"registrar\s+firms",
    r"रजिस्ट्रार\s+फर्म",
    r"e\s+aad",          # OCR noise prefix
]

def _is_title_phrase(text: str) -> bool:
    """Return True if this looks like a document title, not an NGO name."""
    t = text.strip().lower()
    for pat in TITLE_PHRASES:
        if re.search(pat, t, re.IGNORECASE | re.UNICODE):
            return True
    # Reject if it starts with OCR noise characters
    if re.match(r'^[^a-zA-Z\u0900-\u097F]{0,5}\s', text):
        return True
    return False


def _useful_ratio(text: str) -> float:
    """Fraction of characters that are meaningful (Hindi or English letters/digits)."""
    total = len(text.replace(" ", ""))
    if total == 0:
        return 0.0
    useful = len(re.findall(r'[a-zA-Z\u0900-\u097F0-9]', text))
    return useful / total


@dataclass
class ExtractionResult:
    ngo_name:            Optional[str] = None
    registration_number: Optional[str] = None
    renewal_number:      Optional[str] = None
    registration_date:   Optional[str] = None
    validity_date:       Optional[str] = None
    address:             Optional[str] = None
    district:            Optional[str] = None
    state:               str = "Uttar Pradesh"
    pin_code:            Optional[str] = None
    founder_name:        Optional[str] = None
    president_name:      Optional[str] = None
    secretary_name:      Optional[str] = None
    treasurer_name:      Optional[str] = None
    organization_type:   Optional[str] = None
    act_name:            Optional[str] = None
    certificate_number:  Optional[str] = None
    registrar_office:    Optional[str] = None
    mobile_number:       Optional[str] = None
    email:               Optional[str] = None
    pan_number:          Optional[str] = None
    aadhaar_number:      Optional[str] = None
    stamp_present:       Optional[bool] = None
    signature_present:   Optional[bool] = None
    language_detected:   list = field(default_factory=list)
    confidence_scores:   dict = field(default_factory=dict)
    low_confidence_fields: list = field(default_factory=list)
    extraction_layers_used: list = field(default_factory=list)
    certificate_type:    str = "unknown"

    def to_dict(self):
        return {k: v for k, v in self.__dict__.items()}


class RegexExtractor:

    RENEWAL_NUMBER = [
        (r"(?:नवीकरण\s*संख्या|नवीनीकरण\s*संख्या|renewal\s*no)\s*[:/।_\-]?\s*([\d\w/\-\.]+)", 0.93),
        (r"\b(\d{3,6}[-/]\d{4}[-/]\d{4})\b", 0.85),
    ]

    ORIG_REG_NUMBER = [
        (r"REG/UP/(\d{3,8})",                                                                   0.98),
        (r"(?:रजिस्ट्री?करण\s+प्रमाण[\s-]*पत्र\s+संख्या)\s*[:/।]?\s*([\w/\-]{3,20})",        0.92),
        (r"(?:प्रमाण[\s-]*पत्र\s+संख्या|certificate\s+no)\s*[:/।]?\s*([\w/\-]{3,20})",        0.88),
        (r"(?:पंजीकरण\s*(?:संख्या|नं|क्रमांक)|registration\s*no)\s*[:/।]?\s*([\w/\-]{3,20})", 0.85),
        (r"(?:फाइल|file)\s*(?:संख्या|नं|no\.?)\s*[:/।_\-]?\s*([\w/\-]{3,15})",               0.78),
    ]

    # NGO name patterns — most specific first, each filtered through _is_title_phrase
    NGO_NAME = [
        # "प्रमाणित किया जाता है कि [NAME] को" — captures exactly the org name
        (r"(?:एतद्द्वारा\s+)?प्रमाणित\s+किया\s+जाता\s+है\s+कि\.?\s*([\u0900-\u097F][^\n]{4,80}?)\s*(?:को\s+दिये|को\s+(?:पंजी|रजिस्ट्री)|पंजीकृत|registered)", 0.92),
        # "this is to certify that [NAME] has been"
        (r"(?:this\s+is\s+to\s+certify\s+that|it\s+is\s+hereby\s+certified\s+that)\.?\s*([A-Z][^\n]{4,80}?)\s+(?:has\s+been|is\s+registered)", 0.90),
        # Explicit label
        (r"(?:संस्था\s+का\s+नाम|name\s+of\s+(?:society|ngo|organisation))\s*[:/।]?\s*(.{5,80}?)(?:\n|$)", 0.92),
        # Hindi org name with known suffixes — but NOT a title phrase
        (r"([\u0900-\u097F][^\n]{3,60}(?:समिति|संस्था|संस्थान|सोसाइटी|ट्रस्ट|खादी|ग्रामोद्योग|विकास|कल्याण|सेवा|मंडल|परिषद)[\u0900-\u097F\s]{0,20})", 0.80),
        # English org name
        (r"([A-Z][A-Za-z\s]{4,50}(?:Society|Trust|NGO|Foundation|Samiti|Sansthan|Institute|Organisation))", 0.82),
    ]

    DATE_RE = [
        r"(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{4})",
        r"(\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{4})",
        r"(\d{1,2}\s+(?:जनवरी|फरवरी|मार्च|अप्रैल|मई|जून|जुलाई|अगस्त|सितंबर|अक्टूबर|नवंबर|दिसंबर)\s+\d{4})",
    ]
    REG_DATE_CTX   = ["registration date","date of registration","पंजीकरण दिनांक",
                       "registered on","dated","दिनांक","to/03","i0/03"]
    VALID_DATE_CTX = ["valid up to","validity","valid till","वैधता","मान्यता",
                       "valid upto","valid through","पांच वर्ष","अवधि","नवीकृत"]

    NAME_ANCHORS = {
        "president_name": [r"(?:president|अध्यक्ष|प्रधान)\s*[:/।]?\s*(?:श्री|श्रीमती|mr\.?|mrs\.?|dr\.?)?\s*(.{3,60}?)(?:\n|,|।|$)"],
        "secretary_name": [r"(?:secretary|सचिव|महासचिव|मंत्री)\s*[:/।]?\s*(?:श्री|श्रीमती|mr\.?|mrs\.?|dr\.?)?\s*(.{3,60}?)(?:\n|,|।|$)"],
        "treasurer_name": [r"(?:treasurer|कोषाध्यक्ष)\s*[:/।]?\s*(?:श्री|श्रीमती|mr\.?|mrs\.?|dr\.?)?\s*(.{3,60}?)(?:\n|,|।|$)"],
        "founder_name":   [r"(?:founder|संस्थापक)\s*[:/।]?\s*(?:श्री|श्रीमती|mr\.?|mrs\.?|dr\.?)?\s*(.{3,60}?)(?:\n|,|।|$)"],
    }
    ACT_PATTERNS = [
        (r"((?:Societies\s+Registration\s+Act|समिति\s+पंजीकरण\s+अधिनियम)[^\n.]{0,60})", 0.90),
        (r"((?:Indian\s+Trusts?\s+Act|Foreign\s+Contribution|FCRA)[^\n.]{0,40})", 0.85),
        (r"(अधिनियम[^\n।.]{5,60})", 0.65),
    ]
    ORG_TYPES = [
        ("Society",   r"\bsociety\b|समिति|सोसाइटी"),
        ("Trust",     r"\btrust\b|न्यास|ट्रस्ट"),
        ("Institute", r"\binstitute\b|संस्थान"),
        ("NGO",       r"\bngo\b"),
        ("Section 8", r"section\s*8|धारा\s*8"),
    ]
    UP_DISTRICTS_HI = [
        "लखनऊ","वाराणसी","कानपुर","आगरा","प्रयागराज","इलाहाबाद","गोरखपुर","मेरठ",
        "बरेली","अलीगढ़","मुरादाबाद","सहारनपुर","गाजियाबाद","अयोध्या","फैजाबाद",
        "झाँसी","रामपुर","बिजनौर","पीलीभीत","बस्ती","देवरिया","आजमगढ़","मऊ",
        "बलिया","जौनपुर","गाजीपुर","चंदौली","मिर्जापुर","सोनभद्र","बहराइच",
        "श्रावस्ती","बलरामपुर","गोंडा","सिद्धार्थनगर","महाराजगंज","कुशीनगर",
        "हरदोई","लखीमपुर","सीतापुर","उन्नाव","रायबरेली","सुलतानपुर","अमेठी",
        "फतेहपुर","कौशाम्बी","बाँदा","चित्रकूट","हमीरपुर","महोबा","जालौन",
        "इटावा","औरैया","कन्नौज","फर्रुखाबाद","मैनपुरी","एटा","हाथरस","मथुरा",
        "फिरोजाबाद","शाहजहाँपुर","सम्भल","अमरोहा","हापुड़","बुलन्दशहर","बागपत",
        "गौतमबुद्धनगर","शामली","मुजफ्फरनगर",
    ]
    UP_DISTRICTS_EN = [
        "agra","aligarh","ambedkar nagar","amethi","amroha","auraiya","ayodhya",
        "azamgarh","baghpat","bahraich","ballia","balrampur","banda","barabanki",
        "bareilly","basti","bhadohi","bijnor","budaun","bulandshahr","chandauli",
        "chitrakoot","deoria","etah","etawah","farrukhabad","fatehpur","firozabad",
        "gautam buddha nagar","ghaziabad","ghazipur","gonda","gorakhpur","hamirpur",
        "hapur","hardoi","hathras","jalaun","jaunpur","jhansi","kannauj",
        "kanpur dehat","kanpur nagar","kasganj","kaushambi","kushinagar",
        "lakhimpur kheri","lalitpur","lucknow","maharajganj","mahoba","mainpuri",
        "mathura","mau","meerut","mirzapur","moradabad","muzaffarnagar","pilibhit",
        "pratapgarh","prayagraj","raebareli","rampur","saharanpur","sambhal",
        "sant kabir nagar","shahjahanpur","shamli","shravasti","siddharthnagar",
        "sitapur","sonbhadra","sultanpur","unnao","varanasi",
    ]

    def extract(self, raw_text: str) -> dict:
        text = clean_ocr_text(raw_text)
        tl   = text.lower()
        r    = {}

        r["renewal_number"]      = self._first(text, self.RENEWAL_NUMBER)
        r["registration_number"] = self._first(text, self.ORIG_REG_NUMBER)
        r["ngo_name"]            = self._extract_ngo_name(text)
        r["registration_date"]   = self._date_ctx(text, self.REG_DATE_CTX)
        r["validity_date"]       = self._date_ctx(text, self.VALID_DATE_CTX)
        r["pin_code"]            = self._one(text, r"\b(2[0-9]{5})\b", 0.92)
        r["mobile_number"]       = self._one(text, r"\b(?:\+91[-\s]?)?([6-9]\d{9})\b", 0.95)
        r["email"]               = self._one(text, r"\b([A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})\b", 0.97)
        r["pan_number"]          = self._one(text, r"\b([A-Z]{5}[0-9]{4}[A-Z])\b", 0.97)
        r["aadhaar_number"]      = self._one(text, r"\b(?:xxxx\s*xxxx\s*xxxx\s*(\d{4})|(\d{4}\s*\d{4}\s*\d{4}\s*\d{4}))\b", 0.90)

        for fname, pats in self.NAME_ANCHORS.items():
            r[fname] = (None, 0.0)
            for pat in pats:
                m = re.search(pat, text, re.IGNORECASE|re.UNICODE|re.MULTILINE)
                if m:
                    v = self._clean_name(m.group(1))
                    if len(v) >= 3:
                        r[fname] = (v, 0.82); break

        r["act_name"] = (None, 0.0)
        for pat, conf in self.ACT_PATTERNS:
            m = re.search(pat, text, re.IGNORECASE|re.UNICODE)
            if m: r["act_name"] = (m.group(1).strip(), conf); break

        r["organization_type"] = (None, 0.0)
        for ot, pat in self.ORG_TYPES:
            if re.search(pat, text, re.IGNORECASE|re.UNICODE):
                r["organization_type"] = (ot, 0.80); break

        # District
        r["district"] = (None, 0.0)
        dm = re.search(r"(?:जिला|district)\s*[:/।]?\s*([A-Za-z\u0900-\u097F]{3,30})",
                       text, re.IGNORECASE|re.UNICODE)
        if dm:
            r["district"] = (dm.group(1).strip(), 0.88)
        else:
            for d in self.UP_DISTRICTS_HI:
                if d in text:
                    r["district"] = (d, 0.82); break
            if not r["district"][0]:
                for d in self.UP_DISTRICTS_EN:
                    if d in tl:
                        r["district"] = (d.title(), 0.80); break

        r["address"]            = self._address(text)
        r["certificate_number"] = self._one(text,
            r"(?:cert(?:ificate)?\.?\s*no\.?|प्रमाण[\s-]*पत्र\s*(?:सं|क्र))[^\d]*(\d{4,10})", 0.85)
        r["registrar_office"]   = self._registrar(text)
        return r

    def _extract_ngo_name(self, text: str) -> tuple:
        """
        Extract NGO name, explicitly rejecting document title phrases.
        """
        for pat, conf in self.NGO_NAME:
            m = re.search(pat, text, re.IGNORECASE|re.UNICODE|re.MULTILINE)
            if not m:
                continue

            raw = (m.group(1) if m.lastindex else m.group(0)).strip()

            # Skip if this is a document title, not an org name
            if _is_title_phrase(raw):
                continue

            # Skip if mostly noise
            if _useful_ratio(raw) < 0.45:
                continue

            # Trim preamble then trailing noise
            cleaned = trim_preamble(raw)
            cleaned = re.sub(r'\s*[_|।]\s*.*$', '', cleaned).strip()
            cleaned = re.sub(r'\s+', ' ', cleaned).strip(".,;: -_")

            # Minimum length and quality check
            if len(cleaned) < 3 or _useful_ratio(cleaned) < 0.45:
                continue

            return (cleaned, conf)

        return (None, 0.0)

    def _first(self, text, pats):
        for pat, conf in pats:
            m = re.search(pat, text, re.IGNORECASE|re.UNICODE|re.MULTILINE)
            if m:
                v = (m.group(1) if m.lastindex else m.group(0)).strip()
                if _useful_ratio(v) > 0.35 and len(v) >= 2:
                    return (v, conf)
        return (None, 0.0)

    def _one(self, text, pat, conf):
        m = re.search(pat, text, re.IGNORECASE|re.UNICODE)
        if m:
            g = m.group(1) if m.lastindex else m.group(0)
            return (g.strip(), conf)
        return (None, 0.0)

    def _date_ctx(self, text, anchors):
        for a in anchors:
            pos = text.lower().find(a.lower())
            if pos == -1: continue
            window = text[pos: pos+150]
            for dp in self.DATE_RE:
                m = re.search(dp, window, re.IGNORECASE|re.UNICODE)
                if m: return (self._norm(m.group(1)), 0.88)
        for dp in self.DATE_RE:
            m = re.search(dp, text, re.IGNORECASE|re.UNICODE)
            if m: return (self._norm(m.group(1)), 0.45)
        m = re.search(r"\b(\d{4}[-/]\d{4})\b", text)
        if m: return (m.group(1), 0.50)
        return (None, 0.0)

    def _norm(self, raw):
        raw = raw.strip().replace(".", "/").replace("-", "/")
        p = raw.split("/")
        if len(p) == 3:
            d, mo, y = p
            if len(y) == 2: y = "20" + y
            try:
                if 1 <= int(d) <= 31 and 1 <= int(mo) <= 12 and 1900 <= int(y) <= 2100:
                    return f"{int(d):02d}/{int(mo):02d}/{y}"
            except ValueError: pass
        return raw

    def _clean_name(self, n):
        n = re.sub(r"\s+(s/o|d/o|w/o|पुत्र|पुत्री|पत्नी).*$", "", n, flags=re.IGNORECASE)
        return n.strip(".,;: ।_-")

    def _address(self, text):
        for pat in [
            r"(?:address|पता)\s*[:/।]?\s*(.{10,200}?)(?:\n\n|\Z)",
            r"(?:निकट|near|नजदीक)\s+.{5,100}(?:नगर|road|मार्ग|चौक|इन्दिरा|विहार)",
        ]:
            m = re.search(pat, text, re.IGNORECASE|re.UNICODE|re.DOTALL)
            if m:
                a = (m.group(1) if m.lastindex else m.group(0)).strip()
                a = re.sub(r"\s+", " ", a)[:200]
                if len(a) > 10: return (a, 0.72)
        return (None, 0.0)

    def _registrar(self, text):
        for pat in [
            r"((?:Registrar|रजिस्ट्रार)\s+(?:Firms?|Societies?|फर्म|समिति)[^\n.]{0,80})",
            r"((?:office\s+of\s+the\s+registrar|registrar\s+office)[^\n.]{0,60})",
        ]:
            m = re.search(pat, text, re.IGNORECASE|re.UNICODE)
            if m: return (m.group(1).strip(), 0.82)
        return (None, 0.0)


class NERExtractor:
    _nlp = None
    def _load(self):
        if self._nlp is None:
            try:
                import spacy; self._nlp = spacy.load("en_core_web_sm")
            except: pass
        return self._nlp

    def extract(self, text, already_found):
        nlp = self._load()
        if nlp is None: return {}
        doc = nlp(text[:4000])
        results = {}
        orgs   = [e.text for e in doc.ents if e.label_ == "ORG"]
        places = [e.text for e in doc.ents if e.label_ in ("GPE","LOC")]
        if "ngo_name" not in already_found and orgs:
            candidate = orgs[0]
            if not _is_title_phrase(candidate):
                results["ngo_name"] = (candidate, 0.60)
        if "registrar_office" not in already_found:
            for o in orgs:
                if re.search(r"registrar|office|रजिस्ट्रार", o, re.IGNORECASE):
                    results["registrar_office"] = (o, 0.65); break
        if "address" not in already_found and places:
            results["address"] = (", ".join(places[:3]), 0.52)
        return results


class LLMExtractor:
    SYSTEM = (
        "You are an expert at reading Indian government NGO registration certificates. "
        "Extract ONLY the requested fields. Return valid JSON only. Use null for missing. "
        "Dates: DD/MM/YYYY. All names and text MUST be in English (transliterate Hindi). "
        "Do NOT include document title phrases like 'Society Renewal Certificate' as the NGO name. "
        "The NGO name is the actual organisation name, not the certificate heading."
    )

    def extract(self, text, missing_fields):
        if not os.getenv("ANTHROPIC_API_KEY") or not missing_fields: return {}
        try:
            import anthropic
            c = anthropic.Anthropic()
            fl = "\n".join(f"- {f}" for f in missing_fields)
            msg = c.messages.create(
                model="claude-sonnet-4-6", max_tokens=800,
                system=self.SYSTEM,
                messages=[{"role":"user","content":
                    f"Extract these fields (all values in English):\n{fl}\n\nOCR TEXT:\n{text[:5000]}\n\nJSON only."}],
            )
            raw = re.sub(r"^```(?:json)?|```$","",msg.content[0].text.strip(),flags=re.MULTILINE).strip()
            data = json.loads(raw)
            return {k:(v,0.72) for k,v in data.items() if k in missing_fields and v}
        except Exception as e:
            logger.warning(f"LLM failed: {e}"); return {}


class LayoutLMv3Extractor:
    MODEL_DIR = "models/layoutlmv3_ngo"
    _model = _processor = _id2label = None

    def available(self):
        p = Path(self.MODEL_DIR)
        return p.exists() and (p/"config.json").exists() and (p/"label_map.json").exists()

    def _load(self):
        if self._model or not self.available(): return
        try:
            from transformers import LayoutLMv3ForTokenClassification, LayoutLMv3Processor
            self._processor = LayoutLMv3Processor.from_pretrained(self.MODEL_DIR, apply_ocr=False)
            self._model     = LayoutLMv3ForTokenClassification.from_pretrained(self.MODEL_DIR)
            self._model.eval()
            with open(Path(self.MODEL_DIR)/"label_map.json") as f:
                lm = json.load(f)
            self._id2label = {int(k):v for k,v in lm["id2label"].items()}
        except Exception as e:
            logger.warning(f"LayoutLMv3 load failed: {e}")

    def extract(self, image_path, words, boxes, already_found):
        if not self.available(): return {}
        self._load()
        if not self._model: return {}
        try:
            import torch
            from PIL import Image as PI
            img = PI.open(image_path).convert("RGB")
            enc = self._processor(img, words, boxes=boxes,
                                  truncation=True, padding="max_length",
                                  max_length=256, return_tensors="pt")
            with torch.no_grad(): out = self._model(**enc)
            preds = out.logits.argmax(-1).squeeze().tolist()
            FMAP = {
                "ngo_name":"ngo_name","reg_no":"registration_number",
                "reg_date":"registration_date","validity_date":"validity_date",
                "address":"address","district":"district","pin_code":"pin_code",
                "founder":"founder_name","president":"president_name",
                "secretary":"secretary_name","treasurer":"treasurer_name",
                "org_type":"organization_type","act_name":"act_name",
                "cert_no":"certificate_number","registrar_office":"registrar_office",
                "mobile":"mobile_number","email":"email","pan":"pan_number","aadhaar":"aadhaar_number",
            }
            field_tokens, cur = {}, None
            for i, pid in enumerate(preds):
                lbl = self._id2label.get(pid, "O")
                if lbl == "O": cur = None; continue
                pre, fname = lbl.split("-", 1)
                if pre == "B": cur = fname.lower(); field_tokens.setdefault(cur, [])
                if cur and i < len(words): field_tokens.setdefault(cur, []).append(words[i])
            results = {}
            for mk, dk in FMAP.items():
                if dk in already_found: continue
                toks = field_tokens.get(mk, [])
                if toks:
                    v = " ".join(toks).strip()
                    if len(v) >= 2 and not _is_title_phrase(v):
                        results[dk] = (v, 0.78)
            return results
        except Exception as e:
            logger.warning(f"LayoutLMv3 failed: {e}"); return {}


class FieldValidator:
    def validate(self, r: ExtractionResult):
        if r.pin_code and not re.fullmatch(r"\d{6}", r.pin_code):
            r.pin_code = None
        if r.mobile_number:
            d = re.sub(r"\D","",r.mobile_number)
            if not re.fullmatch(r"[6-9]\d{9}", d): r.mobile_number = None
        if r.pan_number and not re.fullmatch(r"[A-Z]{5}[0-9]{4}[A-Z]", r.pan_number):
            r.pan_number = None
        if r.email and "@" not in r.email:
            r.email = None
        if r.registration_date:
            try:
                dt = datetime.strptime(r.registration_date, "%d/%m/%Y")
                if dt > datetime.now(): r.registration_date = None
            except ValueError: pass


class ExtractionEngine:
    ALL_FIELDS = {
        "ngo_name","registration_number","renewal_number","registration_date",
        "validity_date","address","district","pin_code","founder_name",
        "president_name","secretary_name","treasurer_name","organization_type",
        "act_name","certificate_number","registrar_office","mobile_number",
        "email","pan_number","aadhaar_number",
    }
    LLM_TARGETS = {
        "ngo_name","address","registrar_office","act_name","organization_type",
        "registration_date","validity_date","president_name","secretary_name","district",
    }

    def __init__(self):
        self.regex     = RegexExtractor()
        self.ner       = NERExtractor()
        self.llm       = LLMExtractor()
        self.layoutlm  = LayoutLMv3Extractor()
        self.validator = FieldValidator()

    def extract(self, ocr_text, languages_detected, stamp_present=None,
                signature_present=None, image_path=None, word_boxes=None) -> ExtractionResult:

        result = ExtractionResult(
            language_detected=languages_detected,
            stamp_present=stamp_present,
            signature_present=signature_present,
            certificate_type=detect_certificate_type(ocr_text),
        )
        layers = []

        def filled():
            return {f for f in self.ALL_FIELDS if getattr(result, f, None)}

        # ── Layer 1: Regex ────────────────────────────────
        for fname, (value, conf) in self.regex.extract(ocr_text).items():
            if value and hasattr(result, fname):
                setattr(result, fname, value)
                result.confidence_scores[fname] = conf
        layers.append("regex")
        logger.info(f"After regex: {sorted(filled())}")

        # ── Layer 2: NER ──────────────────────────────────
        for fname, (value, conf) in self.ner.extract(ocr_text, filled()).items():
            if value and fname not in filled():
                setattr(result, fname, value)
                result.confidence_scores[fname] = conf
        layers.append("ner")

        # ── Layer 3: LLM ──────────────────────────────────
        llm_missing = list((self.ALL_FIELDS - filled()) & self.LLM_TARGETS)
        if llm_missing and os.getenv("ANTHROPIC_API_KEY"):
            for fname, (value, conf) in self.llm.extract(ocr_text, llm_missing).items():
                if value and fname not in filled():
                    setattr(result, fname, value)
                    result.confidence_scores[fname] = conf
            layers.append("llm")

        # ── Layer 4: LayoutLMv3 ───────────────────────────
        if image_path and word_boxes and self.layoutlm.available():
            words = [b.get("text","") for b in word_boxes] if word_boxes and isinstance(word_boxes[0],dict) else []
            boxes = [b.get("box",[0,0,0,0]) for b in word_boxes] if word_boxes and isinstance(word_boxes[0],dict) else (word_boxes or [])
            if words:
                for fname,(value,conf) in self.layoutlm.extract(image_path,words,boxes,filled()).items():
                    if value and fname not in filled():
                        setattr(result,fname,value)
                        result.confidence_scores[fname]=conf
                layers.append("layoutlmv3")

        # ── Validate ──────────────────────────────────────
        self.validator.validate(result)

        # ── Normalise ALL values to English ───────────────
        raw_fields = {
            f: getattr(result, f) for f in self.ALL_FIELDS
            if getattr(result, f) is not None
        }
        normalised = normalise_all(raw_fields)
        for fname, value in normalised.items():
            if hasattr(result, fname):
                setattr(result, fname, value)

        result.low_confidence_fields  = [f for f,c in result.confidence_scores.items() if c < LOW_CONF]
        result.extraction_layers_used = layers

        logger.info(f"Final: {len(filled())} fields, type={result.certificate_type}, layers={layers}")
        logger.info(f"NGO name: {result.ngo_name!r}")
        return result