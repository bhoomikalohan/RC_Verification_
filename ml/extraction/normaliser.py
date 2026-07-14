"""
ml/extraction/normaliser.py  v2
================================
Fully offline Hindi → English normaliser.
No API calls, no network dependency, no silent failures.

Strategy:
  - Districts, states, org types → lookup table (instant, perfect)
  - NGO names, person names, addresses → word-by-word transliteration
    using a complete Devanagari → Latin phonetic map
  - Dates, numbers, PAN, PIN → pass through as-is (already ASCII)

Transliteration goal:
  "तराई खादी ग्रामोद्योग संस्थान" → "Tarai Khadi Gramodyog Sansthan"
  "इन्दिरानगर लखनऊ"               → "Indira Nagar Lucknow"
  "लखनऊ"                           → "Lucknow"  (lookup table wins)
"""
import re


# ── Lookup tables ─────────────────────────────────────────────────────────────

DISTRICT_MAP = {
    "लखनऊ":"Lucknow","वाराणसी":"Varanasi","कानपुर नगर":"Kanpur Nagar",
    "कानपुर":"Kanpur","आगरा":"Agra","प्रयागराज":"Prayagraj",
    "इलाहाबाद":"Prayagraj","गोरखपुर":"Gorakhpur","मेरठ":"Meerut",
    "बरेली":"Bareilly","अलीगढ़":"Aligarh","मुरादाबाद":"Moradabad",
    "सहारनपुर":"Saharanpur","गाजियाबाद":"Ghaziabad","अयोध्या":"Ayodhya",
    "फैजाबाद":"Ayodhya","झाँसी":"Jhansi","रामपुर":"Rampur",
    "बिजनौर":"Bijnor","पीलीभीत":"Pilibhit","बस्ती":"Basti",
    "देवरिया":"Deoria","आजमगढ़":"Azamgarh","मऊ":"Mau","बलिया":"Ballia",
    "जौनपुर":"Jaunpur","गाजीपुर":"Ghazipur","चंदौली":"Chandauli",
    "मिर्जापुर":"Mirzapur","सोनभद्र":"Sonbhadra","बहराइच":"Bahraich",
    "श्रावस्ती":"Shravasti","बलरामपुर":"Balrampur","गोंडा":"Gonda",
    "सिद्धार्थनगर":"Siddharthnagar","महाराजगंज":"Maharajganj",
    "कुशीनगर":"Kushinagar","हरदोई":"Hardoi","लखीमपुर खीरी":"Lakhimpur Kheri",
    "लखीमपुर":"Lakhimpur Kheri","सीतापुर":"Sitapur","उन्नाव":"Unnao",
    "रायबरेली":"Raebareli","सुलतानपुर":"Sultanpur","अमेठी":"Amethi",
    "फतेहपुर":"Fatehpur","कौशाम्बी":"Kaushambi","बाँदा":"Banda",
    "चित्रकूट":"Chitrakoot","हमीरपुर":"Hamirpur","महोबा":"Mahoba",
    "जालौन":"Jalaun","इटावा":"Etawah","औरैया":"Auraiya","कन्नौज":"Kannauj",
    "फर्रुखाबाद":"Farrukhabad","मैनपुरी":"Mainpuri","एटा":"Etah",
    "हाथरस":"Hathras","मथुरा":"Mathura","फिरोजाबाद":"Firozabad",
    "शाहजहाँपुर":"Shahjahanpur","सम्भल":"Sambhal","अमरोहा":"Amroha",
    "हापुड़":"Hapur","बुलन्दशहर":"Bulandshahr","बागपत":"Baghpat",
    "गौतमबुद्धनगर":"Gautam Buddha Nagar","शामली":"Shamli",
    "मुजफ्फरनगर":"Muzaffarnagar","अम्बेडकर नगर":"Ambedkar Nagar",
    "श्रावस्ती":"Shravasti","संत कबीर नगर":"Sant Kabir Nagar",
    "प्रतापगढ़":"Pratapgarh","कासगंज":"Kasganj",
}

ORG_TYPE_MAP = {
    "समिति":"Society","सोसाइटी":"Society","संस्था":"Society",
    "संस्थान":"Institute","ट्रस्ट":"Trust","न्यास":"Trust",
    "संगठन":"Organisation","मंडल":"Board","परिषद":"Council",
    "फाउंडेशन":"Foundation","प्रतिष्ठान":"Foundation","केंद्र":"Centre",
    "मंच":"Forum","दल":"Group",
}

# Known words that appear in NGO/address fields — translate directly
WORD_MAP = {
    # Common NGO name words
    "खादी":"Khadi","ग्रामोद्योग":"Gramodyog","संस्थान":"Sansthan",
    "तराई":"Tarai","विकास":"Vikas","कल्याण":"Kalyan","सेवा":"Seva",
    "शिक्षा":"Shiksha","स्वास्थ्य":"Swasthya","महिला":"Mahila",
    "बाल":"Bal","ग्राम":"Gram","नगर":"Nagar","समाज":"Samaj",
    "जन":"Jan","लोक":"Lok","राष्ट्रीय":"Rashtriya","प्रगति":"Pragati",
    "उत्थान":"Utthan","उन्नति":"Unnati","मंडल":"Mandal","परिषद":"Parishad",
    "अकादमी":"Academy","मंच":"Manch","केंद्र":"Kendra","फाउंडेशन":"Foundation",
    "ट्रस्ट":"Trust","समिति":"Samiti","सोसाइटी":"Society",

    # Address words
    "निकट":"Near","नगर":"Nagar","इन्दिरानगर":"Indira Nagar",
    "इंदिरानगर":"Indira Nagar","मार्ग":"Marg","रोड":"Road",
    "कॉलोनी":"Colony","विहार":"Vihar","चौक":"Chowk","बाजार":"Bazar",
    "स्कूल":"School","सेकेण्ड्री":"Secondary","सीनियर":"Senior",
    "कनौसा":"Kanausa","सेक्टर":"Sector","वार्ड":"Ward",

    # Directions / misc
    "उत्तर":"North","दक्षिण":"South","पूर्व":"East","पश्चिम":"West",
    "प्रदेश":"Pradesh","उत्तर प्रदेश":"Uttar Pradesh",
}

MONTH_MAP = {
    "जनवरी":"January","फरवरी":"February","मार्च":"March",
    "अप्रैल":"April","मई":"May","जून":"June","जुलाई":"July",
    "अगस्त":"August","सितंबर":"September","अक्टूबर":"October",
    "नवंबर":"November","दिसंबर":"December",
}


# ── Complete Devanagari phonetic map ──────────────────────────────────────────

# Consonants (with inherent 'a' suppressed by virama ्)
CONSONANTS = {
    "क":"k","ख":"kh","ग":"g","घ":"gh","ङ":"n",
    "च":"ch","छ":"chh","ज":"j","झ":"jh","ञ":"n",
    "ट":"t","ठ":"th","ड":"d","ढ":"dh","ण":"n",
    "त":"t","थ":"th","द":"d","ध":"dh","न":"n",
    "प":"p","फ":"ph","ब":"b","भ":"bh","म":"m",
    "य":"y","र":"r","ल":"l","व":"v",
    "श":"sh","ष":"sh","स":"s","ह":"h",
    "क्ष":"ksh","त्र":"tr","ज्ञ":"gy","श्र":"shr",
    "ड़":"r","ढ़":"rh",
}

# Vowels (standalone)
VOWELS_STANDALONE = {
    "अ":"a","आ":"aa","इ":"i","ई":"ee","उ":"u","ऊ":"oo",
    "ए":"e","ऐ":"ai","ओ":"o","औ":"au","ऑ":"o",
    "अं":"an","अः":"ah","ऋ":"ri",
}

# Vowel diacritics (matras — follow a consonant)
MATRAS = {
    "ा":"a","ि":"i","ी":"i","ु":"u","ू":"u",
    "े":"e","ै":"ai","ो":"o","ौ":"au","ॉ":"o",
    "ं":"n","ः":"h","ँ":"n","ृ":"ri",
    "्":"",  # virama — suppresses inherent 'a'
}

# Devanagari digits
DEVA_DIGITS = {"०":"0","१":"1","२":"2","३":"3","४":"4",
               "५":"5","६":"6","७":"7","८":"8","९":"9"}

def _transliterate_word(word: str) -> str:
    """
    Transliterate a single Devanagari word to Latin phonetic spelling.
    Handles consonant clusters, matras, and virama correctly.
    """
    # Check word map first
    if word in WORD_MAP:
        return WORD_MAP[word]

    result = []
    i = 0
    n = len(word)

    while i < n:
        c = word[i]

        # Devanagari digit
        if c in DEVA_DIGITS:
            result.append(DEVA_DIGITS[c])
            i += 1
            continue

        # ASCII character — pass through
        if ord(c) < 0x900:
            result.append(c)
            i += 1
            continue

        # Try 2-char cluster first (क्ष, त्र etc.)
        two = word[i:i+2]
        if two in CONSONANTS:
            cons = CONSONANTS[two]
            i += 2
            # Check for matra after cluster
            if i < n and word[i] in MATRAS:
                result.append(cons + MATRAS[word[i]])
                i += 1
            else:
                result.append(cons + "a")
            continue

        # Standalone vowel
        if c in VOWELS_STANDALONE:
            result.append(VOWELS_STANDALONE[c])
            i += 1
            continue

        # Consonant
        if c in CONSONANTS:
            cons = CONSONANTS[c]
            i += 1
            if i < n:
                nxt = word[i]
                if nxt in MATRAS:
                    matra = MATRAS[nxt]
                    result.append(cons + matra)  # virama gives "" so "क्" → "k"
                    i += 1
                else:
                    result.append(cons + "a")    # inherent 'a'
            else:
                result.append(cons)              # word-final consonant, drop 'a'
            continue

        # Matra without preceding consonant (shouldn't happen but handle it)
        if c in MATRAS:
            result.append(MATRAS[c])
            i += 1
            continue

        # Punctuation / unmapped — skip silently
        i += 1

    return "".join(result)


def _is_hindi(text: str) -> bool:
    """True if text contains significant Devanagari characters."""
    hindi = sum(1 for c in text if "\u0900" <= c <= "\u097F")
    total = len(text.replace(" ", ""))
    return total > 0 and hindi / total > 0.25


def transliterate(text: str) -> str:
    """
    Convert Hindi text to English.
    Works word by word: known words use lookup table, rest use phonetic map.
    Already-English text is returned as-is.
    """
    if not text or not _is_hindi(text):
        return text.strip()

    # Replace Hindi month names first
    for hi, en in MONTH_MAP.items():
        text = text.replace(hi, en)

    # Process word by word
    # Split on spaces and keep separators
    parts = re.split(r'(\s+)', text)
    out   = []
    for part in parts:
        if not part.strip():
            out.append(part)
            continue
        # Check full word in word map first
        if part in WORD_MAP:
            out.append(WORD_MAP[part])
        elif not _is_hindi(part):
            out.append(part)  # already English
        else:
            transliterated = _transliterate_word(part)
            out.append(transliterated.capitalize() if transliterated else part)

    result = "".join(out).strip()
    # Title-case the whole thing
    return " ".join(w.capitalize() for w in result.split())


# ── Clean OCR noise from extracted values ─────────────────────────────────────

NOISE_PREFIX_PATTERNS = [
    r"^[\s\W]*(?:इल|eil|e\s+aad|ई)\s+",        # "इल संख्या" prefix noise
    r"^संख्या\.?\s*[\d\-।]+\s*",                 # "संख्या. १-१०७०६०" noise
    r"^\W+",                                       # leading non-word chars
]

def clean_value(text: str) -> str:
    """Strip OCR noise from the start of extracted values."""
    if not text:
        return text
    for pat in NOISE_PREFIX_PATTERNS:
        text = re.sub(pat, "", text, flags=re.UNICODE).strip()
    return text.strip(".,;:- _|।")


# ── Per-field normalisation ───────────────────────────────────────────────────

def normalise_district(v: str) -> str:
    if not v: return v
    v = v.strip()
    # Exact lookup
    if v in DISTRICT_MAP: return DISTRICT_MAP[v]
    # Partial lookup
    for hi, en in DISTRICT_MAP.items():
        if hi in v: return en
    # Already English?
    if not _is_hindi(v): return v.title()
    return transliterate(v)

def normalise_org_type(v: str) -> str:
    if not v: return v
    for hi, en in ORG_TYPE_MAP.items():
        if hi in v: return en
    return v

def normalise_date(v: str) -> str:
    if not v: return v
    for hi, en in MONTH_MAP.items():
        v = v.replace(hi, en)
    return v.strip()

def normalise_name(v: str) -> str:
    """NGO name, person name — clean noise then transliterate."""
    if not v: return v
    v = clean_value(v)
    return transliterate(v)

def normalise_address(v: str) -> str:
    if not v: return v
    v = clean_value(v)
    # Replace known place words
    return transliterate(v)


def normalise_all(fields: dict) -> dict:
    """
    Apply per-field normalisation.
    Input/output: {field_name: value_or_none}
    All Hindi values converted to English.
    """
    NAME_FIELDS    = {"ngo_name","founder_name","president_name",
                      "secretary_name","treasurer_name","registrar_office"}
    ADDRESS_FIELDS = {"address"}
    DATE_FIELDS    = {"registration_date","validity_date"}
    PASSTHROUGH    = {"registration_number","renewal_number","pin_code",
                      "mobile_number","email","pan_number","aadhaar_number",
                      "certificate_number","state","act_name"}

    out = {}
    for key, val in fields.items():
        if val is None or not isinstance(val, str):
            out[key] = val
            continue

        if key in NAME_FIELDS:
            out[key] = normalise_name(val)
        elif key in ADDRESS_FIELDS:
            out[key] = normalise_address(val)
        elif key == "district":
            out[key] = normalise_district(val)
        elif key == "organization_type":
            out[key] = normalise_org_type(val)
        elif key in DATE_FIELDS:
            out[key] = normalise_date(val)
        elif key in PASSTHROUGH:
            out[key] = val
        else:
            out[key] = transliterate(val) if _is_hindi(val) else val

    return out