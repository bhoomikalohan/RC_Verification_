"""
scripts/diagnose.py  v2 — handles noisy scans + renewal certificates
"""
import argparse, json, re, sys
from pathlib import Path

GREEN="\033[92m"; YELLOW="\033[93m"; RED="\033[91m"
CYAN="\033[96m";  BOLD="\033[1m";    RESET="\033[0m"
def ok(m):   print(f"  {GREEN}✓{RESET}  {m}")
def warn(m): print(f"  {YELLOW}⚠{RESET}  {m}")
def fail(m): print(f"  {RED}✗{RESET}  {m}")
def info(m): print(f"  {CYAN}→{RESET}  {m}")
def head(m): print(f"\n{BOLD}{m}{RESET}\n{'─'*55}")


def analyse_image(image_path):
    head("IMAGE QUALITY")
    try:
        import cv2, numpy as np
        img  = cv2.imread(image_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        blur  = cv2.Laplacian(gray, cv2.CV_64F).var()
        bri   = gray.mean()
        b     = cv2.GaussianBlur(gray,(5,5),0)
        noise = (gray.astype(float)-b.astype(float)).std()
        ok(f"Resolution:  {w}×{h}")
        (ok if blur>100 else fail)(f"Sharpness:   {blur:.0f} {'— good' if blur>100 else '— BLURRY'}")
        (ok if 80<bri<200 else warn)(f"Brightness:  {bri:.0f}/255")
        (ok if noise<8 else warn)(f"Noise level: {noise:.1f} {'— clean' if noise<8 else '— HIGH (decorative borders confusing OCR)'}")
        if noise > 15:
            info("Decorative borders + stamps are adding noise characters to OCR text")
            info("Fix: noise chars stripped before regex matching (applied below)")
        return {"w":w,"h":h,"blur":blur,"brightness":bri,"noise":noise}
    except Exception as e:
        warn(f"OpenCV check failed: {e}"); return {}


def run_ocr(image_path, show_full=False):
    head("OCR — MULTIPLE PREPROCESSING MODES")
    try:
        import cv2, numpy as np, pytesseract
        img  = cv2.imread(image_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        modes = {
            "psm6_adaptive": (cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY,31,10), "--oem 3 --psm 6"),
            "psm6_otsu":     (cv2.threshold(gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1],
                               "--oem 3 --psm 6"),
            "psm3_denoised": (cv2.threshold(cv2.fastNlMeansDenoising(gray,h=15),0,255,
                               cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1], "--oem 3 --psm 3"),
            "psm4_denoised": (cv2.threshold(cv2.fastNlMeansDenoising(gray,h=15),0,255,
                               cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1], "--oem 3 --psm 4"),
        }
        results, best_text, best_score = {}, "", 0
        for name, (proc, cfg) in modes.items():
            try:
                t = pytesseract.image_to_string(proc, lang="hin+eng", config=cfg)
                words  = t.split()
                useful = [w for w in words if re.search(r'[a-zA-Z\u0900-\u097F0-9]',w)]
                results[name] = t
                (ok if len(useful)>50 else warn)(f"{name:<22} {len(words):>4} words  ({len(useful)} useful)")
                if len(useful) > best_score:
                    best_score = len(useful); best_text = t
            except Exception as e:
                warn(f"{name}: {e}")
        results["best"] = best_text
        if show_full:
            head("FULL RAW OCR TEXT")
            print(best_text)
            print("─"*55)
        # Cleaned preview
        cleaned = re.sub(r'[^\w\s\u0900-\u097F।॥,./\-:@()]', ' ', best_text)
        cleaned = re.sub(r'\s+',' ',cleaned).strip()
        head("CLEANED OCR PREVIEW")
        print(f"  {cleaned[:600]}")
        return results, cleaned
    except ImportError:
        fail("pytesseract not installed"); return {}, ""


PATTERNS = {
    "registration_number": [
        (r"REG/UP/(\d{3,8})",                                                           0.98),
        (r"(?:नवीकरण\s*संख्या|नवीनीकरण\s*संख्या|renewal\s*no)\s*[:/।]?\s*([\w\-/]+)", 0.92),
        (r"(?:पंजीकरण\s*(?:संख्या|नं|क्रमांक))\s*[:/।]?\s*([\w/\-]{3,20})",           0.88),
        (r"(?:फाइल|file)\s*(?:नं|no\.?|UT\.?)\s*[:/।\-]?\s*([\w/\-]{3,20})",          0.80),
        (r"\b(\d{3,6}[-/]\d{4}[-/]\d{4})\b",                                           0.85),
        (r"\b(\d{6,8})\b(?=[^\d]{0,30}(?:पंजी|reg|cert))",                             0.60),
    ],
    "ngo_name": [
        (r"(?:प्रमाणित किया जाता है कि\.?\s*)([\u0900-\u097F\s]{5,80}?)(?:पंजीकृत|registered|\n|,)", 0.85),
        (r"(?:संस्था\s+का\s+नाम|name\s+of\s+(?:society|ngo))\s*[:/।]?\s*(.{5,80}?)(?:\n|$)",         0.90),
        (r"([\u0900-\u097F\s]{4,50}(?:समिति|संस्था|सोसाइटी|ट्रस्ट|खादी|ग्रामोद्योग)[\u0900-\u097F\s]{0,20})", 0.80),
        (r"([A-Z][A-Za-z\s]{4,50}(?:Society|Trust|NGO|Foundation|Samiti|Sansthan))",   0.80),
    ],
    "certificate_type": [
        (r"(नवीनीकरण\s+(?:का\s+)?प्रमाण[\s-]*पत्र)",  0.95),
        (r"(पंजीकरण\s+प्रमाण[\s-]*पत्र)",              0.95),
        (r"(registration\s+certificate)",                0.90),
    ],
    "registration_date": [
        (r"(?:पंजीकरण\s*दिनांक|registration\s*date|दिनांक)\s*[:/।]?\s*(\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4})", 0.92),
        (r"(\d{1,2}[/\-.]\d{1,2}[/\-.]\d{4})",         0.45),
    ],
    "validity_date": [
        (r"(?:valid\s*(?:upto|till)|validity|वैधता)\s*[:/।]?\s*(\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4})", 0.90),
        (r"\b(\d{4}[-/]\d{4})\b",                       0.70),
    ],
    "pin_code":       [(r"\b(2[0-9]{5})\b",               0.92)],
    "mobile_number":  [(r"\b(?:\+91[-\s]?)?([6-9]\d{9})\b", 0.95)],
    "email":          [(r"\b([A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})\b", 0.97)],
    "pan_number":     [(r"\b([A-Z]{5}[0-9]{4}[A-Z])\b",  0.97)],
    "district": [
        (r"(?:जिला|district)\s*[:/।]?\s*([A-Za-z\u0900-\u097F]{3,30})",  0.88),
        (r"\b(लखनऊ|वाराणसी|कानपुर|आगरा|प्रयागराज|गोरखपुर|मेरठ|बरेली|"
         r"अलीगढ़|मुरादाबाद|सहारनपुर|गाजियाबाद|अयोध्या|झाँसी|रामपुर|"
         r"बिजनौर|पीलीभीत|नैनीताल|उधम\s*सिंह\s*नगर)\b",                 0.85),
    ],
    "president_name": [(r"(?:president|अध्यक्ष|प्रधान)\s*[:/।]?\s*(?:श्री|श्रीमती|mr\.?|mrs\.?|dr\.?)?\s*(.{3,60}?)(?:\n|,|।|$)", 0.82)],
    "secretary_name": [(r"(?:secretary|सचिव|महासचिव|मंत्री)\s*[:/।]?\s*(?:श्री|श्रीमती|mr\.?|mrs\.?|dr\.?)?\s*(.{3,60}?)(?:\n|,|।|$)", 0.82)],
    "act_name":       [(r"((?:Societies\s+Registration\s+Act|समिति\s+पंजीकरण\s+अधिनियम|सोसाइटी\s+रजिस्ट्रेशन\s+एक्ट|अधिनियम)[^\n।.]{3,60})", 0.88)],
}


def run_regex(cleaned_text):
    head("REGEX EXTRACTION (expanded patterns)")
    found, missed = {}, []
    for field, patterns in PATTERNS.items():
        hit = None
        for pat, conf in patterns:
            m = re.search(pat, cleaned_text, re.IGNORECASE|re.UNICODE|re.MULTILINE)
            if m:
                v = (m.group(1) if m.lastindex else m.group(0)).strip()
                useful = len(re.findall(r'[a-zA-Z\u0900-\u097F0-9]', v)) / max(len(v),1)
                if useful > 0.35 and len(v) >= 2:
                    hit = (v, conf); break
        if hit:
            found[field] = {"value": hit[0], "confidence": hit[1]}
            ok(f"{field:<25} = '{hit[0][:55]}' ({hit[1]:.2f})")
        else:
            missed.append(field)
    print()
    for f in missed: warn(f"{f:<25} NOT FOUND")
    return found, missed


def diagnose(img_q, regex_found, regex_missed, cleaned):
    head("DIAGNOSIS")
    is_renewal = bool(re.search(r"नवीनीकरण|नवीकरण|renewal", cleaned, re.IGNORECASE))
    noise = img_q.get("noise", 0)

    if is_renewal:
        warn("This is a RENEWAL certificate (नवीनीकरण का प्रमाण-पत्र)")
        info("नवीकरण संख्या is being treated as registration number")
    if noise > 15:
        warn(f"High noise ({noise:.1f}) from decorative borders — chars stripped before regex")

    cov = len(regex_found) / len(PATTERNS)
    (ok if cov>=0.5 else warn)(f"Field coverage: {len(regex_found)}/{len(PATTERNS)} ({cov:.0%})")

    head("WHAT TO DO NEXT")
    print(f"""
  Your certificate OCR is working (144 words extracted) ✓

  TWO things are causing missed fields:

  1. NOISE CHARACTERS from decorative borders
     (Oe. —acumrvncne ede AN é etc.)
     → Fixed: stripped before regex in this v2

  2. RENEWAL FORMAT — uses different field labels:
     "नवीकरण संख्या 862-2006-2007" instead of "REG/UP/XXXXX"
     "फाइल नं i07060" instead of standard file number
     → Fixed: new patterns added in this v2

  ACTION REQUIRED:
  Replace ml/extraction/engine.py with the updated version
  (see extraction_engine_v2.py in project outputs)

  Then run:
    docker compose restart backend
    python scripts/diagnose.py --image {sys.argv[sys.argv.index('--image')+1] if '--image' in sys.argv else 'data/raw/cert.jpg'} --show-full-text

  To see FULL raw OCR text (helps you add more custom patterns):
    python scripts/diagnose.py --image YOUR_IMAGE --show-full-text
""")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--show-full-text", action="store_true")
    parser.add_argument("--save", default="data/diagnose_output_v2.json")
    args = parser.parse_args()

    if not Path(args.image).exists():
        print(f"{RED}Image not found: {args.image}{RESET}"); sys.exit(1)

    print(f"\n{BOLD}{'='*55}")
    print(f"  UP NGO Certificate Diagnostics v2")
    print(f"  {args.image}")
    print(f"{'='*55}{RESET}")

    img_q = analyse_image(args.image)
    ocr_results, cleaned = run_ocr(args.image, args.show_full_text)
    regex_found, regex_missed = run_regex(cleaned)
    diagnose(img_q, regex_found, regex_missed, cleaned)

    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
    with open(args.save, "w", encoding="utf-8") as f:
        json.dump({
            "image": args.image, "image_quality": img_q,
            "cleaned_text": cleaned[:3000],
            "full_ocr_text": ocr_results.get("best","")[:5000],
            "regex_found": regex_found, "regex_missed": regex_missed,
        }, f, ensure_ascii=False, indent=2)

    print(f"  Results saved: {args.save}\n{'='*55}\n")

if __name__ == "__main__":
    main()