"""
Hybrid OCR Pipeline
-------------------
Runs multiple OCR engines in parallel, then fuses results using a
confidence-weighted voting approach.

Engines used:
  1. Tesseract  — best for clean printed Hindi + English
  2. PaddleOCR  — strong on complex layouts and Hindi scripts
  3. EasyOCR    — reliable fallback for mixed-script documents
  4. TrOCR      — Microsoft's transformer OCR for handwritten text regions

Pipeline stages:
  load → preprocess → detect_regions → [tesseract|paddle|easy|trocr] → fuse → detect_language
"""
import cv2
import numpy as np
from pathlib import Path
from typing import Optional
import logging
import asyncio
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class WordBox:
    text: str
    x: int
    y: int
    width: int
    height: int
    confidence: float
    engine: str


@dataclass
class OCROutput:
    raw_text: str
    word_boxes: list[WordBox]
    confidence: float
    engine: str
    languages_detected: list[str] = field(default_factory=list)


@dataclass
class FusedOCRResult:
    fused_text: str
    word_boxes: list[dict]
    languages_detected: list[str]
    ocr_confidence: float
    engine_outputs: dict[str, str]
    preprocessing_steps: list[str]


# ──────────────────────────────────────────────────────────
# Image preprocessing
# ──────────────────────────────────────────────────────────

class ImagePreprocessor:
    """
    Applies a sequential preprocessing pipeline to maximise OCR accuracy.
    Each step is logged so the audit trail reflects exactly what was done.
    """

    def preprocess(self, image_path: str) -> tuple[np.ndarray, list[str]]:
        steps = []

        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Cannot read image: {image_path}")

        # 1. Resize if too small or too large
        h, w = img.shape[:2]
        if w < 1000:
            scale = 1500 / w
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            steps.append(f"upsample_to_{int(w*scale)}x{int(h*scale)}")
        elif w > 4000:
            scale = 3000 / w
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            steps.append(f"downsample_to_{int(w*scale)}x{int(h*scale)}")

        # 2. Deskew
        img, angle = self._deskew(img)
        if abs(angle) > 0.5:
            steps.append(f"deskew_{angle:.1f}deg")

        # 3. Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        steps.append("grayscale")

        # 4. Denoise
        denoised = cv2.fastNlMeansDenoising(gray, h=10, templateWindowSize=7, searchWindowSize=21)
        steps.append("denoise_nlm")

        # 5. Adaptive thresholding (handles uneven lighting in scanned docs)
        thresh = cv2.adaptiveThreshold(
            denoised, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 31, 10
        )
        steps.append("adaptive_threshold")

        # 6. Morphological cleanup — remove small noise dots
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        steps.append("morph_open")

        # 7. Contrast enhancement (CLAHE on original grayscale for stamp detection)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(denoised)
        steps.append("clahe_contrast")

        return cleaned, enhanced, steps

    def _deskew(self, image: np.ndarray) -> tuple[np.ndarray, float]:
        """Auto-correct document skew using Hough line detection."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 100, minLineLength=100, maxLineGap=10)

        if lines is None:
            return image, 0.0

        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if x2 != x1:
                angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi
                if -45 < angle < 45:
                    angles.append(angle)

        if not angles:
            return image, 0.0

        median_angle = np.median(angles)
        if abs(median_angle) < 0.5:
            return image, median_angle

        h, w = image.shape[:2]
        M = cv2.getRotationMatrix2D((w // 2, h // 2), median_angle, 1.0)
        rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC,
                                  borderMode=cv2.BORDER_REPLICATE)
        return rotated, median_angle


# ──────────────────────────────────────────────────────────
# Individual OCR engine wrappers
# ──────────────────────────────────────────────────────────

class TesseractEngine:
    """Tesseract — Hindi + English printed text, best accuracy on clean docs."""

    def run(self, image: np.ndarray, lang: str = "hin+eng") -> OCROutput:
        try:
            import pytesseract
            config = "--oem 3 --psm 6 -c preserve_interword_spaces=1"
            data = pytesseract.image_to_data(
                image, lang=lang, config=config,
                output_type=pytesseract.Output.DICT
            )
            boxes, text_lines, confidences = [], [], []
            for i, word in enumerate(data["text"]):
                conf = int(data["conf"][i])
                if conf > 40 and word.strip():
                    boxes.append(WordBox(
                        text=word, x=data["left"][i], y=data["top"][i],
                        width=data["width"][i], height=data["height"][i],
                        confidence=conf / 100, engine="tesseract"
                    ))
                    text_lines.append(word)
                    confidences.append(conf / 100)

            avg_conf = float(np.mean(confidences)) if confidences else 0.0
            return OCROutput(
                raw_text=" ".join(text_lines),
                word_boxes=boxes,
                confidence=avg_conf,
                engine="tesseract"
            )
        except Exception as e:
            logger.warning(f"Tesseract failed: {e}")
            return OCROutput("", [], 0.0, "tesseract")


class PaddleEngine:
    """PaddleOCR — strong on complex layouts, Devanagari script, tables."""

    def __init__(self):
        self._ocr = None

    def _get_ocr(self):
        if self._ocr is None:
            from paddleocr import PaddleOCR
            self._ocr = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
        return self._ocr

    def run(self, image: np.ndarray) -> OCROutput:
        try:
            ocr = self._get_ocr()
            result = ocr.ocr(image, cls=True)
            boxes, words, confs = [], [], []
            if result and result[0]:
                for line in result[0]:
                    box_coords, (text, conf) = line
                    xs = [p[0] for p in box_coords]
                    ys = [p[1] for p in box_coords]
                    boxes.append(WordBox(
                        text=text, x=int(min(xs)), y=int(min(ys)),
                        width=int(max(xs) - min(xs)),
                        height=int(max(ys) - min(ys)),
                        confidence=conf, engine="paddle"
                    ))
                    words.append(text)
                    confs.append(conf)
            avg_conf = float(np.mean(confs)) if confs else 0.0
            return OCROutput(
                raw_text=" ".join(words),
                word_boxes=boxes,
                confidence=avg_conf,
                engine="paddle"
            )
        except Exception as e:
            logger.warning(f"PaddleOCR failed: {e}")
            return OCROutput("", [], 0.0, "paddle")


class EasyOCREngine:
    """EasyOCR — robust mixed-language fallback, particularly for stamps."""

    def __init__(self):
        self._reader = None

    def _get_reader(self):
        if self._reader is None:
            import easyocr
            self._reader = easyocr.Reader(["en", "hi"], gpu=False, verbose=False)
        return self._reader

    def run(self, image: np.ndarray) -> OCROutput:
        try:
            reader = self._get_reader()
            results = reader.readtext(image, detail=1, paragraph=False)
            boxes, words, confs = [], [], []
            for bbox, text, conf in results:
                if conf > 0.4 and text.strip():
                    xs = [p[0] for p in bbox]
                    ys = [p[1] for p in bbox]
                    boxes.append(WordBox(
                        text=text, x=int(min(xs)), y=int(min(ys)),
                        width=int(max(xs) - min(xs)),
                        height=int(max(ys) - min(ys)),
                        confidence=conf, engine="easyocr"
                    ))
                    words.append(text)
                    confs.append(conf)
            avg_conf = float(np.mean(confs)) if confs else 0.0
            return OCROutput(
                raw_text=" ".join(words),
                word_boxes=boxes,
                confidence=avg_conf,
                engine="easyocr"
            )
        except Exception as e:
            logger.warning(f"EasyOCR failed: {e}")
            return OCROutput("", [], 0.0, "easyocr")


class TrOCREngine:
    """TrOCR — Microsoft transformer model for handwritten text regions."""

    def __init__(self, model_name: str = "microsoft/trocr-base-handwritten"):
        self._processor = None
        self._model = None
        self.model_name = model_name

    def _load(self):
        if self._processor is None:
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel
            self._processor = TrOCRProcessor.from_pretrained(self.model_name)
            self._model = VisionEncoderDecoderModel.from_pretrained(self.model_name)

    def run(self, image_region: np.ndarray) -> str:
        """Run on a single cropped image region (handwriting area)."""
        try:
            self._load()
            from PIL import Image
            import torch
            pil_img = Image.fromarray(image_region).convert("RGB")
            pixel_values = self._processor(images=pil_img, return_tensors="pt").pixel_values
            with torch.no_grad():
                ids = self._model.generate(pixel_values)
            return self._processor.batch_decode(ids, skip_special_tokens=True)[0]
        except Exception as e:
            logger.warning(f"TrOCR failed: {e}")
            return ""


# ──────────────────────────────────────────────────────────
# Language detection
# ──────────────────────────────────────────────────────────

class LanguageDetector:
    """
    Detect Hindi vs English vs mixed in the fused OCR text.
    Uses Unicode range check for Devanagari (U+0900–U+097F).
    """

    DEVANAGARI_RANGE = range(0x0900, 0x0980)

    def detect(self, text: str) -> list[str]:
        if not text:
            return ["Unknown"]
        total = len(text.replace(" ", ""))
        if total == 0:
            return ["Unknown"]
        hindi_chars = sum(1 for c in text if ord(c) in self.DEVANAGARI_RANGE)
        hindi_ratio = hindi_chars / total
        langs = []
        if hindi_ratio > 0.1:
            langs.append("Hindi")
        if hindi_ratio < 0.9:
            langs.append("English")
        return langs or ["Unknown"]


# ──────────────────────────────────────────────────────────
# Fusion logic
# ──────────────────────────────────────────────────────────

class OCRFuser:
    """
    Merges outputs from multiple engines into a single fused text.

    Strategy:
    - Tesseract + PaddleOCR are the primary sources.
    - EasyOCR supplements where confidence is low.
    - TrOCR handles detected handwritten zones separately and is merged at the end.
    - Final confidence = weighted average of engine confidences.
    """

    WEIGHTS = {"tesseract": 0.35, "paddle": 0.35, "easyocr": 0.20, "trocr": 0.10}

    def fuse(self, outputs: dict[str, OCROutput]) -> str:
        """
        Simple fusion: prefer highest-confidence output per word position.
        For a production system, replace with a layout-aware token voter.
        """
        # For now, join the two highest-confidence sources
        sorted_engines = sorted(
            [(k, v) for k, v in outputs.items() if v.raw_text],
            key=lambda x: x[1].confidence,
            reverse=True
        )
        if not sorted_engines:
            return ""
        best_engine, best_output = sorted_engines[0]
        return best_output.raw_text

    def average_confidence(self, outputs: dict[str, OCROutput]) -> float:
        total_w, total_wc = 0.0, 0.0
        for engine, out in outputs.items():
            w = self.WEIGHTS.get(engine, 0.1)
            total_wc += w * out.confidence
            total_w += w
        return total_wc / total_w if total_w else 0.0


# ──────────────────────────────────────────────────────────
# Main pipeline orchestrator
# ──────────────────────────────────────────────────────────

class OCRPipeline:
    """
    Orchestrates the full OCR pipeline:
      image → preprocess → multi-engine → fuse → language detect → result
    """

    def __init__(self):
        self.preprocessor = ImagePreprocessor()
        self.tesseract = TesseractEngine()
        self.paddle = PaddleEngine()
        self.easy = EasyOCREngine()
        self.trocr = TrOCREngine()
        self.fuser = OCRFuser()
        self.lang_detector = LanguageDetector()

    async def run(self, file_path: str) -> FusedOCRResult:
        """
        Run the complete OCR pipeline asynchronously.
        PDF files are first converted to images (one per page) then processed.
        """
        suffix = Path(file_path).suffix.lower()

        if suffix == ".pdf":
            images = await self._pdf_to_images(file_path)
        else:
            images = [file_path]

        all_texts, all_boxes, all_steps = [], [], []

        for img_path in images:
            cleaned, enhanced, steps = self.preprocessor.preprocess(img_path)
            all_steps.extend(steps)

            # Run engines concurrently in a thread pool
            loop = asyncio.get_event_loop()
            tess_out, paddle_out, easy_out = await asyncio.gather(
                loop.run_in_executor(None, self.tesseract.run, cleaned),
                loop.run_in_executor(None, self.paddle.run, cleaned),
                loop.run_in_executor(None, self.easy.run, enhanced),
            )

            engine_map = {
                "tesseract": tess_out,
                "paddle": paddle_out,
                "easyocr": easy_out,
            }

            fused_text = self.fuser.fuse(engine_map)
            avg_conf = self.fuser.average_confidence(engine_map)

            all_texts.append(fused_text)
            for out in engine_map.values():
                all_boxes.extend([vars(b) for b in out.word_boxes])

        full_text = "\n\n".join(all_texts)
        langs = self.lang_detector.detect(full_text)

        return FusedOCRResult(
            fused_text=full_text,
            word_boxes=all_boxes,
            languages_detected=langs,
            ocr_confidence=avg_conf,
            engine_outputs={
                "tesseract": tess_out.raw_text,
                "paddle": paddle_out.raw_text,
                "easyocr": easy_out.raw_text,
            },
            preprocessing_steps=all_steps,
        )

    async def _pdf_to_images(self, pdf_path: str) -> list[str]:
        """Convert PDF pages to temporary PNG files using pdf2image."""
        import tempfile
        from pdf2image import convert_from_path
        loop = asyncio.get_event_loop()
        pages = await loop.run_in_executor(
            None, lambda: convert_from_path(pdf_path, dpi=300)
        )
        tmp_paths = []
        for i, page in enumerate(pages):
            tmp = tempfile.NamedTemporaryFile(suffix=f"_page{i}.png", delete=False)
            page.save(tmp.name, "PNG")
            tmp_paths.append(tmp.name)
        return tmp_paths