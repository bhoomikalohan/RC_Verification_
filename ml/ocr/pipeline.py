import cv2
import pytesseract


def run_ocr(image_path: str):
    """
    OCR using Tesseract
    Returns:
        words : list[str]
        boxes : list[list[int]]
    """

    img = cv2.imread(image_path)

    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

    h, w = img.shape[:2]

    data = pytesseract.image_to_data(
        img,
        output_type=pytesseract.Output.DICT,
        lang="eng+hin",
    )

    words = []
    boxes = []

    n = len(data["text"])

    for i in range(n):

        word = data["text"][i].strip()

        if not word:
            continue

        x = data["left"][i]
        y = data["top"][i]
        bw = data["width"][i]
        bh = data["height"][i]

        box = [
            int(1000 * x / w),
            int(1000 * y / h),
            int(1000 * (x + bw) / w),
            int(1000 * (y + bh) / h),
        ]

        words.append(word)
        boxes.append(box)

    print(f"🧠 OCR detected {len(words)} words")

    return words, boxes