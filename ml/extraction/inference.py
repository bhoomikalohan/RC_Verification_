import torch
import os
from PIL import Image
from transformers import LayoutLMv3Processor, LayoutLMv3ForTokenClassification

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "layoutlmv3_ngo")

processor = LayoutLMv3Processor.from_pretrained(MODEL_PATH)
model = LayoutLMv3ForTokenClassification.from_pretrained(MODEL_PATH)

model.eval()


def run_inference(image_path, words, boxes):
    image = Image.open(image_path).convert("RGB")

    encoding = processor(
        image,
        words,
        boxes=boxes,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=256,
    )

    with torch.no_grad():
        outputs = model(**encoding)

    preds = outputs.logits.argmax(-1).squeeze().tolist()
    labels = [model.config.id2label[p] for p in preds]

    return words, labels