"""Shared pieces used by inference and fine-tuning, so both always build inputs the same way.

- natural_key: receipt2 sorts before receipt10.
- load_image: upright (EXIF) RGB image at its original size. The SmolVLM processor does all
  resizing itself (longest edge -> --longest-edge, then 512x512 tiles), so nothing is shrunk here.
- load_processor: the SmolVLM processor with the PIL backend (LANCZOS resize, as in the model's
  preprocessor_config.json). transformers 5 defaults to a torchvision backend that gives different pixels.
- messages / answer_text: the chat turns and the exact answer text the model is trained to produce.
"""
import hashlib
import json
import re
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
BASE_MODEL = "models/SmolVLM-256M-Instruct"
KEYS = ["company", "date", "address", "tax_number", "line_items", "total", "tax_amount", "service_charge"]
ITEM_KEYS = ["description", "quantity", "unit_price", "amount"]
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

Image.MAX_IMAGE_PIXELS = None  # the largest receipts are 4961x7016


def natural_key(name):
    name = getattr(name, "stem", name)
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def load_image(path):
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def load_processor(base_model=BASE_MODEL):
    """The processor (tokenizer, chat template, image processor) of a base model folder."""
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(ROOT / base_model, backend="pil")


def messages(prompt, answer=None):
    """Chat turns for one receipt; with answer, also the assistant turn (for training)."""
    turns = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    if answer is not None:
        turns.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return turns


def answer_text(label):
    """Training target: compact label JSON, keys in label order. The chat template adds the space before it."""
    return json.dumps(label, ensure_ascii=False, separators=(",", ":"))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_names(path):
    return Path(ROOT / path).read_text().split()
