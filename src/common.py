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


# ---- OCR text with positions in the prompt (round 4: OCR + SmolVLM) ----
OCR_FORMAT = "ocr-lines-box1000-v1"
OCR_HEADER = ("Text found by OCR, one line each, with its box [left,top,right,bottom] on a 0-1000 scale "
              "(the OCR can be wrong):")


def ocr_reading_order(lines):
    """Rows top to bottom (lines whose vertical centres are within half a line height), left to right in a row."""
    rows = []
    for ln in sorted(lines, key=lambda x: (x["box"][1] + x["box"][3]) / 2):
        cy, h = (ln["box"][1] + ln["box"][3]) / 2, ln["box"][3] - ln["box"][1]
        if rows:
            r = rows[-1]
            rcy = sum((x["box"][1] + x["box"][3]) / 2 for x in r) / len(r)
            rh = max(x["box"][3] - x["box"][1] for x in r)
            if abs(cy - rcy) < 0.5 * max(h, rh):
                r.append(ln)
                continue
        rows.append([ln])
    return [ln for r in rows for ln in sorted(r, key=lambda x: x["box"][0])]


def ocr_lines_text(doc, tokenizer=None, max_tokens=None):
    """'[l,t,r,b] text' per OCR line, boxes scaled to 0-1000 of the image size. With tokenizer and max_tokens,
    lines are dropped from the bottom until the block fits (none of the 600 train receipts needs it at 3072)."""
    w, h = doc["image_size"]

    def q(v, d):
        return max(0, min(1000, round(v * 1000 / d)))

    out = [f"[{q(l, w)},{q(t, h)},{q(r, w)},{q(b, h)}] {ln['text']}"
           for ln in ocr_reading_order(doc["lines"]) for (l, t, r, b) in [ln["box"]]]
    if tokenizer is not None and max_tokens:
        while out and len(tokenizer("\n".join(out), add_special_tokens=False)["input_ids"]) > max_tokens:
            out.pop()
    return "\n".join(out)


def ocr_prompt(prompt, doc, tokenizer=None, max_tokens=None):
    """The OCR block first, then the instruction; the image comes before both in the chat turn."""
    return f"{OCR_HEADER}\n{ocr_lines_text(doc, tokenizer, max_tokens)}\n\n{prompt}"


# ---- OCR row text in the prompt (round 5: the author's RapidOCR text, ocr_dataset/<split>/<name>.txt) ----
OCR_TXT_FORMAT = "ocr-rows-txt-v1"
OCR_TXT_HEADER = "Text found by OCR, one row of the receipt per line (the OCR can be wrong):"


def ocr_txt_prompt(prompt, text, tokenizer=None, max_tokens=None):
    """The OCR text as given (one receipt row per line, the pieces of a row joined by two spaces; trailing spaces and
    leading/trailing blank lines removed), then the instruction; the image comes before both in the chat turn. With
    tokenizer and max_tokens, rows are dropped from the bottom until the text fits (no train receipt needs it at 3072:
    the longest has 961 tokens)."""
    rows = [r.rstrip() for r in text.strip("\n").splitlines()]
    if tokenizer is not None and max_tokens:
        while rows and len(tokenizer("\n".join(rows), add_special_tokens=False)["input_ids"]) > max_tokens:
            rows.pop()
    return f"{OCR_TXT_HEADER}\n" + "\n".join(rows) + f"\n\n{prompt}"
