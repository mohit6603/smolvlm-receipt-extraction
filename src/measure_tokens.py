"""Measure label lengths and image token counts in SmolVLM tokens (train split only; test labels are never read).

Usage (from the project folder):
    .venv/bin/python src/measure_tokens.py                      # default resolution (longest edge 2048)
    .venv/bin/python src/measure_tokens.py --longest-edge 3072  # another resolution

Label length = the fine-tuning target: " " + compact label JSON (keys in label order) + "<end_of_utterance>".
Image tokens = number of <image> tokens the processor inserts for the receipt (64 per 512x512 tile, plus the global image).

Writes notes/token_counts_<edge>.csv (one row per train receipt) and prints median, p95 and max.
"""
import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import answer_text, load_processor, messages, natural_key  # noqa: E402


def pct(values, q):
    s = sorted(values)
    return s[min(len(s) - 1, round(q * (len(s) - 1)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--longest-edge", type=int, default=2048)
    ap.add_argument("--prompt-file", default="src/prompt_short.txt")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]

    proc = load_processor()
    tok = proc.tokenizer
    prompt = (root / args.prompt_file).read_text().strip()
    chat = proc.apply_chat_template(messages(prompt), add_generation_prompt=True)

    rows = []
    names = sorted((p.stem for p in (root / "train" / "receipt_images").glob("*.jpg")), key=natural_key)
    exif_rotated = 0
    for name in names:
        label = json.loads((root / "train" / "receipt_labeled_text" / f"{name}.json").read_text())
        n_label = len(tok(" " + answer_text(label) + "<end_of_utterance>", add_special_tokens=False)["input_ids"])
        raw = Image.open(root / "train" / "receipt_images" / f"{name}.jpg")
        exif_rotated += raw.getexif().get(0x0112, 1) != 1
        img = ImageOps.exif_transpose(raw).convert("RGB")
        enc = proc(text=chat, images=[img], size={"longest_edge": args.longest_edge}, return_tensors="pt")
        ids = enc["input_ids"][0]
        n_img = int((ids == proc.image_token_id).sum())
        rows.append(dict(name=name, label_tokens=n_label, image_size=f"{img.size[0]}x{img.size[1]}",
                         tiles=enc["pixel_values"].shape[1], image_tokens=n_img, input_tokens=len(ids)))

    out = root / "notes" / f"token_counts_{args.longest_edge}.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"train receipts: {len(rows)}; images with an EXIF rotation tag: {exif_rotated}")
    print(f"prompt file {args.prompt_file}: {len(tok(prompt, add_special_tokens=False)['input_ids'])} tokens")
    for key in ("label_tokens", "tiles", "image_tokens", "input_tokens"):
        v = [r[key] for r in rows]
        top = max(rows, key=lambda r: r[key])
        print(f"{key:13s} median {statistics.median(v):6.0f}  p95 {pct(v, 0.95):6d}  max {max(v):6d} ({top['name']})")
    longest = max(r["label_tokens"] for r in rows)
    worst_in = max(r["input_tokens"] for r in rows)
    print(f"suggested --max-tokens (1.5 x longest label {longest}): {round(1.5 * longest)}")
    print(f"worst case seen: {worst_in} input + {round(1.5 * longest)} output = {worst_in + round(1.5 * longest)} of 8192")
    print(f"written: {out.relative_to(root)}")


if __name__ == "__main__":
    main()
