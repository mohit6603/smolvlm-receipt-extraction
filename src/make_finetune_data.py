"""Build the fine-tuning data: one example per receipt (image + short instruction -> label JSON).

Usage (from the project folder):
    .venv/bin/python src/make_finetune_data.py
    .venv/bin/python src/make_finetune_data.py --ocr-dir ocr/mlkit/train --out finetune_ocr   (round 4)
    .venv/bin/python src/make_finetune_data.py --ocr-txt-dir ocr_dataset/train --out finetune_ocr5   (round 5)

Reads   splits/finetune_train.txt (498 receipts) and splits/finetune_val.txt (99 receipts, validation loss only)
Writes  <out>/train.jsonl and <out>/val.jsonl (default finetune/), one line per receipt:
        {"name": "receipt5", "image": "train/receipt_images/receipt5.jpg", "prompt": "...", "answer": "{...}"}
The answer is the compact label JSON with the keys in label order (src/common.py::answer_text).
With --ocr-dir, the prompt starts with the receipt's OCR lines and their boxes (src/common.py::ocr_prompt).
With --ocr-txt-dir, it starts with the receipt's OCR row text, <name>.txt (src/common.py::ocr_txt_prompt).
Only train labels are read. The script stops if a dev100 receipt (other than the validation set) or a test
receipt would be trained on.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BASE_MODEL, ROOT, answer_text, ocr_prompt, ocr_txt_prompt, read_names  # noqa: E402

PROMPT_FILE = "src/prompt_short.txt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ocr-dir", help="folder of OCR JSON files from src/collect_ocr.py (round 4)")
    ap.add_argument("--ocr-txt-dir", help="folder of OCR row text files <name>.txt (round 5: ocr_dataset/train)")
    ap.add_argument("--max-ocr-tokens", type=int, default=3072)
    ap.add_argument("--out", default="finetune")
    args = ap.parse_args()
    if args.ocr_dir and args.ocr_txt_dir:
        ap.error("use --ocr-dir or --ocr-txt-dir, not both")
    prompt = (ROOT / PROMPT_FILE).read_text().strip()
    train, val, dev100 = read_names("splits/finetune_train.txt"), read_names("splits/finetune_val.txt"), read_names("splits/dev100.txt")
    assert len(train) == 498 and len(val) == 99, (len(train), len(val))
    assert not set(train) & set(dev100), "a dev100 receipt is in the training set"
    assert not set(train) & {"receipt443", "receipt729", "receipt796"}, "a near-duplicate of a test receipt is in the training set"
    test_names = {p.stem for p in (ROOT / "test" / "receipt_images").glob("*.jpg")}
    assert not (set(train) | set(val)) & test_names, "a test receipt name is in the fine-tuning data"
    tokenizer = None
    if args.ocr_dir or args.ocr_txt_dir:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(ROOT / BASE_MODEL)  # the same tokenizer as the 500M

    out = ROOT / args.out
    out.mkdir(exist_ok=True)
    for split, names in [("train", train), ("val", val)]:
        with open(out / f"{split}.jsonl", "w", encoding="utf-8") as fh:
            for name in names:
                label = json.loads((ROOT / "train" / "receipt_labeled_text" / f"{name}.json").read_text())
                p = prompt
                if args.ocr_dir:
                    doc = json.loads((ROOT / args.ocr_dir / f"{name}.json").read_text())
                    p = ocr_prompt(prompt, doc, tokenizer, args.max_ocr_tokens)
                elif args.ocr_txt_dir:
                    text = (ROOT / args.ocr_txt_dir / f"{name}.txt").read_text(encoding="utf-8")
                    p = ocr_txt_prompt(prompt, text, tokenizer, args.max_ocr_tokens)
                row = {"name": name, "image": f"train/receipt_images/{name}.jpg", "prompt": p, "answer": answer_text(label)}
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{args.out}/{split}.jsonl: {len(names)} examples")


if __name__ == "__main__":
    main()
