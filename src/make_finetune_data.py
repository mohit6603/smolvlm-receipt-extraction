"""Build the fine-tuning data: one example per receipt (image + short instruction -> label JSON).

Usage (from the project folder):
    .venv/bin/python src/make_finetune_data.py

Reads   splits/finetune_train.txt (498 receipts) and splits/finetune_val.txt (99 receipts, validation loss only)
Writes  finetune/train.jsonl and finetune/val.jsonl, one line per receipt:
        {"name": "receipt5", "image": "train/receipt_images/receipt5.jpg", "prompt": "...", "answer": "{...}"}
The answer is the compact label JSON with the keys in label order (src/common.py::answer_text).
Only train labels are read. The script stops if a dev100 receipt (other than the validation set) or a test
receipt would be trained on.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, answer_text, read_names  # noqa: E402

PROMPT_FILE = "src/prompt_short.txt"


def main():
    prompt = (ROOT / PROMPT_FILE).read_text().strip()
    train, val, dev100 = read_names("splits/finetune_train.txt"), read_names("splits/finetune_val.txt"), read_names("splits/dev100.txt")
    assert len(train) == 498 and len(val) == 99, (len(train), len(val))
    assert not set(train) & set(dev100), "a dev100 receipt is in the training set"
    assert not set(train) & {"receipt443", "receipt729", "receipt796"}, "a near-duplicate of a test receipt is in the training set"
    test_names = {p.stem for p in (ROOT / "test" / "receipt_images").glob("*.jpg")}
    assert not (set(train) | set(val)) & test_names, "a test receipt name is in the fine-tuning data"

    out = ROOT / "finetune"
    out.mkdir(exist_ok=True)
    for split, names in [("train", train), ("val", val)]:
        with open(out / f"{split}.jsonl", "w", encoding="utf-8") as fh:
            for name in names:
                label = json.loads((ROOT / "train" / "receipt_labeled_text" / f"{name}.json").read_text())
                row = {"name": name, "image": f"train/receipt_images/{name}.jpg", "prompt": prompt, "answer": answer_text(label)}
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"finetune/{split}.jsonl: {len(names)} examples")


if __name__ == "__main__":
    main()
