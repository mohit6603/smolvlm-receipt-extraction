"""Check the dataset and build the splits. Reports problems; never changes a file in train/ or test/.

Usage (from the project folder):
    .venv/bin/python src/check_data.py               # Phase 0: test labels are NOT opened
    .venv/bin/python src/check_data.py --test-labels # Phase 4 only: also schema-check the test labels

Checks:
- 600 train and 370 test images; every image has a label with the same name and vice versa.
- Every image opens (size is reported).
- Every train label is valid JSON and passes the label schema (8 keys in order, value types,
  4 item keys in order, plain number strings for amounts).
- dev100 = train images in natural order, every 6th starting with the first; compared with reference/dev100.txt.

Writes:
    splits/dev100.txt          100 dev receipts (never trained on)
    splits/finetune_train.txt  498 receipts = train - dev100 - {receipt443, receipt729, receipt796}
    splits/finetune_val.txt    99 receipts = dev100 - receipt729 (validation loss only)
"""
import argparse
import json
import re
import statistics
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ITEM_KEYS, KEYS, natural_key  # noqa: E402

NUMBER_STRING = re.compile(r"-?\d+(\.\d+)?")
NEAR_DUPLICATES_OF_TEST = ["receipt443", "receipt729", "receipt796"]


def schema_problems(label):
    """List of problems with one label (empty list = passes)."""
    if not isinstance(label, dict):
        return ["not a JSON object"]
    probs = []
    if list(label) != KEYS:
        probs.append(f"keys {list(label)}")
        return probs
    for k in ("company", "date", "address", "tax_number"):
        if label[k] is not None and not isinstance(label[k], str):
            probs.append(f"{k} is {type(label[k]).__name__}")
    for k in ("total", "tax_amount", "service_charge"):
        v = label[k]
        if v is not None and not (isinstance(v, str) and NUMBER_STRING.fullmatch(v)):
            probs.append(f"{k} not a plain number string: {v!r}")
    items = label["line_items"]
    if items is None:
        return probs
    if not isinstance(items, list):
        return probs + [f"line_items is {type(items).__name__}"]
    if not items:
        probs.append("line_items is an empty list")
    for n, it in enumerate(items):
        if not isinstance(it, dict) or list(it) != ITEM_KEYS:
            probs.append(f"item {n} keys {list(it) if isinstance(it, dict) else it!r}")
            continue
        if not isinstance(it["description"], str):
            probs.append(f"item {n} description is {type(it['description']).__name__}")
        q = it["quantity"]
        if q is not None and (isinstance(q, bool) or not isinstance(q, (int, float))):
            probs.append(f"item {n} quantity not a number: {q!r}")
        for k in ("unit_price", "amount"):
            v = it[k]
            if v is not None and not (isinstance(v, str) and NUMBER_STRING.fullmatch(v)):
                probs.append(f"item {n} {k} not a plain number string: {v!r}")
    return probs


def check_split(root, split, expected, open_labels):
    img_dir, lab_dir = root / split / "receipt_images", root / split / "receipt_labeled_text"
    images = {p.stem: p for p in img_dir.iterdir() if p.suffix.lower() == ".jpg"}
    others = [p.name for p in img_dir.iterdir() if p.suffix.lower() != ".jpg" and not p.name.startswith(".")]
    labels = {p.stem: p for p in lab_dir.iterdir() if p.suffix == ".json"}
    print(f"\n== {split} ==")
    print(f"images: {len(images)} (expected {expected}); labels: {len(labels)} (expected {expected})")
    if others:
        print(f"PROBLEM: non-jpg files in {img_dir}: {others}")
    if set(images) - set(labels):
        print(f"PROBLEM: images without label: {sorted(set(images) - set(labels), key=natural_key)}")
    if set(labels) - set(images):
        print(f"PROBLEM: labels without image: {sorted(set(labels) - set(images), key=natural_key)}")
    bad_names = [n for n in images if not re.fullmatch(r"receipt\d+", n)]
    if bad_names:
        print(f"PROBLEM: unexpected file names: {bad_names}")

    sizes = {}
    for name, p in images.items():
        try:
            with Image.open(p) as im:
                sizes[name] = im.size
        except Exception as e:  # noqa: BLE001 - report every unreadable image
            print(f"PROBLEM: {p.name} does not open: {e}")
    if sizes:
        ws, hs = [s[0] for s in sizes.values()], [s[1] for s in sizes.values()]
        largest = max(sizes, key=lambda n: sizes[n][0] * sizes[n][1])
        smallest = min(sizes, key=lambda n: sizes[n][0] * sizes[n][1])
        print(f"image size: median {statistics.median(ws):.0f}x{statistics.median(hs):.0f}, "
              f"largest {largest} {sizes[largest][0]}x{sizes[largest][1]}, smallest {smallest} {sizes[smallest][0]}x{sizes[smallest][1]}")

    if not open_labels:
        print("labels not opened (test labels stay closed until Phase 4)")
        return sorted(images, key=natural_key)
    n_bad = 0
    for name in sorted(labels, key=natural_key):
        try:
            lab = json.loads(labels[name].read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            print(f"PROBLEM: {name}.json is not valid JSON: {e}")
            n_bad += 1
            continue
        probs = schema_problems(lab)
        if probs:
            n_bad += 1
            print(f"PROBLEM: {name}.json: {'; '.join(probs)}")
    print(f"label schema: {len(labels) - n_bad} of {len(labels)} pass")
    return sorted(images, key=natural_key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-labels", action="store_true", help="Phase 4 only: also open and schema-check the test labels")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]

    train = check_split(root, "train", 600, open_labels=True)
    check_split(root, "test", 370, open_labels=args.test_labels)

    dev100 = train[::6]
    print(f"\n== splits ==\ndev100: {len(dev100)} receipts, first {dev100[:3]}")
    ref = root / "reference" / "dev100.txt"
    if ref.exists():
        ref_names = ref.read_text().split()
        print("reference/dev100.txt matches the rule" if ref_names == dev100 else
              f"PROBLEM: reference/dev100.txt differs from the rule: {set(ref_names) ^ set(dev100)}")
    for name in NEAR_DUPLICATES_OF_TEST:
        print(f"{name}: {'in dev100' if name in dev100 else 'not in dev100'}")
    ft_train = [n for n in train if n not in dev100 and n not in NEAR_DUPLICATES_OF_TEST]
    ft_val = [n for n in dev100 if n != "receipt729"]
    print(f"finetune_train: {len(ft_train)} (expected 498); finetune_val: {len(ft_val)} (expected 99)")
    assert not set(ft_train) & set(dev100)

    out = root / "splits"
    out.mkdir(exist_ok=True)
    for fname, names in [("dev100.txt", dev100), ("finetune_train.txt", ft_train), ("finetune_val.txt", ft_val)]:
        (out / fname).write_text("\n".join(names) + "\n")
    print("written: splits/dev100.txt, splits/finetune_train.txt, splits/finetune_val.txt")


if __name__ == "__main__":
    main()
