"""Save the OCR lines printed by app/receipt_scanner/integration_test/ocr_lines_test.dart, one JSON file per image.

Usage (from the project folder):
    .venv/bin/python src/collect_ocr.py LOGFILE --images-dir train/receipt_images --out ocr/mlkit/train

Writes  <out>/<name>.json = {"image": ..., "image_size": [w, h], "engine": ..., "lines": [{"text": ..., "box": [l, t, r, b]}]}
        box in image pixels, lines in ML Kit's own order (src/common.py::ocr_prompt sorts them for reading).
The image size is read with the same loader the models use (EXIF rotation applied), so boxes and image agree.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_image  # noqa: E402

ENGINE = "Google ML Kit text recognition v2, Latin script, bundled model (google_mlkit_text_recognition 1.0.3), iOS simulator"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    n = errors = 0
    for line in Path(args.log).read_text(errors="replace").splitlines():
        i = line.find("OCRLINES\t")
        if i < 0:
            continue
        _, name, payload = line[i:].split("\t", 2)
        data = json.loads(payload)
        if isinstance(data, dict):
            errors += 1
            print(f"{name}: {data['error']}")
            continue
        img = ROOT / args.images_dir / f"{name}.jpg"
        w, h = load_image(img).size
        doc = {"image": str(img.relative_to(ROOT)), "image_size": [w, h], "engine": ENGINE,
               "lines": [{"text": t, "box": [l, tp, r, b]} for t, l, tp, r, b in data]}
        (out / f"{name}.json").write_text(json.dumps(doc, ensure_ascii=False) + "\n")
        n += 1
    print(f"{n} images saved to {args.out}, {errors} errors")


if __name__ == "__main__":
    main()
