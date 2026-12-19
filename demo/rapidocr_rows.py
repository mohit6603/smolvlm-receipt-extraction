"""OCR for the demo: RapidOCR (PP-OCRv6 small, onnxruntime, the same models as ocr_dataset/) on one image, then the
boxes grouped into receipt rows in the format of ocr_dataset/<split>/<name>.txt: one row per line, the pieces of a
row left to right, joined by two spaces.

The author's own row script is not in this project. The grouping below (boxes in order of their vertical centre; a box
joins the current row when it overlaps the previous box's bottom by more than 0.4 of its own height) rebuilds 521 of
the 600 train .txt files exactly from their .json boxes; the others differ in how a few rows are grouped.

Runs in the separate OCR environment:
    .venv-ocr/bin/python demo/rapidocr_rows.py IMAGE [--json BOXES_OUT]
        prints JSON: {"text": "...", "lines": N, "seconds": S}
    .venv-ocr/bin/python demo/rapidocr_rows.py --images-dir FOLDER --out-dir OCR_FOLDER
        writes OCR_FOLDER/<name>.txt (and <name>.json) for every image, for src/run_model.py --ocr-txt-dir
Images are read with their EXIF rotation applied, as the model reads them (src/common.py::load_image).
"""
import argparse
import json
import sys
import time


def rows_text(boxes, texts):
    items = []
    for b, t in zip(boxes, texts):
        ys = [float(p[1]) for p in b]
        xs = [float(p[0]) for p in b]
        items.append({"t": t, "cy": sum(ys) / 4, "h": max(ys) - min(ys), "x": min(xs), "top": min(ys), "bot": max(ys)})
    rows = []
    for it in sorted(items, key=lambda i: (i["cy"], i["x"])):
        if rows and rows[-1][-1]["bot"] - it["top"] > 0.4 * it["h"]:
            rows[-1].append(it)
        else:
            rows.append([it])
    return "\n".join("  ".join(i["t"] for i in sorted(r, key=lambda i: i["x"])) for r in rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", nargs="?")
    ap.add_argument("--images-dir", help="OCR every image in this folder ...")
    ap.add_argument("--out-dir", help="... into this folder: <name>.txt and <name>.json")
    ap.add_argument("--json", help="also save the boxes, texts and scores here")
    ap.add_argument("--check", help="ocr_dataset/train: rebuild every .txt from its .json and count exact matches")
    args = ap.parse_args()
    if args.check:
        from pathlib import Path

        d = Path(args.check)
        names = sorted(p.stem for p in d.glob("*.json"))
        ok = 0
        for n in names:
            doc = json.loads((d / f"{n}.json").read_text())
            ok += rows_text(doc["boxes"], doc["texts"]).strip() == (d / f"{n}.txt").read_text().strip()
        print(json.dumps({"exact": ok, "files": len(names)}))
        return
    import os

    from rapidocr import RapidOCR

    # RAPIDOCR_THREADS caps onnxruntime's threads (in a container it would otherwise start one per host core)
    threads = int(os.environ.get("RAPIDOCR_THREADS") or -1)
    engine = RapidOCR(params={"EngineConfig.onnxruntime.intra_op_num_threads": threads} if threads > 0 else None)
    if args.images_dir:
        import tempfile
        from pathlib import Path

        from PIL import Image, ImageOps

        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        kinds = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
        images = sorted(p for p in Path(args.images_dir).iterdir() if p.suffix.lower() in kinds)
        for i, img_path in enumerate(images, 1):
            with tempfile.NamedTemporaryFile(suffix=".jpg") as tmp:
                ImageOps.exif_transpose(Image.open(img_path)).convert("RGB").save(tmp.name, quality=95)
                result = engine(tmp.name)
            boxes = [[[float(x), float(y)] for x, y in b] for b in (result.boxes if result.boxes is not None else [])]
            texts = list(result.txts or [])
            (out / f"{img_path.stem}.json").write_text(json.dumps({"boxes": boxes, "texts": texts,
                                                                   "scores": [float(x) for x in (result.scores or [])]},
                                                                  ensure_ascii=False))
            (out / f"{img_path.stem}.txt").write_text(rows_text(boxes, texts) + "\n", encoding="utf-8")
            print(f"[{i}/{len(images)}] {img_path.name}: {len(texts)} boxes", file=sys.stderr)
        return
    t0 = time.time()
    result = engine(args.image)
    boxes = [[[float(x), float(y)] for x, y in b] for b in (result.boxes if result.boxes is not None else [])]
    texts = list(result.txts or [])
    scores = [float(s) for s in (result.scores or [])]
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump({"boxes": boxes, "texts": texts, "scores": scores}, fh, ensure_ascii=False)
    text = rows_text(boxes, texts)
    json.dump({"text": text, "lines": len(text.splitlines()), "seconds": round(time.time() - t0, 2)}, sys.stdout,
              ensure_ascii=False)


if __name__ == "__main__":
    main()
