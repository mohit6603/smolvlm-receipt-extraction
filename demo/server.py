"""Receipt demo: a local web page that runs the project's fine-tuned SmolVLM-256M on a receipt and shows the 8 fields
as an editable form.

Usage (from the project folder):
    caffeinate -i -s .venv/bin/python demo/server.py --model models/ft/full256_rapidocr_2560_5ep/epoch4
    then open http://127.0.0.1:8000 in a browser on this Mac.
    --host 0.0.0.0 also lets a phone on the same Wi-Fi open http://<this Mac's IP>:8000 (and use its camera).
    --ocr none runs a model trained without OCR text (round 2: models/ft/full_vision_2560_5ep/epoch5).

What happens to a receipt (the same steps as src/run_model.py with --ocr-txt-dir):
1. Sample receipts: the 10 test receipts kept aside for manual testing (splits/test_manual10.txt), with their OCR text from
   ocr_dataset/test/<name>.txt, exactly as in the test run. Uploaded photos: EXIF rotation applied, saved under
   demo/uploads/ (not in git), then RapidOCR (demo/rapidocr_rows.py, in the separate .venv-ocr) builds the row text.
2. Prompt: src/common.py::ocr_txt_prompt (OCR text, then src/prompt_short.txt), image first; longest edge 2560;
   greedy decoding, at most 934 new tokens, bf16.
3. The answer is checked and cleaned by src/run_model.py::parse_output (rules 1-5); nothing is repaired.
Everything runs on this Mac. No label is read.
"""
import argparse
import json
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import ROOT, load_image, load_processor, messages, ocr_txt_prompt  # noqa: E402
from run_model import load_model, parse_output  # noqa: E402

HERE = Path(__file__).resolve().parent
UPLOADS = HERE / "uploads"
OCR_PY = ROOT / ".venv-ocr/bin/python"
SAMPLES = (ROOT / "splits/test_manual10.txt").read_text().split()
MAX_UPLOAD = 25 * 1024 * 1024


class Engine:
    def __init__(self, model, device, longest_edge, ocr):
        import torch

        self.torch, self.device, self.longest_edge, self.ocr = torch, device, longest_edge, ocr
        self.processor = load_processor()
        self.model = load_model((ROOT / model).resolve(), None, device, torch.bfloat16)
        self.prompt = (ROOT / "src/prompt_short.txt").read_text().strip()
        self.eos = self.processor.tokenizer.convert_tokens_to_ids("<end_of_utterance>")
        self.lock = threading.Lock()

    def extract(self, image_path, ocr_text):
        torch = self.torch
        img = load_image(image_path)
        prompt = ocr_txt_prompt(self.prompt, ocr_text, self.processor.tokenizer, 3072) if self.ocr == "txt" else self.prompt
        chat = self.processor.apply_chat_template(messages(prompt), add_generation_prompt=True)
        inputs = self.processor(text=chat, images=[img], size={"longest_edge": self.longest_edge}, return_tensors="pt")
        inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
        inputs = inputs.to(self.device)
        with self.lock, torch.inference_mode():
            t0 = time.time()
            seq = self.model.generate(**inputs, max_new_tokens=934, do_sample=False, num_beams=1)
            seconds = time.time() - t0
        new = seq[0, inputs["input_ids"].shape[1]:].cpu()
        raw = self.processor.tokenizer.decode(new, skip_special_tokens=True)
        fields, err = parse_output(raw)
        if len(new) >= 934 and int(new[-1]) != self.eos:
            err = "hit the 934-token limit" + (f"; {err}" if err else "")
        return {"fields": fields, "valid": fields is not None, "error": err, "raw": raw,
                "model_seconds": round(seconds, 2), "output_tokens": len(new)}


def run_rapidocr(path):
    if not OCR_PY.exists():
        raise RuntimeError("RapidOCR is not installed: python3.13 -m venv .venv-ocr && .venv-ocr/bin/pip install rapidocr onnxruntime")
    p = subprocess.run([str(OCR_PY), str(HERE / "rapidocr_rows.py"), str(path), "--json", str(path.with_suffix(".ocr.json"))],
                       capture_output=True, text=True, timeout=300)
    if p.returncode != 0:
        raise RuntimeError("RapidOCR failed: " + p.stderr.strip().splitlines()[-1] if p.stderr.strip() else "RapidOCR failed")
    return json.loads(p.stdout.strip().splitlines()[-1])


def make_handler(engine, info):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            sys.stderr.write(f"{time.strftime('%H:%M:%S')} {fmt % args}\n")

        def send(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                return self.send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
            if path == "/api/info":
                return self.send(200, info)
            if path.startswith("/img/sample/"):
                name = path.rsplit("/", 1)[-1].removesuffix(".jpg")
                if name in SAMPLES:
                    return self.send(200, (ROOT / "test/receipt_images" / f"{name}.jpg").read_bytes(), "image/jpeg")
            if path.startswith("/img/upload/"):
                name = path.rsplit("/", 1)[-1]
                f = UPLOADS / name
                if name.endswith(".jpg") and f.parent == UPLOADS and f.exists():
                    return self.send(200, f.read_bytes(), "image/jpeg")
            return self.send(404, {"error": "not found"})

        def read_body(self):
            """The request body, with Content-Length or chunked transfer encoding (Dart's HttpClient default)."""
            if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
                parts, total = [], 0
                while True:
                    size = int(self.rfile.readline().split(b";")[0].strip() or b"0", 16)
                    if size == 0:
                        while self.rfile.readline() not in (b"\r\n", b"\n", b""):
                            pass
                        return b"".join(parts)
                    total += size
                    if total > MAX_UPLOAD:
                        return None
                    parts.append(self.rfile.read(size))
                    self.rfile.readline()
            n = int(self.headers.get("Content-Length") or 0)
            return None if n > MAX_UPLOAD else self.rfile.read(n)

        def do_POST(self):
            try:
                body = self.read_body()
                if body is None:
                    return self.send(413, {"error": "image larger than 25 MB"})
                if self.path == "/api/extract/sample":
                    name = json.loads(body or b"{}").get("name")
                    if name not in SAMPLES:
                        return self.send(400, {"error": "unknown sample"})
                    image = ROOT / "test/receipt_images" / f"{name}.jpg"
                    ocr_text = (ROOT / "ocr_dataset/test" / f"{name}.txt").read_text(encoding="utf-8")
                    out = engine.extract(image, ocr_text if engine.ocr == "txt" else "")
                    out.update(ocr_text=ocr_text, ocr_seconds=None, ocr_source="ocr_dataset/test (precomputed)",
                               image_url=f"/img/sample/{name}.jpg", name=name)
                    return self.send(200, out)
                if self.path == "/api/extract/upload":
                    if not body:
                        return self.send(400, {"error": "no image"})
                    UPLOADS.mkdir(exist_ok=True)
                    uid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
                    raw_path = UPLOADS / f"{uid}.upload"
                    raw_path.write_bytes(body)
                    image = UPLOADS / f"{uid}.jpg"
                    load_image(raw_path).save(image, quality=95)  # EXIF rotation applied, RGB
                    raw_path.unlink()
                    ocr = run_rapidocr(image) if engine.ocr == "txt" else {"text": "", "seconds": None}
                    out = engine.extract(image, ocr["text"])
                    out.update(ocr_text=ocr["text"], ocr_seconds=ocr["seconds"], ocr_source="RapidOCR on this Mac",
                               image_url=f"/img/upload/{uid}.jpg", name=uid)
                    return self.send(200, out)
                return self.send(404, {"error": "not found"})
            except Exception as e:  # shown on the page
                return self.send(500, {"error": f"{type(e).__name__}: {e}"})

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="fine-tuned model folder, e.g. models/ft/full256_rapidocr_2560_5ep/epoch4")
    ap.add_argument("--ocr", default="txt", choices=["txt", "none"], help="txt: OCR row text in the prompt (round 5)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", default="mps", choices=["mps", "cpu"])
    ap.add_argument("--longest-edge", type=int, default=2560)
    args = ap.parse_args()
    print(f"loading {args.model} on {args.device} ...", flush=True)
    engine = Engine(args.model, args.device, args.longest_edge, args.ocr)
    info = {"model": args.model, "ocr": args.ocr, "device": args.device, "longest_edge": args.longest_edge,
            "samples": SAMPLES, "rapidocr": OCR_PY.exists()}
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, info))
    print(f"ready: http://{'127.0.0.1' if args.host == '127.0.0.1' else args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
