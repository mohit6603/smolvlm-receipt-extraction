"""Run SmolVLM (256M by default, another base model with --base-model; PyTorch + transformers on the Apple GPU via MPS)
on receipt images -> one JSON per image.

Usage (from the project folder):
    .venv/bin/python src/run_model.py --split train --names-file splits/dev100.txt --run dev100_prompt_short
    .venv/bin/python src/run_model.py --split train --names-file splits/dev100.txt --run dev100_ft --model models/ft/NAME/epoch2
    .venv/bin/python src/run_model.py --split train --names-file splits/dev100.txt --run dev100_lora --adapter models/ft/NAME/epoch2
    .venv/bin/python src/run_model.py --images-dir ~/Desktop/new_receipts --run new_receipts --model models/ft/NAME/epoch2
    add --device cpu for a CPU-only run (speed check)
    add --ocr-dir ocr/mlkit/<split> for a model trained with OCR lines in the prompt (round 4; src/common.py::ocr_prompt)
    add --ocr-txt-dir ocr_dataset/<split> for a model trained with OCR row text in the prompt (round 5;
        src/common.py::ocr_txt_prompt)

Writes outputs/<run>/:
    receiptN.json     parsed, checked and cleaned prediction (only when the answer is valid)
    raw/receiptN.txt  raw model text (always)
    timing.csv        name, seconds, image_size, image_tokens, prompt_tokens (image + text), output_tokens,
                      hit_max_tokens, peak_memory_gb, valid, error
    run_config.json   every setting needed to reproduce the run

Resumable: images that already have raw/receiptN.txt are skipped. If any setting differs from the saved
run_config.json, the script stops and asks for a new run name. Labels are never read by this script.

Valid answer: one JSON object (markdown code fences may be stripped; nothing is repaired) whose keys are among the
8 label keys, with line_items null or a list of objects whose keys are among the 4 item keys. Missing keys become
null (cleanup rule 1); any other key makes the answer invalid. Invalid answers get no .json file.
"""
import argparse
import csv
import json
import platform
import re
import resource
import subprocess
import sys
import threading
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (BASE_MODEL, IMAGE_TYPES, ITEM_KEYS, KEYS, OCR_FORMAT, OCR_TXT_FORMAT, ROOT, load_image,  # noqa: E402
                    load_processor, messages, natural_key, ocr_prompt, ocr_txt_prompt, sha256_file)

AMOUNT_KEYS = ("total", "tax_amount", "service_charge")


# ---------------------------------------------------------------- output check and cleanup
def parse_output(text, clean=True):
    """Return (prediction, None) for a valid answer, else (None, reason)."""
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        d = json.loads(s)
    except json.JSONDecodeError as e:
        return None, f"json_error: {e.msg} at char {e.pos}"
    if not isinstance(d, dict):
        return None, "schema_error: not a JSON object"
    if set(d) - set(KEYS):
        return None, f"schema_error: unknown keys {sorted(set(d) - set(KEYS))}"
    items = d.get("line_items")
    if items is not None:
        if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
            return None, "schema_error: line_items is not a list of objects"
        bad = set().union(*(set(i) - set(ITEM_KEYS) for i in items)) if items else set()
        if bad:
            return None, f"schema_error: unknown item keys {sorted(bad)}"
        items = [{k: i.get(k) for k in ITEM_KEYS} for i in items]
    out = {k: d.get(k) for k in KEYS}  # rule 1: a missing key is null
    out["line_items"] = items
    return (clean_values(out) if clean else out), None


def _null(v):
    return v is None or (isinstance(v, str) and v.strip().lower() == "null")


def _amount(v):
    """Rule 2: 'RM6.69' -> '6.69', '4.00SR' -> '4.00', '$8.20' -> '8.20', '1,234.50' -> '1234.50'; else unchanged."""
    if _null(v):
        return None
    s = str(v).strip()
    m = re.fullmatch(r"(-?)\s*(?:RM|MYR|\$)?\s*(-?\d+(?:\.\d+)?)\s*(?:SR|ZR|[A-Z])?", s.replace(",", "").upper())
    return (m.group(1) + m.group(2)).replace("--", "-") if m else s


def clean_values(d):
    """Formatting-only cleanup, the same for every receipt; never reads labels.
    Rule 1: a missing key or the string "null" becomes null.
    Rule 2: amounts lose currency symbols (RM, MYR, $), tax letters (SR, ZR, one letter) and thousands commas.
    Rule 3: tax_number loses label text before the number ("GST REG #") and a closing bracket after it.
    Rule 4: company loses a bracketed registration number after the name ("(123456-X)").
    Rule 5: item descriptions lose "@ price" (from "@" to the end) and "##".
    src/check_cleanup.py shows that no train label contains any text these rules remove."""
    out = {}
    for k in KEYS:
        v = d[k]
        if k == "line_items":
            out[k] = v
        elif _null(v):
            out[k] = None
        elif k in AMOUNT_KEYS:
            out[k] = _amount(v)
        elif k == "company" and isinstance(v, str):
            out[k] = re.sub(r"\s*\(\s*\d{3,}[-\s]?[A-Z]?\s*\)", "", v).strip() or v
        elif k == "tax_number" and isinstance(v, str) and re.search(r"\d", v):
            out[k] = re.sub(r"\s*\)$", "", re.sub(r"^\D+", "", v.strip()))
        else:
            out[k] = v
    if isinstance(out["line_items"], list):
        items = []
        for it in out["line_items"]:
            desc = None if _null(it["description"]) else it["description"]
            if isinstance(desc, str):
                desc = re.sub(r"\s*@.*$", "", desc).replace("##", "").strip() or desc
            items.append({"description": desc, "quantity": None if _null(it["quantity"]) else it["quantity"],
                          "unit_price": _amount(it["unit_price"]), "amount": _amount(it["amount"])})
        out["line_items"] = items
    return out


# ---------------------------------------------------------------- model loading and checks
def check_saved_tensors(state, saved, what):
    """Stop unless every saved tensor is in the model under the same name with the saved values."""
    bad = [k for k, v in saved.items()
           if k not in state or state[k].shape != v.shape or not bool((state[k].cpu() == v.to(state[k].dtype)).all())]
    if bad:
        raise SystemExit(f"{what} not loaded: {len(bad)} of {len(saved)} tensors missing or different, e.g. {bad[0]}")
    print(f"weight check: all {len(saved)} saved tensors of {what} are in the model with their saved values", flush=True)


def load_model(model_dir, adapter_dir, device, dtype):
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModelForImageTextToText

    model = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=dtype)
    saved = {}
    for f in sorted(Path(model_dir).glob("*.safetensors")):
        saved.update(load_file(f))
    check_saved_tensors(model.state_dict(), saved, model_dir)
    if adapter_dir:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_dir)
        state = {k.replace(".default.", ".").replace(".modules_to_save.", "."): v for k, v in model.state_dict().items()}
        check_saved_tensors(state, load_file(Path(adapter_dir) / "adapter_model.safetensors"), adapter_dir)
    torch.manual_seed(0)
    return model.to(device).eval()


def run_with_peak_memory(device, fn):
    """Run fn(); return (result, peak memory in GB). MPS has no peak counter, so its driver memory is
    sampled every 10 ms. On CPU this is the process's peak resident memory."""
    import torch

    if device != "mps":
        result = fn()
        return result, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9  # bytes on macOS
    peak = [torch.mps.driver_allocated_memory()]
    stop = threading.Event()

    def sample():
        while not stop.wait(0.01):
            peak[0] = max(peak[0], torch.mps.driver_allocated_memory())

    t = threading.Thread(target=sample, daemon=True)
    t.start()
    try:
        result = fn()
    finally:
        stop.set()
        t.join()
    return result, max(peak[0], torch.mps.driver_allocated_memory()) / 1e9


def machine():
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    mem = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout.strip()
    return {"platform": platform.platform(), "chip": chip, "memory_gb": int(mem) / 2**30 if mem else None}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--split", choices=["train", "test"])
    source.add_argument("--images-dir", help="any folder of receipt images (no labels needed)")
    ap.add_argument("--run", required=True, help="run name -> outputs/<run>/")
    ap.add_argument("--model", default=BASE_MODEL, help="base model or a fully fine-tuned model folder")
    ap.add_argument("--base-model", default=BASE_MODEL,
                    help="folder whose processor (tokenizer, chat template, image processor) is used; fine-tuned "
                         "folders hold only weights, so this must be the model they were trained from")
    ap.add_argument("--adapter", help="LoRA adapter folder (PEFT) on top of --model")
    ap.add_argument("--prompt-file", default="src/prompt_short.txt")
    ap.add_argument("--longest-edge", type=int, default=2048, help="processor resize target, a multiple of 512")
    ap.add_argument("--max-tokens", type=int, default=934, help="1.5 x the longest train label (623 tokens)")
    ap.add_argument("--names", nargs="*", help="only these receipts")
    ap.add_argument("--names-file", help="only the receipts listed in this file, e.g. splits/dev100.txt")
    ap.add_argument("--limit", type=int, help="only the first N selected receipts (natural order)")
    ap.add_argument("--device", default="mps", choices=["mps", "cpu"])
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    ap.add_argument("--ocr-dir", help="OCR JSON folder (src/collect_ocr.py): its lines and boxes go into each prompt")
    ap.add_argument("--ocr-txt-dir", help="OCR row text folder (<name>.txt, round 5): the text goes into each prompt")
    ap.add_argument("--max-ocr-tokens", type=int, default=3072)
    args = ap.parse_args()
    if args.ocr_dir and args.ocr_txt_dir:
        ap.error("use --ocr-dir or --ocr-txt-dir, not both")
    if args.longest_edge % 512:
        ap.error("--longest-edge must be a multiple of 512")

    out = ROOT / "outputs" / args.run
    (out / "raw").mkdir(parents=True, exist_ok=True)
    prompt = (ROOT / args.prompt_file).read_text().strip()

    if args.images_dir:
        folder = Path(args.images_dir).expanduser().resolve()
        images = sorted((p for p in folder.iterdir() if p.suffix.lower() in IMAGE_TYPES), key=natural_key)
    else:
        folder = None
        images = sorted((ROOT / args.split / "receipt_images").glob("*.jpg"), key=natural_key)
    names = set(args.names or []) | set((ROOT / args.names_file).read_text().split() if args.names_file else [])
    if names:
        images = [p for p in images if p.stem in names]
    if args.limit:
        images = images[: args.limit]

    model_dir = (ROOT / args.model).resolve()
    adapter_dir = (ROOT / args.adapter).resolve() if args.adapter else None
    import torch
    import transformers

    processor = load_processor(args.base_model)
    chat = processor.apply_chat_template(messages(prompt), add_generation_prompt=True)
    eos = processor.tokenizer.convert_tokens_to_ids("<end_of_utterance>")
    cfg = {
        "split": args.split, "images_dir": str(folder) if folder else None,
        "model": args.model, "model_sha256": sha256_file(model_dir / "model.safetensors"),
        "adapter": args.adapter,
        "adapter_sha256": sha256_file(adapter_dir / "adapter_model.safetensors") if adapter_dir else None,
        "base_model": args.base_model, "chat_sha256": __import__("hashlib").sha256(chat.encode()).hexdigest(),
        "prompt_file": args.prompt_file, "prompt": prompt,
        "prompt_sha256": __import__("hashlib").sha256(prompt.encode()).hexdigest(),
        "longest_edge": args.longest_edge, "image_processor": "Idefics3 PIL backend (LANCZOS), 512x512 tiles + global image",
        "max_tokens": args.max_tokens, "decoding": "greedy (do_sample=False, num_beams=1)",
        "device": args.device, "dtype": args.dtype,
        "ocr_dir": args.ocr_dir or args.ocr_txt_dir,
        "ocr_format": OCR_FORMAT if args.ocr_dir else OCR_TXT_FORMAT if args.ocr_txt_dir else None,
        "max_ocr_tokens": args.max_ocr_tokens if (args.ocr_dir or args.ocr_txt_dir) else None,
        "runtime": "PyTorch + transformers", "cleanup": "clean_values rules 1-5 (src/run_model.py)",
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__, "peft": version("peft"), "pillow": version("pillow")},
        "machine": machine(),
    }
    cfg_path = out / "run_config.json"
    if cfg_path.exists():  # resuming: no setting may change mid-run
        old = json.loads(cfg_path.read_text())
        changed = [k for k in cfg if old.get(k) != cfg[k]]
        if changed:
            raise SystemExit(f"settings differ from the saved run_config.json in {changed}; use a new --run name")
    else:
        cfg["started"] = datetime.now().isoformat(timespec="seconds")
        cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")

    todo = [p for p in images if not (out / "raw" / f"{p.stem}.txt").exists()]
    print(f"{len(images)} images selected, {len(todo)} to run", flush=True)
    if not todo:
        return

    dtype = getattr(torch, args.dtype)
    model = load_model(model_dir, adapter_dir, args.device, dtype)

    timing_path = out / "timing.csv"
    new_file = not timing_path.exists()
    with open(timing_path, "a", newline="") as tf:
        tw = csv.writer(tf)
        if new_file:
            tw.writerow(["name", "seconds", "image_size", "image_tokens", "prompt_tokens", "output_tokens",
                         "hit_max_tokens", "peak_memory_gb", "valid", "error"])
        for n, p in enumerate(todo, 1):
            t0 = time.time()
            img = load_image(p)
            text_in = chat
            if args.ocr_dir:
                doc = json.loads((ROOT / args.ocr_dir / f"{p.stem}.json").read_text())
                text_in = processor.apply_chat_template(
                    messages(ocr_prompt(prompt, doc, processor.tokenizer, args.max_ocr_tokens)), add_generation_prompt=True)
            elif args.ocr_txt_dir:
                text = (ROOT / args.ocr_txt_dir / f"{p.stem}.txt").read_text(encoding="utf-8")
                text_in = processor.apply_chat_template(
                    messages(ocr_txt_prompt(prompt, text, processor.tokenizer, args.max_ocr_tokens)), add_generation_prompt=True)
            inputs = processor(text=text_in, images=[img], size={"longest_edge": args.longest_edge}, return_tensors="pt")
            inputs["pixel_values"] = inputs["pixel_values"].to(dtype)
            inputs = inputs.to(args.device)

            def generate():
                with torch.inference_mode():
                    return model.generate(**inputs, max_new_tokens=args.max_tokens, do_sample=False, num_beams=1)

            seq, peak_gb = run_with_peak_memory(args.device, generate)
            new = seq[0, inputs["input_ids"].shape[1]:].cpu()
            text = processor.tokenizer.decode(new, skip_special_tokens=True)
            (out / "raw" / f"{p.stem}.txt").write_text(text)
            parsed, err = parse_output(text)
            if parsed is not None:
                (out / f"{p.stem}.json").write_text(json.dumps(parsed, indent=4, ensure_ascii=False) + "\n")
            hit = len(new) >= args.max_tokens and int(new[-1]) != eos
            if hit:
                err = "hit max_tokens" + (f"; {err}" if err else "")
            dt = time.time() - t0
            n_img = int((inputs["input_ids"] == processor.image_token_id).sum())
            tw.writerow([p.stem, f"{dt:.2f}", f"{img.size[0]}x{img.size[1]}", n_img, inputs["input_ids"].shape[1],
                         len(new), hit, f"{peak_gb:.2f}", parsed is not None, err or ""])
            tf.flush()
            print(f"[{n}/{len(todo)}] {p.stem} {dt:.1f}s out={len(new)} valid={parsed is not None} {err or ''}", flush=True)


if __name__ == "__main__":
    main()
