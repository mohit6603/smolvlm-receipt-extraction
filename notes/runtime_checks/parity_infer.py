"""Inference parity: transformers fp32 CPU (reference) vs transformers bf16 MPS vs mlx-vlm bf16, one receipt."""
import sys
import time

import numpy as np
import torch
from PIL import Image, ImageOps

ROOT = sys.argv[1]
NAME = sys.argv[2] if len(sys.argv) > 2 else "receipt5"
MODEL = f"{ROOT}/models/SmolVLM-256M-Instruct"
PROMPT = open(f"{ROOT}/src/prompt_short.txt").read().strip()
MAXTOK = 400
img = ImageOps.exif_transpose(Image.open(f"{ROOT}/train/receipt_images/{NAME}.jpg")).convert("RGB")

# ---------- transformers ----------
from transformers import AutoModelForImageTextToText, AutoProcessor

proc = AutoProcessor.from_pretrained(MODEL)
msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
chat = proc.apply_chat_template(msgs, add_generation_prompt=True)
enc = proc(text=chat, images=[img], return_tensors="pt")
hf_ids = enc["input_ids"][0].numpy()

res = {}
for dev, dt in [("cpu", torch.float32), ("mps", torch.bfloat16)]:
    m = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=dt).to(dev).eval()
    e = {k: (v.to(dev, dt) if v.is_floating_point() else v.to(dev)) for k, v in enc.items()}
    with torch.no_grad():
        logits = m(**e).logits[0, -1].float().cpu().numpy()
        t0 = time.time()
        out = m.generate(**e, max_new_tokens=MAXTOK, do_sample=False)
        dt_s = time.time() - t0
    text = proc.tokenizer.decode(out[0, e["input_ids"].shape[1]:], skip_special_tokens=True)
    res[f"hf_{dev}"] = (logits, text, dt_s, out.shape[1] - e["input_ids"].shape[1])
    del m

# ---------- mlx-vlm ----------
import mlx.core as mx
from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import prepare_inputs

model, mproc = load(MODEL)
mchat = apply_chat_template(mproc, model.config, PROMPT, num_images=1)
print("mlx chat == hf chat:", mchat == chat, repr(mchat[-60:]))
inp = prepare_inputs(mproc, images=[img], prompts=[mchat], image_token_index=model.config.image_token_index)
mx_ids = np.array(inp["input_ids"])[0]
print("input_ids identical:", mx_ids.shape == hf_ids.shape and bool((mx_ids == hf_ids).all()), mx_ids.shape, hf_ids.shape)
pv_hf = enc["pixel_values"].numpy()
pv_mx = np.array(inp["pixel_values"].astype(mx.float32))
print("pixel_values shapes", pv_hf.shape, pv_mx.shape, "max abs diff", float(np.abs(pv_hf - pv_mx).max()) if pv_hf.shape == pv_mx.shape else "n/a")
kw = {k: v for k, v in inp.items() if k not in ("input_ids", "pixel_values", "attention_mask")}
mlx_logits = np.array(model(inp["input_ids"], inp["pixel_values"], mask=None, **kw).logits[0, -1].astype(mx.float32)) \
    if hasattr(model(inp["input_ids"], inp["pixel_values"], **kw), "logits") else None
t0 = time.time()
g = generate(model, mproc, mchat, image=[img], max_tokens=MAXTOK, temperature=0.0, verbose=False)
res["mlx"] = (mlx_logits, g.text, time.time() - t0, g.generation_tokens)
print(f"mlx peak memory {g.peak_memory:.2f} GB, prompt tokens {g.prompt_tokens}")

ref = res["hf_cpu"][0]
for k, (lg, text, secs, ntok) in res.items():
    if lg is not None:
        top = np.argsort(-lg)[:5]
        print(f"{k:7s} logits max|diff| vs fp32 {np.abs(lg - ref).max():.3f}  top5 {top.tolist()}  ({secs:.1f}s, {ntok} tokens)")
    print(f"   text[:300]: {text[:300]!r}")
print("hf_mps text == hf_cpu text:", res["hf_mps"][1].strip() == res["hf_cpu"][1].strip())
print("mlx text == hf_cpu text:", res["mlx"][1].strip() == res["hf_cpu"][1].strip())
print("mlx text == hf_mps text:", res["mlx"][1].strip() == res["hf_mps"][1].strip())
