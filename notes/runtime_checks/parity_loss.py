"""Loss parity: mlx-vlm trainer path vs mlx causal vs transformers fp32, answer-only loss on one train receipt."""
import json
import sys

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch

ROOT, NAME = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "receipt5")
MODEL = f"{ROOT}/models/SmolVLM-256M-Instruct"
PROMPT = open(f"{ROOT}/src/prompt_short.txt").read().strip()
label = json.load(open(f"{ROOT}/train/receipt_labeled_text/{NAME}.json"))
ANSWER = json.dumps(label, ensure_ascii=False, separators=(",", ":"))
IMG = f"{ROOT}/train/receipt_images/{NAME}.jpg"

# ---------- (A) mlx-vlm trainer path ----------
from mlx_vlm import load
from mlx_vlm.trainer.vlm.sft.dataset import VisionDataset
from mlx_vlm.trainer.vlm.sft.runtime import collate_vlm_batch, vlm_sft_loss

model, proc = load(MODEL)
rows = [{"messages": [{"role": "user", "content": PROMPT}, {"role": "assistant", "content": ANSWER}], "images": [IMG]}]
ds = VisionDataset(rows, model.config, proc, config={"train_on_completions": True})
s = ds[0]
ids = np.array(s["input_ids"])
cm = np.array(s["completion_mask"]).astype(bool)
tok = proc.tokenizer
print("trainer text tail:", repr(tok.decode(ids[-25:].tolist())))
print("completion starts at:", repr(tok.decode(ids[cm][:6].tolist())), "... ends:", repr(tok.decode(ids[cm][-4:].tolist())),
      f"({cm.sum()} completion tokens of {len(ids)})")
batch = collate_vlm_batch([s], max_seq_length=4096, image_token_id=model.config.image_token_index)
model.eval()
loss_a, metrics = vlm_sft_loss(model, batch, train_on_completions=True)
print(f"(A) mlx-vlm trainer loss: {loss_a.item():.4f}  token_acc {metrics['token_accuracy'].item():.3f}")

# ---------- (B) same model, same tokens, causal mask (mask=None) ----------
fid = batch["input_ids"]
kw = {k: v for k, v in batch.items() if k not in ("input_ids", "attention_mask", "completion_mask", "labels", "pixel_values")}
logits = model(fid[:, :-1], batch["pixel_values"], mask=None, **kw).logits.astype(mx.float32)
tgt = fid[:, 1:]
lm = mx.logical_and(batch["completion_mask"][:, 1:].astype(mx.bool_), batch["attention_mask"][:, 1:].astype(mx.bool_))
ce = nn.losses.cross_entropy(logits, tgt, reduction="none")
loss_b = (ce * lm).sum() / lm.sum()
acc_b = ((mx.argmax(logits, -1) == tgt) * lm).sum() / lm.sum()
print(f"(B) mlx causal loss:      {loss_b.item():.4f}  token_acc {acc_b.item():.3f}")

# ---------- (C) transformers fp32 CPU, PIL backend, same tokens and pixels ----------
from transformers import AutoModelForImageTextToText

hf = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.float32).eval()
t_ids = torch.tensor(np.array(fid)).long()
labels = t_ids.clone()
labels[torch.tensor(~np.array(batch["completion_mask"]).astype(bool))] = -100
pv = torch.tensor(np.array(batch["pixel_values"].astype(mx.float32)))
pam = torch.tensor(np.array(batch["pixel_attention_mask"])).bool() if "pixel_attention_mask" in batch else None
with torch.no_grad():
    out = hf(input_ids=t_ids, attention_mask=torch.ones_like(t_ids), pixel_values=pv, pixel_attention_mask=pam, labels=labels)
print(f"(C) transformers fp32:    {out.loss.item():.4f}")
