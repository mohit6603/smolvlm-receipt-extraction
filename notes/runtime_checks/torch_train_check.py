"""PyTorch MPS training check: answer-only loss vs fp32 CPU reference, overfit 1 example, save/reload."""
import json
import sys
import time

import torch
from PIL import Image, ImageOps
from transformers import AutoModelForImageTextToText, AutoProcessor

ROOT, MODE = sys.argv[1], sys.argv[2]  # MODE: full | lora
NAME = "receipt5"
MODEL = f"{ROOT}/models/SmolVLM-256M-Instruct"
SP = sys.argv[3]
PROMPT = open(f"{ROOT}/src/prompt_short.txt").read().strip()
label = json.load(open(f"{ROOT}/train/receipt_labeled_text/{NAME}.json"))
ANSWER = json.dumps(label, ensure_ascii=False, separators=(",", ":"))
img = ImageOps.exif_transpose(Image.open(f"{ROOT}/train/receipt_images/{NAME}.jpg")).convert("RGB")

proc = AutoProcessor.from_pretrained(MODEL, backend="pil")
user = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
full = proc.apply_chat_template(user + [{"role": "assistant", "content": [{"type": "text", "text": " " + ANSWER}]}])
prefix = proc.apply_chat_template(user, add_generation_prompt=True)
print("full text tail:", repr(full[-40:]))
enc = proc(text=full, images=[img], return_tensors="pt")
penc = proc(text=prefix, images=[img], return_tensors="pt")
ids, pids = enc["input_ids"][0], penc["input_ids"][0]
assert torch.equal(ids[: len(pids)], pids), "prefix tokens are not a prefix of the full tokens"
labels = ids.clone()
labels[: len(pids)] = -100
eou = proc.tokenizer.convert_tokens_to_ids("<end_of_utterance>")
last = (ids == eou).nonzero()[-1].item()
labels[last + 1:] = -100  # nothing after the final <end_of_utterance>
print("answer tokens:", repr(proc.tokenizer.decode(ids[labels != -100][:6])), "...",
      repr(proc.tokenizer.decode(ids[labels != -100][-3:])), int((labels != -100).sum()))
batch = {k: v for k, v in enc.items()}
batch["labels"] = labels[None]

dev = "mps"
model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.float32)
if MODE == "full":
    for p in model.model.vision_model.parameters():
        p.requires_grad = False
else:
    from peft import LoraConfig, get_peft_model
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0,
                                              target_modules=r".*text_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"))
model.to(dev)
n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"{MODE}: trainable {n_tr / 1e6:.2f} M of {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")
b = {k: v.to(dev) for k, v in batch.items()}


def loss_now(m, autocast=True):
    m.eval()
    with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16, enabled=autocast):
        return m(**b).loss.item()


print(f"step 0 loss: fp32 MPS {loss_now(model, False):.4f}, autocast bf16 MPS {loss_now(model):.4f} (CPU fp32 reference 1.0343)")
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4 if MODE == "lora" else 2e-5)
torch.mps.synchronize()
t0 = time.time()
for step in range(15):
    model.train()
    with torch.autocast(dev, dtype=torch.bfloat16):
        loss = model(**b).loss
    loss.backward()
    opt.step()
    opt.zero_grad()
    if step % 5 == 4:
        print(f"  step {step + 1} train loss {loss.item():.4f}")
torch.mps.synchronize()
print(f"{(time.time() - t0) / 15:.2f} s/step, MPS driver memory {torch.mps.driver_allocated_memory() / 1e9:.2f} GB")
after = loss_now(model)
print(f"loss after 15 steps: {after:.4f}")

out = f"{SP}/ckpt_{MODE}"
model.save_pretrained(out)
del model
torch.mps.empty_cache()
base = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.float32)
if MODE == "full":
    m2 = AutoModelForImageTextToText.from_pretrained(out, dtype=torch.float32).to(dev)
else:
    from peft import PeftModel
    m2 = PeftModel.from_pretrained(base, out).to(dev)
print(f"reloaded loss: {loss_now(m2):.4f} (should equal {after:.4f})")
