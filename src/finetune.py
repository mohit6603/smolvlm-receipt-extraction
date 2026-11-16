"""Fine-tuning of SmolVLM-256M-Instruct, or of another SmolVLM base model given with --base-model
(PyTorch + transformers + PEFT on the Apple GPU via MPS).

Usage (from the project folder, after src/make_finetune_data.py):
    caffeinate -i .venv/bin/python src/finetune.py --out models/ft/lora_v1
    caffeinate -i .venv/bin/python src/finetune.py --out models/ft/lora_v1 --resume    # continue after a stop
    caffeinate -i .venv/bin/python src/finetune.py --out models/ft/full_v1 --method full --train-vision --lr 2e-5
    caffeinate -i .venv/bin/python src/finetune.py --out models/ft/full500 --base-model models/SmolVLM-500M-Instruct \
        --method full --train-vision --grad-checkpoint --optimizer adafactor --lr 1e-3

What is trained:
    --method lora (default): LoRA adapters on every linear layer of the language model (q, k, v, o, gate, up and
        down projections in all 30 layers). The vision encoder, the connector and the base weights stay frozen.
    --method full: all weights of the language model and the connector. The vision encoder stays frozen unless
        --train-vision is given.
Loss: cross-entropy on the answer tokens only (the label JSON and its <end_of_utterance>), not on the image or prompt.
Precision: fp32 weights with bf16 autocast. Batch size 1, --grad-accum examples per optimizer step, gradient clipping 1.0.
Optimizer: AdamW (default) or, with --optimizer adafactor, torch's Adafactor, which keeps almost no optimizer state
(the 500M model only fits in memory this way). Adafactor's lr is a relative step, a fraction of each weight's size
per step, not an absolute step like AdamW's. Both: no weight decay.
Schedule (as in the Qwen3-VL-4B project): linear warmup from lr/10 to lr over --warmup optimizer steps, then cosine
decay to lr/10 at the end of the last epoch.

Writes <out>/:
    train_config.json   every setting, the seed, versions and data sizes
    train_log.csv       kind, epoch, step, loss, lr, elapsed_s, mps_gb: one "train" row per optimizer step (mean loss
                        of its examples) and one "val" row before training and after every epoch (99 validation receipts)
    epoch1/, epoch2/... the model after each epoch: a LoRA adapter (load with src/run_model.py --adapter <out>/epochN)
                        or, with --method full, the whole model in fp32 (load with src/run_model.py --model <out>/epochN)
    last/               safety copy every --save-every optimizer steps: weights, optimizer state and position (--resume)
"""
import argparse
import csv
import json
import math
import os
import platform
import random
import sys
import time
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# Memory: one step needs at most 5.7 GB (17-tile receipt), but PyTorch's MPS cache keeps every freed block, grows with
# each new input size and by default may reach 1.7 x the GPU's recommended size (20 GiB on a 16 GB Mac), which made
# macOS swap. The cache is emptied after every receipt, and the cap is 0.8 x the recommended size (9.5 GiB here),
# so too much memory gives a clear error instead of swapping. The low watermark (default 1.4) must not exceed the cap.
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.8")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.6")
import torch  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BASE_MODEL, ROOT, load_image, load_processor, messages, sha256_file  # noqa: E402

TARGET_MODULES = r".*text_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
DEVICE = "mps"


class ReceiptData(Dataset):
    """finetune/<split>.jsonl -> model inputs with labels (-100 everywhere except the answer tokens)."""

    def __init__(self, path, longest_edge, base_model=BASE_MODEL):
        self.rows = [json.loads(line) for line in open(path, encoding="utf-8")]
        self.longest_edge = longest_edge
        self.base_model = base_model  # its processor (tokenizer, chat template, image processor) builds the inputs
        self.proc = None  # created inside each data-loader worker

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self.proc is None:
            self.proc = load_processor(self.base_model)
        r = self.rows[i]
        text = self.proc.apply_chat_template(messages(r["prompt"], r["answer"]))
        enc = self.proc(text=text, images=[load_image(ROOT / r["image"])], size={"longest_edge": self.longest_edge},
                        return_tensors="pt")
        ids = enc["input_ids"][0]
        tail = self.proc.tokenizer(" " + r["answer"] + "<end_of_utterance>\n", add_special_tokens=False,
                                   return_tensors="pt")["input_ids"][0]
        if not torch.equal(ids[-len(tail):], tail):
            raise ValueError(f"{r['name']}: the answer tokens are not at the end of the chat text")
        labels = torch.full_like(ids, -100)
        labels[len(ids) - len(tail):-1] = tail[:-1]  # answer + <end_of_utterance>, not the final newline
        enc["labels"] = labels[None]
        return dict(enc)


def first(batch):
    return batch[0]


def lr_at(step, args, total):
    """Learning rate for optimizer step `step` (0-based)."""
    low = args.lr / 10
    if step < args.warmup:
        return low + (args.lr - low) * step / args.warmup
    t = (step - args.warmup) / max(1, total - args.warmup)
    return low + 0.5 * (args.lr - low) * (1 + math.cos(math.pi * min(1.0, t)))


def to_device(batch):
    return {k: v.to(DEVICE) for k, v in batch.items()}


def answer_loss(model, batch):
    """Mean cross-entropy over the answer tokens, the same value as model(**batch).loss.
    LoRA runs use the transformers loss. Full fine-tuning computes vocabulary scores (logits) only at the answer
    positions instead of at every position (up to about 1,900), which saves about 0.7 GB at longest edge 2560."""
    if hasattr(model, "peft_config"):
        return model(**batch).loss
    labels = batch["labels"][0, 1:]
    inputs = {k: v for k, v in batch.items() if k != "labels"}
    hidden = model.model(**inputs).last_hidden_state[0, :-1]
    keep = labels != -100
    logits = model.lm_head(hidden[keep]).float()
    return torch.nn.functional.cross_entropy(logits, labels[keep])


def chunk_vision(model, chunk):
    """Run the vision encoder on at most `chunk` tiles at a time. The tiles of a receipt are independent in the
    encoder, so the result is the same up to floating-point rounding; the peak memory of 21-tile receipts is lower
    (the attention scores of all tiles are not held at once). For --method full only."""
    from transformers.modeling_outputs import BaseModelOutput

    vision = model.model.vision_model
    original = vision.forward

    def forward(pixel_values, patch_attention_mask=None, **kwargs):
        n = pixel_values.shape[0]
        if n <= chunk:
            return original(pixel_values, patch_attention_mask=patch_attention_mask, **kwargs)
        parts = []
        for i in range(0, n, chunk):
            mask = patch_attention_mask[i:i + chunk] if patch_attention_mask is not None else None
            parts.append(original(pixel_values[i:i + chunk], patch_attention_mask=mask, **kwargs).last_hidden_state)
        return BaseModelOutput(last_hidden_state=torch.cat(parts, 0))

    vision.forward = forward


def val_loss(model, data):
    """Mean of the per-receipt answer losses on the validation receipts."""
    model.eval()
    losses = []
    with torch.no_grad(), torch.autocast(DEVICE, dtype=torch.bfloat16):
        for batch in DataLoader(data, batch_size=1, collate_fn=first, num_workers=2):
            losses.append(answer_loss(model, to_device(batch)).item())
            torch.mps.empty_cache()
    model.train()
    return sum(losses) / len(losses)


def save(model, path, base_model=BASE_MODEL):
    if hasattr(model, "peft_config"):
        model.peft_config["default"].base_model_name_or_path = base_model  # relative path, no local folder names
    model.save_pretrained(path)  # LoRA: the adapter only; full: the whole model (fp32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output folder, e.g. models/ft/lora_v1")
    ap.add_argument("--base-model", default=BASE_MODEL,
                    help="base model folder; its processor (tokenizer, chat template, image processor) builds the inputs")
    ap.add_argument("--train", default="finetune/train.jsonl")
    ap.add_argument("--val", default="finetune/val.jsonl")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--method", choices=["lora", "full"], default="lora")
    ap.add_argument("--train-vision", action="store_true", help="with --method full: also train the vision encoder")
    ap.add_argument("--grad-checkpoint", action="store_true",
                    help="with --method full: recompute activations in the backward pass (needed with --train-vision "
                         "to stay under the memory cap: 7.4 GB peak instead of out of memory, about 2.5x slower)")
    ap.add_argument("--vision-chunk", type=int, default=0,
                    help="with --method full: run the vision encoder on at most this many tiles at a time (0 = all "
                         "tiles of a receipt at once); same result up to floating-point rounding, lower peak memory")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--optimizer", choices=["adamw", "adafactor"], default="adamw",
                    help="adafactor keeps almost no optimizer state (the 500M model only fits this way); its lr is a "
                         "relative step, a fraction of each weight's size, not an absolute step like AdamW's")
    ap.add_argument("--warmup", type=int, default=10, help="optimizer steps of linear warmup")
    ap.add_argument("--grad-accum", type=int, default=4, help="examples per optimizer step")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--lora-dropout", type=float, default=0.0)
    ap.add_argument("--longest-edge", type=int, default=2048, help="processor resize target, same as inference")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=25, help="optimizer steps between safety copies")
    ap.add_argument("--max-steps", type=int, help="stop after this many optimizer steps (quick check only)")
    ap.add_argument("--val-limit", type=int, help="use only the first N validation receipts (quick check only)")
    ap.add_argument("--resume", action="store_true", help="continue from <out>/last")
    args = ap.parse_args()
    if (args.train_vision or args.grad_checkpoint or args.vision_chunk) and args.method != "full":
        ap.error("--train-vision, --grad-checkpoint and --vision-chunk need --method full")
    if args.method == "full":  # LoRA settings do not apply
        args.lora_rank = args.lora_alpha = args.lora_dropout = None

    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText
    import transformers

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    train_data = ReceiptData(ROOT / args.train, args.longest_edge, args.base_model)
    val_data = ReceiptData(ROOT / args.val, args.longest_edge, args.base_model)
    if args.val_limit:
        val_data.rows = val_data.rows[: args.val_limit]
    n = len(train_data)
    steps_per_epoch = math.ceil(n / args.grad_accum)
    total = steps_per_epoch * args.epochs

    cfg = {k: v for k, v in vars(args).items() if k != "resume"}
    cfg.update({
        "base_model": args.base_model,
        "base_model_sha256": sha256_file(ROOT / args.base_model / "model.safetensors"),
        "target_modules": TARGET_MODULES if args.method == "lora" else None,
        "trained": {"lora": "LoRA on the language model; vision encoder, connector, base frozen",
                    "full": "language model and connector" + (" and vision encoder" if args.train_vision
                                                              else "; vision encoder frozen")}[args.method],
        "loss": "cross-entropy on answer tokens only", "precision": "fp32 weights, bf16 autocast", "batch_size": 1,
        "optimizer": {"adamw": "AdamW, weight_decay 0, grad clip 1.0",
                      "adafactor": "torch.optim.Adafactor (relative step = lr, beta2_decay -0.8, eps (None, 1e-3), "
                                   "clipping d 1.0, no momentum), weight_decay 0, grad clip 1.0"}[args.optimizer],
        "schedule": "linear warmup lr/10 -> lr, cosine decay to lr/10",
        "mps_memory": "cache emptied after every receipt; PYTORCH_MPS_HIGH_WATERMARK_RATIO="
                      + os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] + ", PYTORCH_MPS_LOW_WATERMARK_RATIO="
                      + os.environ["PYTORCH_MPS_LOW_WATERMARK_RATIO"],
        "train_examples": n, "val_examples": len(val_data), "steps_per_epoch": steps_per_epoch, "total_steps": total,
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__, "peft": version("peft")},
        "machine": platform.platform(),
    })
    cfg_path = out / "train_config.json"
    state = json.loads((out / "last" / "state.json").read_text()) if args.resume else \
        {"epoch": 1, "examples_done": 0, "step": 0, "elapsed_s": 0.0}
    if args.resume:
        old = json.loads(cfg_path.read_text())
        # The memory cap (mps_memory) may change on resume: it decides when memory is refused, not what is computed.
        changed = [k for k in cfg if old.get(k) != cfg[k] and k not in ("max_steps", "mps_memory")]
        if changed:
            raise SystemExit(f"settings differ from {cfg_path} in {changed}; cannot resume")
        if old.get("mps_memory") != cfg["mps_memory"]:
            cfg["mps_memory_history"] = old.get("mps_memory_history", []) + [
                f"{old['mps_memory']} until step {state['step']}"]
        # Drop log rows written after the safety copy we resume from (they were not kept).
        rows = list(csv.reader(open(out / "train_log.csv")))
        kept = [rows[0]] + [r for r in rows[1:] if int(r[2]) <= state["step"]]
        with open(out / "train_log.csv", "w", newline="") as fh:
            csv.writer(fh).writerows(kept)
        print(f"resuming at step {state['step']}; dropped {len(rows) - len(kept)} log rows after it", flush=True)
    elif (out / "train_log.csv").exists():
        raise SystemExit(f"{out} already has a training run; use --resume or a new --out")
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
    if args.method == "full":
        model = AutoModelForImageTextToText.from_pretrained(out / "last" if args.resume else ROOT / args.base_model,
                                                            dtype=torch.float32)
        model.requires_grad_(True)
        if not args.train_vision:
            model.model.vision_model.requires_grad_(False)
        if args.grad_checkpoint:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if args.vision_chunk:
            chunk_vision(model, args.vision_chunk)
    else:
        base = AutoModelForImageTextToText.from_pretrained(ROOT / args.base_model, dtype=torch.float32)
        if args.resume:
            model = PeftModel.from_pretrained(base, out / "last", is_trainable=True)
        else:
            lora = LoraConfig(r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                              target_modules=TARGET_MODULES)
            model = get_peft_model(base, lora)
    model.to(DEVICE).train()
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable parameters: {sum(p.numel() for p in params) / 1e6:.2f} M; "
          f"{n} examples, {steps_per_epoch} steps per epoch, {total} steps", flush=True)
    opt = {"adamw": torch.optim.AdamW, "adafactor": torch.optim.Adafactor}[args.optimizer](
        params, lr=args.lr, weight_decay=0.0)
    if args.resume:
        opt.load_state_dict(torch.load(out / "last" / "optimizer.pt", map_location=DEVICE))

    log_path = out / "train_log.csv"
    new_log = not log_path.exists()
    log_fh = open(log_path, "a", newline="")
    log = csv.writer(log_fh)
    if new_log:
        log.writerow(["kind", "epoch", "step", "loss", "lr", "elapsed_s", "mps_gb"])
    t0 = time.time() - state["elapsed_s"]

    def write(kind, epoch, step, loss, lr):
        log.writerow([kind, epoch, step, f"{loss:.5f}", f"{lr:.3e}", f"{time.time() - t0:.0f}",
                      f"{torch.mps.driver_allocated_memory() / 1e9:.2f}"])
        log_fh.flush()

    def checkpoint(epoch, done, step):
        save(model, out / "last", args.base_model)
        torch.save(opt.state_dict(), out / "last" / "optimizer.pt")
        (out / "last" / "state.json").write_text(json.dumps(
            {"epoch": epoch, "examples_done": done, "step": step, "elapsed_s": time.time() - t0}))

    step = state["step"]
    if step == 0 and state["examples_done"] == 0:
        v = val_loss(model, val_data)
        write("val", 0, 0, v, 0.0)
        print(f"validation loss before training: {v:.4f}", flush=True)

    for epoch in range(state["epoch"], args.epochs + 1):
        order = list(range(n))
        random.Random(args.seed + epoch).shuffle(order)
        start = state["examples_done"] if epoch == state["epoch"] else 0
        losses = []
        loader = DataLoader(train_data, sampler=order[start:], batch_size=1, collate_fn=first, num_workers=2)
        for i, batch in enumerate(loader, start=start):
            group = min(args.grad_accum, n - (i // args.grad_accum) * args.grad_accum)
            with torch.autocast(DEVICE, dtype=torch.bfloat16):
                loss = answer_loss(model, to_device(batch))
            (loss / group).backward()
            losses.append(loss.item())
            del loss, batch
            torch.mps.empty_cache()  # give unused cached blocks back to macOS (see the note at the top)
            if (i + 1) % args.grad_accum and i + 1 < n:
                continue
            lr = lr_at(step, args, total)
            for g in opt.param_groups:
                g["lr"] = lr
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            write("train", epoch, step, sum(losses) / len(losses), lr)
            if step % 10 == 0:
                print(f"epoch {epoch} step {step}/{total} loss {sum(losses) / len(losses):.4f} lr {lr:.2e} "
                      f"{time.time() - t0:.0f}s", flush=True)
            losses = []
            if step % args.save_every == 0:
                checkpoint(epoch, i + 1, step)
            if args.max_steps and step >= args.max_steps:
                checkpoint(epoch, i + 1, step)
                print(f"stopped after --max-steps {args.max_steps}", flush=True)
                return
        save(model, out / f"epoch{epoch}", args.base_model)
        checkpoint(epoch + 1, 0, step)
        v = val_loss(model, val_data)
        write("val", epoch, step, v, 0.0)
        print(f"epoch {epoch} done: validation loss {v:.4f}, saved {args.out}/epoch{epoch}", flush=True)


if __name__ == "__main__":
    main()
