# Runtime decision (Phase 0)

**Decision: PyTorch + transformers on the Apple GPU (MPS), bf16 for inference.**
mlx-vlm 0.7.11 runs the model correctly, but its trainer does not fine-tune it correctly.
The brief says to use mlx-vlm only if both work, so every run (dev100 and test) uses PyTorch.

Versions: torch 2.15.0, transformers 5.22.2, peft 0.21.2, Python 3.13.13, macOS 27.2, Apple M5, 16 GB.

## 1. Inference: both runtimes agree

Script: `notes/runtime_checks/parity_infer.py` (receipt5, short prompt, 400 tokens).

| | max logit difference vs fp32 CPU | top-5 next tokens | time |
|---|---|---|---|
| transformers fp32, CPU (reference) | 0 | same | 11.7 s |
| transformers bf16, MPS | 0.59 | same | 3.8 s |
| mlx-vlm bf16, Apple GPU | 0.48 | same | 3.0 s, 1.2 GB peak |

- The chat prompt and the 644 input tokens are identical in both runtimes.
- The greedy texts drift apart after about 100 tokens. This is normal bf16 rounding; the two bf16 runs are as close
  to each other as each is to fp32.

## 2. Fine-tuning: the mlx-vlm trainer drops the causal mask

Script: `notes/runtime_checks/parity_loss.py`. Answer-only loss of the label JSON, base weights, identical tokens and pixels.

| | receipt5 | receipt9 |
|---|---|---|
| (A) mlx-vlm trainer code (`VisionDataset` → `collate_vlm_batch` → `vlm_sft_loss`) | 3.669 | 2.730 |
| (B) the same mlx-vlm model, called with `mask=None` (causal) | 1.030 | 1.520 |
| (C) transformers fp32, CPU | 1.034 | 1.517 |

The real command line gives the same wrong value. `mlx_vlm.train --train-type full --train-on-completions`
with learning rate 1e-9 on receipt5 reports val loss 3.343 and token accuracy 0.33. The correct values are 1.03 and 0.78.

**Cause.**
- `trainer/vlm/sft/runtime.py::_forward_vlm` calls `model(input_ids, pixel_values, attention_mask)`.
- For Idefics3/SmolVLM, the third argument is `mask`, and `models/idefics3/language.py` builds the causal mask only
  when `mask is None`.
- So the 2-D padding mask (all ones) is passed straight to `mx.fast.scaled_dot_product_attention`. Every token can
  then attend to future tokens.
- Training this way teaches the model to read the next token from the input. That does not work at inference time.

Two more findings:
- `--train-type full` unfreezes 100% of the parameters, vision encoder included (`prepare_model_for_training` calls
  `model.unfreeze()`). The brief's main option, full fine-tuning with a frozen vision encoder, is not offered by the CLI.
- The default `max_seq_length` is 2048. The longest train example is about 1,800 tokens at longest edge 2048, so
  higher resolutions would be cut off.

A custom MLX training loop could work around the mask bug, (B) shows the model itself is fine.
But that would no longer be "the mlx-vlm trainer works", so I followed the brief's fallback.

## 3. PyTorch + transformers on MPS: verified

Script: `notes/runtime_checks/torch_train_check.py`, and a same-batch check.

- Answer-only loss on identical batches: CPU fp32 0.9847 / 1.4764, MPS fp32 0.9847 / 1.4764,
  MPS bf16 autocast 0.9824 / 1.4739 (receipt5 / receipt9).
- Overfitting one receipt for 15 steps:
  - full fine-tune of language model + connector, vision frozen: 170.05 M trainable, loss 1.00 → 0.04,
    1.67 s/step, 7.1 GB MPS driver memory;
  - LoRA r=16 on the language model: 4.88 M trainable, loss 1.00 → 0.41, 1.48 s/step, 6.1 GB.
- Save and reload in a fresh model reproduces the trained loss exactly in both cases.
- Greedy decoding is repeatable: two runs of receipt5 and receipt10 give byte-identical raw text
  (`outputs/smoke_prompt_short`, `outputs/smoke_repeat`).

## Settings that follow from this

- The image processor uses the **PIL backend** (LANCZOS, as in `preprocessor_config.json`).
  transformers 5 defaults to a torchvision backend whose pixels differ by up to 0.118 (about 15 grey levels).
  mlx-vlm also uses PIL. Training and inference share `src/common.py::load_processor`.
- Training: fp32 master weights with bf16 autocast (pure bf16 weights would lose small AdamW updates).
  Inference: bf16 weights.
- The answer text is the compact label JSON, without a leading space. The chat template already writes
  `Assistant: ` before it, and the loss covers the answer tokens up to and including `<end_of_utterance>`.
