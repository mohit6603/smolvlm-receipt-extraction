# Final configuration (frozen 2026-11-13, before the test run)

Everything below was chosen on dev100 only. Nothing in this file may change after the test run.
If a test rerun is ever needed, the README must say so and why.

## Model

| Item | Value |
|---|---|
| Base model | `HuggingFaceTB/SmolVLM-256M-Instruct`, revision `7e3e67edbbed1bf9888184d9df282b700a323964` |
| Base weights sha256 (`model.safetensors`) | `74dea5904032e5ae99a2e0eef5179e6ac0f1dedc3ab0c7c2a5d4d387c843203e` (matches the Hub's LFS record) |
| Fine-tuned model | `models/ft/full_v1_2560/epoch3/` (not in git: 1.0 GB; keep this folder) |
| Fine-tuned weights sha256 (`model.safetensors`) | `3b44366bde8dc9e8d736df086a8219b2c9fea07e211f8f6c9763a5d274338f5f` |
| Fine-tuned `config.json` sha256 | `d8167eff087677675cc0d7f14726c573441c8f7c1bc7a922c28771af85754605` |

How it was trained (`models/ft/full_v1_2560/train_config.json`, `train_log.csv`):
- **Method**: full fine-tuning of the language model and the connector (170 M weights). The vision encoder is frozen.
- **Data**: 498 train receipts (train − dev100 − receipt443/729/796), one example each.
- **Target**: the compact label JSON. The loss is on the answer tokens only.
- **Optimizer**: AdamW, lr 2e-5, no weight decay. Linear warmup over 10 steps from lr/10, then cosine decay to lr/10.
  Batch 1 with 4 examples per optimizer step, gradient clipping 1.0.
- **Length and precision**: 3 epochs, seed 0. fp32 weights with bf16 autocast.
- **Images**: longest edge 2560.
- **Epoch choice**: epoch 3, chosen by dev100 overall accuracy. Validation loss after epoch 3: 0.1203.

## Inference

| Item | Value |
|---|---|
| Prompt | `src/prompt_short.txt`: "Extract the information from this receipt as one JSON object with the keys company, date, address, tax_number, line_items, total, tax_amount, service_charge." |
| Prompt sha256 (stripped text) | `c9570f57176bc67dcce84897ccd9c4cb4f2fbd2ac523e4296e635204a8c0d894` |
| Chat format | `processor.apply_chat_template` with one image and the prompt, generation prompt added |
| Image loading | EXIF rotation, RGB, original size; no pre-shrinking |
| Resolution | processor `size.longest_edge` = **2560**, PIL backend (LANCZOS), 512×512 tiles + 1 global image (median 16 tiles = 1,024 image tokens, max 21 tiles) |
| Max new tokens | 934 (1.5 × the longest train label, 623 tokens) |
| Decoding | greedy: `do_sample=False`, `num_beams=1` |
| Precision | bf16 weights, not quantized |
| Output check | one JSON object; markdown code fences may be stripped; nothing repaired; keys must be among the 8 (items: among the 4); missing keys become null; invalid answers get no `.json` and score 0 on every field |
| Cleanup | rules 1–5 in `src/run_model.py::clean_values` (null string, amount formatting, tax-number label, bracketed registration number, "@ price" and "##" in item names); checked against all 600 train labels by `src/check_cleanup.py` |
| Runtime | PyTorch 2.15.0 + transformers 5.22.2 on the Apple GPU (MPS), Python 3.13.13, macOS 27.2, Apple M5, 16 GB |
| Scoring | `src/evaluate.py`, a byte-identical copy of the earlier project's scorer (sha256 `4ef9a045fa5d5424aa9702823e5a48d5b6996c8a979e366c8ed339922fc079fd`) |

Code at freeze: git commit `39249fd`.
- `src/run_model.py` sha256 `1bc7eb0350618b7da4dec5d5813d7e45f69c36f43b7c8c29eb9b536de345d569`
- `src/common.py` sha256 `07987cd01655c95f7cc6fe1065b8fc8e77dbc80823117759cc6c506e8cac9b14`

This is the same runtime and code that produced the dev100 result below.

## dev100 result of this configuration

From `results/dev100_ft_full_v1_2560_ep3/summary.csv`:

| Metric | Value |
|---|---|
| Overall accuracy | 80.00% |
| Exact accuracy | 77.43% |
| 95%-similar | 84.14% |
| Line-item F1 | 40.43% |
| All 8 fields right | 10.00% |
| Valid JSON | 98.00% |
| Time | 2.29 s per receipt |
| Peak memory | 2.57 GB (MPS driver) |

The 90% target is not reached on dev100. dev100 was used for 9 checkpoint and setting choices,
so the test result is expected to be somewhat lower.

## Test run plan (Phase 4, once)

```bash
# 1. Inference on all 370 test receipts (labels are not read)
caffeinate -i -s .venv/bin/python src/run_model.py --split test --run test_smol_full_2560 \
    --model models/ft/full_v1_2560/epoch3 --longest-edge 2560
# 2. First opening of the test labels: schema check
.venv/bin/python src/check_data.py --test-labels
# 3. Score and 95% ranges (20,000 bootstrap resamples)
.venv/bin/python src/evaluate.py --split test --run test_smol_full_2560
.venv/bin/python src/bootstrap.py --run test_smol_full_2560
# 4. CPU-only speed on the first 10 test receipts (same settings, --device cpu)
caffeinate -i -s .venv/bin/python src/run_model.py --split test --limit 10 --run test_smol_full_2560_cpu10 \
    --model models/ft/full_v1_2560/epoch3 --longest-edge 2560 --device cpu
```
