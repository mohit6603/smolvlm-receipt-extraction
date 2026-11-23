# Final configuration, round 5 (frozen 2026-11-24, before the fifth test run)

Everything below was chosen on dev100 only, by the rule fixed in `notes/round5_plan.md` before any round-5 score.
Nothing in this file may change after the test run. The round-1 to round-4 files are not changed; their test results
stay in the README as they are.

**Why there is a round 5.** Round 4 (ML Kit OCR lines with boxes in the prompt) was no better than round 2 on the test
split. The user said the OCR was not used the way they meant and gave their own OCR text (`ocr_dataset/`, RapidOCR,
one receipt row per line). Their design: OCR text + image + prompt -> SmolVLM-256M -> JSON. This is a **fifth test
run, on the same 360 test receipts as round 4** (`splits/test360.txt`; the 10 in `splits/test_manual10.txt` stay aside for the user's
manual testing); the README reports all five. What was seen of the test split before this round is listed in
`notes/round5_plan.md`; nothing more was seen since.

## Model

| Item | Value |
|---|---|
| Base model | `HuggingFaceTB/SmolVLM-256M-Instruct`, revision `7e3e67edbbed1bf9888184d9df282b700a323964` |
| Base weights sha256 (`model.safetensors`) | `74dea5904032e5ae99a2e0eef5179e6ac0f1dedc3ab0c7c2a5d4d387c843203e` |
| Fine-tuned model | `models/ft/full256_rapidocr_2560_5ep/epoch4/` (not in git: 1.0 GB; keep this folder) |
| Fine-tuned weights sha256 (`model.safetensors`) | `4df1ef2a21c2e43b8abf351df5f1de6850d5ffcd1aee634408d506d95aa276c5` |
| Fine-tuned `config.json` sha256 | `d8167eff087677675cc0d7f14726c573441c8f7c1bc7a922c28771af85754605` |

How it was trained (`models/ft/full256_rapidocr_2560_5ep/train_config.json`, `train_log.csv`):
- **Change from round 4**: the prompt starts with the user's RapidOCR row text (`ocr_dataset/train/<name>.txt`) instead of
  the ML Kit lines and boxes.
- **Same as rounds 2 and 4**: SmolVLM-256M, full fine-tune including the vision encoder (8 tiles at a time), AdamW lr
  2e-5, gradient checkpointing, the same 498 training receipts, loss on the answer tokens only, 5-epoch cosine
  schedule with 10 warmup steps, 4 examples per optimizer step, gradient clipping 1.0, seed 0, fp32 weights with bf16
  autocast, longest edge 2560, MPS cap 1.0. Training data: `finetune_ocr5/` (`src/make_finetune_data.py
  --ocr-txt-dir ocr_dataset/train --out finetune_ocr5`).
- **Training time**: 5.2 h on the Apple GPU (round 4: 6.6 h).
- **Epoch choice**: epoch 4, by the fixed rule: the best dev100 overall accuracy of epochs 3, 4 and 5; a tie
  goes to the lower validation loss.

| Epoch | Validation loss | dev100 overall | Exact | Line-item F1 | Valid JSON |
|---|---|---|---|---|---|
| 1 | 0.0875 | not scored | | | |
| 2 | 0.0700 | not scored | | | |
| 3 | 0.0639 | 89.57% | 86.57% | 63.41% | 98.00% |
| **4** | **0.0636** | **92.00%** | **88.14%** | **63.51%** | **99.00%** |
| 5 | 0.0655 | 90.29% | 87.29% | 65.40% | 98.00% |

## Inference

| Item | Value |
|---|---|
| OCR | the user's RapidOCR text (`ocr_dataset/test/<name>.txt` for the test split; `ocr_dataset/ocr_run.log`), used as given |
| Prompt | `src/common.py::ocr_txt_prompt`, format `ocr-rows-txt-v1`: the header "Text found by OCR, one row of the receipt per line (the OCR can be wrong):", the OCR text (trailing spaces and leading/trailing blank lines removed), a blank line, then `src/prompt_short.txt` ("Extract the information from this receipt as one JSON object with the keys company, date, address, tax_number, line_items, total, tax_amount, service_charge."). Rows cut from the bottom only above 3072 tokens |
| Chat format | `processor.apply_chat_template` with one image and the prompt, generation prompt added |
| Image loading | EXIF rotation, RGB, original size; no pre-shrinking |
| Resolution | processor `size.longest_edge` = **2560**, PIL backend (LANCZOS), 512×512 tiles + 1 global image |
| Max new tokens | 934 |
| Decoding | greedy: `do_sample=False`, `num_beams=1` |
| Precision | bf16 weights, not quantized |
| Output check | one JSON object; markdown code fences may be stripped; nothing repaired; keys must be among the 8 (items: among the 4); missing keys become null; invalid answers get no `.json` and score 0 on every field |
| Cleanup | rules 1–5 in `src/run_model.py::clean_values` |
| Scoring | `src/evaluate.py` (sha256 `4ef9a045fa5d5424aa9702823e5a48d5b6996c8a979e366c8ed339922fc079fd`, unchanged since round 1) |

Code checksums for this file:
- `src/run_model.py` sha256 `9f89479f733225c5be295b0f8ab978fbb47c9e8767398d8e58fad90d1e9126f6` (changed in round 5: `--ocr-txt-dir`; checked to give
  byte-identical answers without it and with `--ocr-dir`, see `notes/round5_plan.md`)
- `src/common.py` sha256 `ce4030e8d2eca0b41ac60b78e457bd7d9c1270fa1f38badcbbaeea9af048cc5d` (changed in round 5: `ocr_txt_prompt`)
- `src/make_finetune_data.py` sha256 `9880c21e1aed56f65ac33f94134b959311f19887f85567b5debf072725fe089c`
- `src/finetune.py` sha256 `1462463c743c45abd623d1f1390d886acbaa33ed44c62e4a073740210eea7e19`
- `src/compare_runs.py` sha256 `08df57523d51f0a79efe01a7d51f1aa7140e864463e7eb94d426adc9e371aec1`

## dev100 result of this configuration

From `results/dev100_ft_full256_rapidocr_2560_5ep_ep4/summary.csv`, with the round-2 (256M, no OCR) and round-4 (256M, ML Kit OCR)
models for comparison:

| Metric | Round 5 (256M + RapidOCR text, epoch 4) | Round 2 (256M) | Round 4 (256M + ML Kit) |
|---|---|---|---|
| Overall accuracy | **92.00%** | 87.86% | 90.29% |
| Exact accuracy | 88.14% | 84.43% | 88.14% |
| 95%-similar | 94.43% | 91.00% | 92.57% |
| Line-item F1 | 63.51% | 61.73% | 59.47% |
| All 8 fields right | 23.00% | 19.00% | 24.00% |
| Valid JSON | 99.00% | 99.00% | 100.00% |
| Time (model only, OCR not included) | 1.91 s per receipt | 1.69 s | 2.41 s |
| Peak memory | 2.61 GB (MPS driver) | 2.58 GB | 2.62 GB |

The 90% target is reached on dev100. dev100 has now been used to choose among 2 prompts and 24 fine-tuned
checkpoints (12 in round 1, 3 each in rounds 2 to 5), and for the OCR analyses that led to rounds 4 and 5, so the
test result is expected to be lower. In rounds 1–4 the test was 3.2, 1.6, 1.0 and 4.6 points below dev100. A guess
written before the test: 1 to 5 points below dev100.

## Test run plan (round 5, once)

Run by `notes/round5_scripts/round5_select_and_test.py` right after this file is committed (the chain is
`notes/round5_scripts/overnight_round5.sh`).

```bash
# 1. Inference on the 360 test receipts (not the 10 in splits/test_manual10.txt), with the user's OCR text
caffeinate -i -s .venv/bin/python src/run_model.py --split test --names-file splits/test360.txt --run test_smol_round5_rapidocr \
    --model models/ft/full256_rapidocr_2560_5ep/epoch4 --longest-edge 2560 --ocr-txt-dir ocr_dataset/test
# 2. Score and 95% ranges (20,000 bootstrap resamples), as before
.venv/bin/python src/evaluate.py --split test --names-file splits/test360.txt --run test_smol_round5_rapidocr
.venv/bin/python src/bootstrap.py --run test_smol_round5_rapidocr
# 3. Paired comparisons on the same 360 with round 4 and with rounds 2, 3 and 1 (scored on the 360 in round 4)
.venv/bin/python src/compare_runs.py --a test_smol_round4_ocr --b test_smol_round5_rapidocr --out results/test_smol_round5_rapidocr/compare_with_round4.csv
.venv/bin/python src/compare_runs.py --a test_smol_round4_ocr/same360_test_smol_round2_vision --b test_smol_round5_rapidocr --out results/test_smol_round5_rapidocr/compare_with_round2.csv
.venv/bin/python src/compare_runs.py --a test_smol_round4_ocr/same360_test_smol_round3_500m --b test_smol_round5_rapidocr --out results/test_smol_round5_rapidocr/compare_with_round3.csv
.venv/bin/python src/compare_runs.py --a test_smol_round4_ocr/same360_test_smol_full_2560 --b test_smol_round5_rapidocr --out results/test_smol_round5_rapidocr/compare_with_round1.csv
```
