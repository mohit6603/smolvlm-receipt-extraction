# Final configuration, round 4 (frozen 2026-11-23, before the fourth test run)

Everything below was chosen on dev100 only, by the rule fixed in `notes/round4_plan.md` before any round-4 score.
Nothing in this file may change after the test run. The round-1 to round-3 files are not changed; their test results
stay in the README as they are.

**Why there is a round 4.** The user asked for their OCR + SmolVLM design: ML Kit OCR text with the position of each
line, the image and the prompt go into SmolVLM-256M (the 500M cannot be used in the app). This is a **fourth test run,
on 360 of the same 370 test receipts**: on 2026-11-23 at 20:47, while the dev100 scoring was running and before any
dev100 or test score of this round had been seen, the user asked to keep 10 test images aside for their own manual
testing. They are listed in `splits/test_manual10.txt`: the 7 the user had already copied to `new_receipts/` (receipt1,
3, 4, 7, 8, 12 and 16) and 3 drawn at random with seed 0 from the other 363 (receipt71, 567 and 611). The other 360
are in `splits/test360.txt`. The earlier test runs are scored again on the same 360, so the comparison stays like for
like; the README reports all four. What was seen of the test split before this round is listed in
`notes/round4_plan.md`; nothing more was seen since.

## Model

| Item | Value |
|---|---|
| Base model | `HuggingFaceTB/SmolVLM-256M-Instruct`, revision `7e3e67edbbed1bf9888184d9df282b700a323964` |
| Base weights sha256 (`model.safetensors`) | `74dea5904032e5ae99a2e0eef5179e6ac0f1dedc3ab0c7c2a5d4d387c843203e` |
| Fine-tuned model | `models/ft/full256_ocr_2560_5ep/epoch4/` (not in git: 1.0 GB; keep this folder) |
| Fine-tuned weights sha256 (`model.safetensors`) | `fe77f20b48ab0fe37b2309b01bad8182cf3dc6802bfe6613732d902d8fa83fcd` |
| Fine-tuned `config.json` sha256 | `d8167eff087677675cc0d7f14726c573441c8f7c1bc7a922c28771af85754605` |

How it was trained (`models/ft/full256_ocr_2560_5ep/train_config.json`, `train_log.csv`):
- **Change from round 2**: the prompt starts with the receipt's ML Kit OCR lines and their boxes (below); the vision
  encoder runs on 8 tiles at a time (`--vision-chunk 8`, as in round 3: the same result up to rounding).
- **Same as round 2**: SmolVLM-256M, full fine-tune including the vision encoder, AdamW lr 2e-5, gradient
  checkpointing, the same 498 training receipts, loss on the answer tokens only, 5-epoch cosine schedule with 10
  warmup steps, 4 examples per optimizer step, gradient clipping 1.0, seed 0, fp32 weights with bf16 autocast,
  longest edge 2560, MPS cap 1.0. Training data: `finetune_ocr/` (`src/make_finetune_data.py --ocr-dir
  ocr/mlkit/train --out finetune_ocr`).
- **Training time**: 6.6 h on the Apple GPU (round 2: 5 h 40 min).
- **Epoch choice**: epoch 4, by the fixed rule: the best dev100 overall accuracy of epochs 3, 4 and 5; a tie
  goes to the lower validation loss.

| Epoch | Validation loss | dev100 overall | Exact | Line-item F1 | Valid JSON |
|---|---|---|---|---|---|
| 1 | 0.1090 | not scored | | | |
| 2 | 0.0874 | not scored | | | |
| 3 | 0.0852 | 87.71% | 85.00% | 53.90% | 99.00% |
| **4** | **0.0817** | **90.29%** | **88.14%** | **59.47%** | **100.00%** |
| 5 | 0.0849 | 89.86% | 86.71% | 61.65% | 99.00% |

## Inference

| Item | Value |
|---|---|
| OCR | Google ML Kit text recognition v2, Latin script, bundled model, in the iOS simulator (`app/receipt_scanner/integration_test/ocr_lines_test.dart`, sha256 `2be5d4b465ce8e6eed8091d4d4e7107c25ed40b40d271353d4128bac258e1a1a`), saved by `src/collect_ocr.py` (sha256 `8c803af4dc1ce022b137451fc69163d56b42ed3cea336c18bc26784ac8433a0e`): every text line with its box in image pixels |
| Prompt | `src/common.py::ocr_prompt`, format `ocr-lines-box1000-v1`: a header line, the OCR lines in reading order as `[left,top,right,bottom] text` (box scaled to 0-1000), a blank line, then `src/prompt_short.txt` ("Extract the information from this receipt as one JSON object with the keys company, date, address, tax_number, line_items, total, tax_amount, service_charge."). OCR lines cut from the bottom only above 3072 tokens |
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
- `src/run_model.py` sha256 `392b383acae1b358ad4110f76a7abd0319fd1af043fd8f17fa8c8ba0ab520637` (changed in round 4: `--ocr-dir`; checked to give
  byte-identical answers without it, see `notes/round4_plan.md`)
- `src/common.py` sha256 `596508e91f78007f2707ae1c543987299238c3567eb0e07a87e1c48f9961b688` (changed in round 4: the OCR prompt)
- `src/make_finetune_data.py` sha256 `c6b5831ae54da666e3370ede1e4619c2958ffb28a51aad4489e47c29ce14274c`
- `src/finetune.py` sha256 `1462463c743c45abd623d1f1390d886acbaa33ed44c62e4a073740210eea7e19`
- `src/compare_runs.py` sha256 `08df57523d51f0a79efe01a7d51f1aa7140e864463e7eb94d426adc9e371aec1`

## dev100 result of this configuration

From `results/dev100_ft_full256_ocr_2560_5ep_ep4/summary.csv`, with the round-2 (256M, no OCR) and round-3 (500M, cannot be
used) models for comparison:

| Metric | Round 4 (256M + OCR, epoch 4) | Round 2 (256M) | Round 3 (500M) |
|---|---|---|---|
| Overall accuracy | **90.29%** | 87.86% | 90.29% |
| Exact accuracy | 88.14% | 84.43% | 87.00% |
| 95%-similar | 92.57% | 91.00% | 93.29% |
| Line-item F1 | 59.47% | 61.73% | 61.93% |
| All 8 fields right | 24.00% | 19.00% | 28.00% |
| Valid JSON | 100.00% | 99.00% | 100.00% |
| Time (model only, OCR not included) | 2.41 s per receipt | 1.69 s | 2.72 s |
| Peak memory | 2.62 GB (MPS driver) | 2.58 GB | 2.61 GB |

The 90% target is reached on dev100. dev100 has now been used to choose among 2 prompts and 21 fine-tuned
checkpoints (12 in round 1, 3 each in rounds 2, 3 and 4), and for the OCR analysis that led to this design, so the
test result is expected to be lower. In rounds 1–3 the test was 3.2, 1.6 and 1.0 points below dev100. A guess
written before the test: 1 to 3 points below dev100.

## Test run plan (round 4, once)

Run by `notes/round4_scripts/round4_select_and_test.py` right after this file is committed (the chain is
`notes/round4_scripts/overnight_round4.sh`).

```bash
# 1. OCR of all 370 test images (images only; labels are not read; the 10 kept aside get OCR for manual testing);
#    display kept on, as for the train OCR
(cd app/receipt_scanner && caffeinate -d -u -i -s ~/flutter/bin/flutter test integration_test/ocr_lines_test.dart -d 5F6ABBBF-958D-441B-BA25-11B554EBDAA7 \
    --dart-define=LIST="$PWD/../../notes/round4_scripts/test_images.txt" > ../../notes/round4_scripts/ocr_test.log)
.venv/bin/python src/collect_ocr.py notes/round4_scripts/ocr_test.log --images-dir test/receipt_images --out ocr/mlkit/test
# 2. Inference on the 360 test receipts (not the 10 in splits/test_manual10.txt)
caffeinate -i -s .venv/bin/python src/run_model.py --split test --names-file splits/test360.txt --run test_smol_round4_ocr \
    --model models/ft/full256_ocr_2560_5ep/epoch4 --longest-edge 2560 --ocr-dir ocr/mlkit/test
# 3. Score and 95% ranges (20,000 bootstrap resamples), as before
.venv/bin/python src/evaluate.py --split test --names-file splits/test360.txt --run test_smol_round4_ocr
.venv/bin/python src/bootstrap.py --run test_smol_round4_ocr
# 4. The earlier test runs scored again on the same 360 (their own results folders are not touched), then paired
#    comparisons on the 360
for OLD in test_smol_round2_vision test_smol_round3_500m test_smol_full_2560; do
  .venv/bin/python src/evaluate.py --split test --names-file splits/test360.txt --run $OLD --res-dir results/test_smol_round4_ocr/same360_$OLD
  .venv/bin/python src/bootstrap.py --run test_smol_round4_ocr/same360_$OLD
done
.venv/bin/python src/compare_runs.py --a test_smol_round4_ocr/same360_test_smol_round2_vision --b test_smol_round4_ocr --out results/test_smol_round4_ocr/compare_with_round2.csv
.venv/bin/python src/compare_runs.py --a test_smol_round4_ocr/same360_test_smol_round3_500m --b test_smol_round4_ocr --out results/test_smol_round4_ocr/compare_with_round3.csv
.venv/bin/python src/compare_runs.py --a test_smol_round4_ocr/same360_test_smol_full_2560 --b test_smol_round4_ocr --out results/test_smol_round4_ocr/compare_with_round1.csv
```
