# Receipt information extraction with SmolVLM (256M and 500M)

The model reads a receipt image and returns one JSON object with 8 fields, in the same format as the label files:
- company
- date
- address
- tax_number
- line_items (each with description, quantity, unit_price, amount)
- total
- tax_amount
- service_charge

The final model is [SmolVLM-500M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct), fine-tuned
on this project's train receipts. It is about 8 times smaller than the Qwen3-VL-4B model used in the earlier
project. The first two rounds used the 16-times-smaller
[SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct); their results are kept below.
This README compares the models honestly.

Everything runs locally on a MacBook Air (Apple M5, 16 GB) with PyTorch on the Apple GPU. No receipt image or label
was sent to an online model or API by the pipeline. The only downloads were Python packages and the official model
weights.

## Result

**The 90% target is not reached on the test split.** The final model scores **89.31% overall accuracy** on the 370
test receipts (95% range 87.72–90.81%). On dev100, the 100 train receipts on which it was chosen, it scored 90.29%.

The test split was run three times. Each time, the model and every setting were chosen on train receipts only (dev100)
and frozen before the run:
- **Round 1** ([FINAL_CONFIG.md](FINAL_CONFIG.md)): SmolVLM-256M, the vision encoder frozen. 79.23% overall.
- **Round 2** ([FINAL_CONFIG_ROUND2.md](FINAL_CONFIG_ROUND2.md)): SmolVLM-256M, the vision encoder trained too.
  86.25% overall.
- **Round 3, the final model** ([FINAL_CONFIG_ROUND3.md](FINAL_CONFIG_ROUND3.md)): SmolVLM-500M, trained the same
  way. 89.31% overall.

**Why there are three test runs.**
- The brief asked for one test run. After each result, the user asked to keep improving the model.
- Round 2 changed one thing (the vision encoder is trained); round 3 changed the base model (500M instead of 256M).
  Each round's plan, and the rule for picking its epoch, were committed before any score of that round
  (`notes/round2_plan.md`, `notes/round3_plan.md`).
- The earlier results are kept below as they were. Reporting only the best of three test runs would make the model
  look better than it is, so all three are shown.

| Test split, 370 receipts | Round 1 (256M) | Round 2 (256M) | **Round 3 (500M, final)** |
|---|---|---|---|
| **Overall accuracy** (headline, see [Scoring rules](#scoring-rules)) | 79.23% (76.99–81.43%) | 86.25% (84.40–88.07%) | **89.31%** (87.72–90.81%) |
| Exact accuracy | 76.99% (74.79–79.15%) | 83.51% (81.66–85.29%) | 85.98% (84.36–87.57%) |
| 95%-similar accuracy | 83.82% | 89.73% | 92.66% |
| Line-item F1 | 38.62% (precision 40.74%, recall 36.72%) | 55.34% (precision 56.99%, recall 53.78%) | 60.54% (precision 60.29%, recall 60.79%) |
| Receipts with every line item right | 23.78% | 39.73% | 44.59% |
| Receipts with all 8 fields right (strict) | 11.35% | 19.46% | 22.43% |
| Valid JSON output | 97.57% (361 of 370) | 98.38% (364 of 370) | 99.46% (368 of 370) |
| Speed on the Apple GPU | 1.71 s per receipt | 1.98 s per receipt | 2.67 s per receipt (see [Speed](#speed)) |
| Peak memory | 2.59 GB | 2.58 GB | 2.61 GB |

| Field | Round 1 overall | Round 1 exact | Round 2 overall | Round 2 exact | Round 3 overall | Round 3 exact |
|---|---|---|---|---|---|---|
| company | 75.68% | 73.78% | 82.43% | 79.73% | 85.41% | 82.97% |
| date | 90.00% | 90.00% | 94.59% | 94.59% | 94.05% | 94.05% |
| address | 47.84% | 34.32% | 62.16% | 45.68% | 69.46% | 48.65% |
| tax_number | 77.57% | 77.30% | 85.14% | 85.14% | 89.46% | 89.46% |
| total | 80.27% | 80.27% | 90.54% | 90.54% | 91.35% | 91.35% |
| tax_amount | 88.11% | 88.11% | 91.89% | 91.89% | 96.76% | 96.76% |
| service_charge | 95.14% | 95.14% | 97.03% | 97.03% | 98.65% | 98.65% |

The final model (round 3):
- **Better than round 2 on the same receipts.**
  - The paired difference in overall accuracy is +3.05 points (95% range +1.27 to +4.86,
    `results/test_smol_round3_500m/compare_with_round2.csv`).
  - Round 3 is better on 98 receipts, worse on 56 and the same on 216.
  - Six of the 7 fields improved, most of all address (+7.3 points), tax_amount (+4.9) and tax_number (+4.3).
    Date is 0.5 points lower (2 receipts).
  - Against round 1 the difference is +10.08 points (95% range +8.03 to +12.16; better on 176 receipts, worse on 26,
    `compare_with_round1.csv`).
- **How certain the score is.** Resampling the 370 test receipts gives a 95% range of 87.72–90.81% for overall
  accuracy and 84.36–87.57% for exact accuracy (`results/test_smol_round3_500m/bootstrap.csv`, 20,000 resamples).
  The range includes 90%, so the test split alone cannot say whether the model is above or below the target on
  receipts like these. The measured score is below it.
- **dev100 vs test.** 90.29% on dev100 and 89.31% on test, 1.0 point lower (round 2: 1.6 points lower, round 1: 3.2).
  - Line-item F1 fell from 61.93% to 60.54%.
  - The guess written in `FINAL_CONFIG_ROUND3.md` before the test was 1 to 3 points below dev100.
- **Per receipt, under the overall rule:**
  - 201 of 370 test receipts (54.3%) have all 7 single-value fields right (round 2: 174, round 1: 117).
  - 98 have one field wrong, 51 have two wrong, and 18 have three or more wrong.
  - 2 (the invalid answers) are wrong on every field.
- **Invalid answers (2 of 370)**, from `outputs/test_smol_round3_500m/timing.csv` and `raw/`:
  - 1 starts a second `line_items` list inside an item, after copying the receipt line "QUANTITY : 7 UNITS" as a
    description, so two brackets are never closed.
  - 1 writes a quantity with a leading zero (`"quantity":084`), which JSON does not allow.
- **Empty fields.**
  - The model filled a field that the label leaves empty 2 times (round 2: 6, round 1: 17): tax_amount 2.
  - It left a field empty that the label has 3 times (round 2: 9, round 1: 12): tax_number 2, service_charge 1
    (17 test receipts have a service charge).
- **What the score covers.** Receipts from the same collection as the training receipts: SROIE, Malaysian shop
  receipts, mostly scanned. Other receipt types are not covered.

All round-3 numbers come from `results/test_smol_round3_500m/` (`summary.csv`, `per_field.csv`, `bootstrap.csv`,
`compare_with_round2.csv`, `compare_with_round1.csv`) and `outputs/test_smol_round3_500m/timing.csv`.

### Round 2 (second test run), as reported before round 3

- **Better than round 1 on the same receipts.** The paired difference in overall accuracy is +7.03 points (95% range
  +4.83 to +9.23, `results/test_smol_round2_vision/compare_with_round1.csv`). Round 2 is better on 154 receipts, worse
  on 46 and the same on 170. Every field improved, most of all address (+14.3 points) and total (+10.3).
- **How certain the score is.** 95% range 84.40–88.07% for overall accuracy and 81.66–85.29% for exact accuracy
  (`results/test_smol_round2_vision/bootstrap.csv`, 20,000 resamples). Even the top of the range is below 90%.
- **dev100 vs test.** 87.86% on dev100 and 86.25% on test, 1.6 points lower. Line-item F1 fell from 61.73% to
  55.34%. The guess written in `FINAL_CONFIG_ROUND2.md` before the test was 84–85%.
- **Per receipt, under the overall rule:** 174 of 370 test receipts (47.0%) have all 7 single-value fields right;
  102 have one field wrong, 58 have two wrong, 30 have three or more wrong, and 6 (the invalid answers) are wrong on
  every field.
- **Invalid answers (6 of 370)**, from `outputs/test_smol_round2_vision/timing.csv` and `raw/`:
  - 3 write a receipt line as an extra key inside an item: `{"description":"INVOICE NO":"18297/102/T0173", ...`.
  - 1 has a stray `)"` after a value: `"tax_number":"ENDAH PARADE")"`.
  - 1 stops right after the last line item, before closing the list.
  - 1 repeats line items until the 934-token limit: 26 items, only 10 of them different.
- **Empty fields.** The model filled a field that the label leaves empty 6 times (tax_number 3, tax_amount 3), and
  left a field empty that the label has 9 times (4 of them service charges).

All round-2 numbers come from `results/test_smol_round2_vision/` (`summary.csv`, `per_field.csv`, `bootstrap.csv`,
`compare_with_round1.csv`) and `outputs/test_smol_round2_vision/timing.csv`.

### Round 1 (first test run), as reported before round 2

- **How certain the score is.** Resampling the 370 test receipts gives a 95% range of
  76.99–81.43% for overall accuracy and 74.79–79.15% for exact accuracy
  (`results/test_smol_full_2560/bootstrap.csv`, 20,000 resamples of receipts).
- **dev100 vs test.** On dev100 the same model scored 82.43% overall. 14 runs were compared on dev100, so its
  number was expected to be a little optimistic. The test score is 3.2 points lower (79.23%), and line-item F1
  fell from 46.15% to 38.62%. The biggest field drops are total (88% → 80%) and address (55% → 48%).
- **Per receipt, under the overall rule:**
  - 117 of 370 test receipts (31.6%) have all 7 single-value fields right.
  - 108 have one field wrong, 75 have two wrong, and 61 have three or more wrong.
  - 9 (the invalid answers) are wrong on every field.
- **Invalid answers (9 of 370)**, from `outputs/test_smol_full_2560/timing.csv` and `raw/`:
  - 5 ran into the 934-token limit while writing line items; 4 of them were repeating themselves.
  - 3 have a stray quote: an inch mark that is not escaped (`"description":"2" TOWEL ROD"`), a quote after a
    number (`"quantity":1"`), or a quote in the middle of a description.
  - 1 stops right after the line-item list, before the remaining fields.
- **Empty fields.**
  - The model filled a field that the label leaves empty 17 times: tax_number 8, tax_amount 9.
  - It left a field empty that the label has 12 times. 9 of these are service charges: only 17 test receipts have
    one, and the model missed 9 of them.

All round-1 test numbers come from `results/test_smol_full_2560/` (`summary.csv`, `per_field.csv`, `bootstrap.csv`)
and `outputs/test_smol_full_2560/timing.csv`.

## Comparison with Qwen3-VL-4B

Both projects use the same train and test receipts, the same dev100 list, the same 498 fine-tuning receipts and the
same scorer (`src/evaluate.py` is a byte-identical copy of the earlier project's scorer). Both ran on the same Mac.

| | Qwen3-VL-4B | SmolVLM-256M, round 1 | SmolVLM-256M, round 2 | **SmolVLM-500M, round 3 (final)** |
|---|---|---|---|---|
| Model size | 4 billion weights (8-bit, 4.8 GB) | 256 million weights (bf16, 0.5 GB) | the same | 507 million weights (bf16, 1.0 GB) |
| dev100 overall, no fine-tuning | 91.86% | 0.29% | 0.29% | not run |
| dev100 overall, fine-tuned | 97.29% | 82.43% | 87.86% | 90.29% |
| dev100 line-item F1, fine-tuned | 84.98% | 46.15% | 61.73% | 61.93% |
| **Test overall accuracy** | **96.22%** (95.29–97.07%) | 79.23% (76.99–81.43%) | 86.25% (84.40–88.07%) | **89.31%** (87.72–90.81%) |
| Test exact accuracy | 92.47% | 76.99% | 83.51% | 85.98% |
| Test 95%-similar accuracy | 97.45% | 83.82% | 89.73% | 92.66% |
| Test line-item F1 | 83.42% | 38.62% | 55.34% | 60.54% |
| Test receipts with all 8 fields right | 44.32% | 11.35% | 19.46% | 22.43% |
| Test valid JSON | 99.73% (369 of 370) | 97.57% (361 of 370) | 98.38% (364 of 370) | 99.46% (368 of 370) |
| Test address, overall / exact | 87.84% / 64.32% | 47.84% / 34.32% | 62.16% / 45.68% | 69.46% / 48.65% |
| Speed per receipt (Apple GPU) | about 21 s | 1.71 s | 1.98 s (1.69 s on dev100) | 2.67 s (2.72 s on dev100) |
| Peak memory | 6.4 GB | 2.59 GB | 2.58 GB | 2.61 GB |

Per field on the test split, overall rule (exact in brackets where it differs):

| Field | Qwen3-VL-4B | SmolVLM round 1 | SmolVLM round 2 | SmolVLM round 3 (final) | Gap, round 3 vs Qwen |
|---|---|---|---|---|---|
| company | 95.14% (92.43%) | 75.68% (73.78%) | 82.43% (79.73%) | 85.41% (82.97%) | −9.7 |
| date | 98.92% | 90.00% | 94.59% | 94.05% | −4.9 |
| address | 87.84% (64.32%) | 47.84% (34.32%) | 62.16% (45.68%) | 69.46% (48.65%) | −18.4 |
| tax_number | 94.59% | 77.57% (77.30%) | 85.14% | 89.46% | −5.1 |
| total | 98.65% | 80.27% | 90.54% | 91.35% | −7.3 |
| tax_amount | 98.92% | 88.11% | 91.89% | 96.76% | −2.2 |
| service_charge | 99.46% | 95.14% | 97.03% | 98.65% | −0.8 |
| Receipts with all 7 single-value fields right | 78.1% (289 of 370) | 31.6% (117 of 370) | 47.0% (174 of 370) | 54.3% (201 of 370) | −23.8 |

Notes on the comparison:
- Qwen ran with MLX (8-bit weights); SmolVLM ran with PyTorch (bf16 weights). Memory is measured differently in the two
  runtimes: SmolVLM's number is the GPU driver's allocated memory, sampled during each receipt.
- Qwen's numbers come from the earlier project's README and results, not from a rerun here.
- The 500M was not run on dev100 without fine-tuning. The 256M scored 0.29% that way (it cannot keep to the format),
  and the round-3 plan went straight to fine-tuning.

## Verdict

**SmolVLM-500M comes close but does not reach the target.** The final model (round 3) reaches 89.31% overall on the
test split.
- That is 6.9 points below Qwen3-VL-4B (96.22%).
- Its 95% range (87.72–90.81%) includes 90%, so the target is within the uncertainty of a 370-receipt test. The
  measured score is 0.7 points short of it.
- Line items are the weakest part (F1 60.54% vs 83.42%).
- Only 22.43% of receipts are fully right, against 44.32% for Qwen.

Each round was a real step up on the same receipts: +7.03 points from round 1 to round 2, +3.05 from round 2 to
round 3 (95% range +1.27 to +4.86).

What it does well:
- It is about 8 times faster than Qwen (2.67 s vs about 21 s per receipt). It needs less than half the memory
  (2.61 GB vs 6.4 GB).
- After fine-tuning it almost always returns valid JSON in the right format (99.46%).
- Date, total, tax amount and service charge are right 91–99% of the time; tax number 89%.

Why it falls short:
- Most errors are reading errors: one wrong letter or digit, lines skipped in long addresses, the wrong line taken as
  the company (see [Error analysis](#error-analysis)). Address is still the weakest field: 69.46%, against 87.84% for
  Qwen.
- Better training settings and a bigger model closed most of the gap on dev100:
  - LoRA: 68%.
  - Full fine-tune: 77%.
  - Higher resolution and a longer schedule: 82%.
  - Training the vision encoder too: 88%.
  - The 500M model: 90%.
- The two biggest line-item gains both came from the image side: more pixels (F1 23% → 40%) and training the vision
  encoder (F1 46% → 62%). The bigger language model of the 500M did not move line-item F1 on dev100 (62%): it finds
  more of the items but gets more of their numbers wrong. This points to reading the image, not following the format,
  as the main limit.
- Resolutions above 2560 were not tried. At 2560, training the 500M already needed the vision encoder run in chunks
  to fit in memory (see [Known limitations](#known-limitations)). A bigger machine might allow higher resolutions,
  but that was not tested.

Recommendation:
- **Use Qwen3-VL-4B when the answers must be right.** It is slower, but it is the only one of the models that
  clearly reaches the target.
- SmolVLM-500M makes sense where speed, memory or running on a small device is the hard limit, and a person checks
  the answers. It gets 9 of 10 single-value fields right and is 8 times faster.
- SmolVLM-256M (rounds 1 and 2) is no longer the better choice: the 500M costs 0.7 s more per receipt and is 3 points
  better.

## Where everything is

```
.
├── README.md
├── FINAL_CONFIG.md                  round 1: the frozen settings, written before the first test run
├── FINAL_CONFIG_ROUND2.md           round 2: the frozen settings, written before the second test run
├── FINAL_CONFIG_ROUND3.md           round 3 (final model): the frozen settings, written before the third test run
├── requirements.txt                 exact Python packages used (Apple Silicon Mac)
├── train/receipt_images/            600 input images (receiptN.jpg)
├── train/receipt_labeled_text/      600 labels (receiptN.json)
├── test/receipt_images/             370 input images, run at the end of each round (three times in all)
├── test/receipt_labeled_text/       370 labels, opened only after the test run
├── reference/                       files from the earlier project: scorer, dev100 list, prompts
├── splits/
│   ├── dev100.txt                   the 100 dev receipts (every 6th train receipt)
│   ├── finetune_train.txt           498 receipts used for fine-tuning
│   └── finetune_val.txt             99 receipts used for the validation loss (dev100 minus receipt729)
├── src/
│   ├── common.py                    shared helpers (model path, image loading, chat format, label text)
│   ├── check_data.py                Phase 0: counts, pairing, label schema, splits
│   ├── measure_tokens.py            Phase 0: image, prompt and label token counts
│   ├── check_cleanup.py             Phase 0: checks the 5 cleanup rules against all 600 train labels
│   ├── prompt_short.txt             one-sentence instruction (used for training and inference)
│   ├── prompt_fields.txt            field-definition prompt (= reference/prompt_v2.txt, baseline only)
│   ├── run_model.py                 runs the model on images -> one JSON per image
│   ├── evaluate.py                  compares outputs with labels -> scores (byte-identical to reference/evaluate.py)
│   ├── log_experiment.py            adds one row per run to results/experiments.csv
│   ├── bootstrap.py                 95% ranges by resampling receipts
│   ├── compare_runs.py              paired difference between two runs on the same receipts
│   ├── make_finetune_data.py        builds finetune/train.jsonl and val.jsonl
│   └── finetune.py                  LoRA or full fine-tuning on this Mac (256M or 500M)
├── finetune/                        train.jsonl (498), val.jsonl (99); not in git, rebuilt by make_finetune_data.py
├── models/
│   ├── SmolVLM-256M-Instruct/       official weights, 0.5 GB (not in git, see Setup)
│   ├── SmolVLM-500M-Instruct/       official weights, 1.0 GB (not in git, see Setup)
│   ├── SmolVLM-*-Instruct.sha256    checksums of the downloaded files
│   └── ft/<name>/                   train_config.json and train_log.csv (in git); epochN/ weights (not in git)
├── outputs/<run>/receiptN.json      model output, same name as the input image
├── outputs/<run>/raw/receiptN.txt   raw model text for every image
├── outputs/<run>/timing.csv         seconds, tokens, memory and validity per image
├── outputs/<run>/run_config.json    every setting of the run
├── results/<run>/                   summary.csv, per_field.csv, per_receipt.csv, errors.csv, line_items.csv
├── results/experiments.csv          one row per dev100 run
└── notes/                           Phase 0 checks, runtime decision, suspected label errors, the round-2 and
    │                                round-3 plans, the round-3 first attempt's log (out of memory)
    └── round3_scripts/              the scripts that ran round 3 overnight, and their log
```

## Setup

Python 3.13 on an Apple Silicon Mac.

```bash
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
# Official weights, pinned to the revisions used here
.venv/bin/hf download HuggingFaceTB/SmolVLM-500M-Instruct --revision 753c1752602b5e739af7a7fa6947a635051897a3 \
    --local-dir models/SmolVLM-500M-Instruct --exclude "onnx/*"
(cd models/SmolVLM-500M-Instruct && shasum -a 256 -c ../SmolVLM-500M-Instruct.sha256)
# model.safetensors must be d05b567eeaf534e83d375551f068ed57b5f52d37c657197f644af5ef9db091a2
.venv/bin/hf download HuggingFaceTB/SmolVLM-256M-Instruct --revision 7e3e67edbbed1bf9888184d9df282b700a323964 \
    --local-dir models/SmolVLM-256M-Instruct
(cd models/SmolVLM-256M-Instruct && shasum -a 256 -c ../SmolVLM-256M-Instruct.sha256)
# model.safetensors must be 74dea5904032e5ae99a2e0eef5179e6ac0f1dedc3ab0c7c2a5d4d387c843203e
```

The fine-tuned models are not in git (saved in fp32):
- `models/ft/full500_vision_2560_5ep_lr3e-4/epoch5/`: the final model (round 3), 2.0 GB. Rebuilding it takes about
  5 hours.
- `models/ft/full_vision_2560_5ep/epoch5/`: the round-2 model, 1.0 GB. Rebuilding it takes about 5 h 40 min.
- `models/ft/full_v1_2560_5ep/epoch3/`: the round-1 model, 1.0 GB. Rebuilding it takes about 80 minutes.

Keep these folders, or rebuild them with the training commands below. Retraining on the same Mac and versions should
give a very similar model, but GPU arithmetic is not guaranteed to be bit-identical.

## Run the model on new images

```bash
caffeinate -i -s .venv/bin/python src/run_model.py --images-dir ~/Desktop/new_receipts --run new_receipts \
    --model models/ft/full500_vision_2560_5ep_lr3e-4/epoch5 --base-model models/SmolVLM-500M-Instruct --longest-edge 2560
```

The answers are written to `outputs/new_receipts/receiptN.json` (one per image, same name). Use the same
`--longest-edge 2560` the model was trained with, and `--base-model` for the 500M's own tokenizer and image
processor (the 256M models of rounds 1 and 2 run without it). The script never reads labels. Add `--device cpu` to
run without the GPU (much slower, see [Speed](#speed)).

`caffeinate -i -s` keeps the Mac awake. A closed lid still sleeps the Mac, so keep it open for long runs.

## Reproduce everything

```bash
# Phase 0: data checks and splits (test labels are not opened)
.venv/bin/python src/check_data.py
.venv/bin/python src/measure_tokens.py --longest-edge 2560
.venv/bin/python src/check_cleanup.py

# Fine-tuning data (498 train + 99 validation receipts; dev100, test and receipt443/729/796 are left out)
.venv/bin/python src/make_finetune_data.py

# Round 1 model: full fine-tune of the language model and connector, vision frozen, 5-epoch schedule
PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 caffeinate -i -s .venv/bin/python src/finetune.py \
    --out models/ft/full_v1_2560_5ep --method full --lr 2e-5 --epochs 5 --longest-edge 2560

# Round 2 model: the same, but the vision encoder is trained too
PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 caffeinate -i -s .venv/bin/python src/finetune.py \
    --out models/ft/full_vision_2560_5ep --method full --train-vision --grad-checkpoint \
    --lr 2e-5 --epochs 5 --longest-edge 2560

# Final model (round 3): the 500M, the same recipe, Adafactor, the vision encoder run 8 tiles at a time.
# The plan's learning-rate rule tried lr 1e-3 first (stopped after epoch 1: validation loss 0.1472 > 0.1323),
# then lr 3e-4, which was continued to 5 epochs:
PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 caffeinate -i -s .venv/bin/python src/finetune.py \
    --out models/ft/full500_vision_2560_5ep_lr3e-4 --base-model models/SmolVLM-500M-Instruct --method full \
    --train-vision --grad-checkpoint --vision-chunk 8 --optimizer adafactor --lr 3e-4 --epochs 5 --longest-edge 2560

# dev100 run and score of one epoch (round 3; the 256M rounds use the same commands without --base-model)
caffeinate -i -s .venv/bin/python src/run_model.py --split train --names-file splits/dev100.txt \
    --run dev100_ft_full500_vision_2560_5ep_lr3e-4_ep5 --model models/ft/full500_vision_2560_5ep_lr3e-4/epoch5 \
    --base-model models/SmolVLM-500M-Instruct --longest-edge 2560
.venv/bin/python src/evaluate.py --split train --names-file splits/dev100.txt --run dev100_ft_full500_vision_2560_5ep_lr3e-4_ep5
.venv/bin/python src/log_experiment.py --run dev100_ft_full500_vision_2560_5ep_lr3e-4_ep5 --change "..."

# Round 1 test run (Phase 4)
caffeinate -i -s .venv/bin/python src/run_model.py --split test --run test_smol_full_2560 \
    --model models/ft/full_v1_2560_5ep/epoch3 --longest-edge 2560
.venv/bin/python src/check_data.py --test-labels
.venv/bin/python src/evaluate.py --split test --run test_smol_full_2560
.venv/bin/python src/bootstrap.py --run test_smol_full_2560
caffeinate -i -s .venv/bin/python src/run_model.py --split test --limit 10 --run test_smol_full_2560_cpu10 \
    --model models/ft/full_v1_2560_5ep/epoch3 --longest-edge 2560 --device cpu

# Round 2 test run (the second test run, see Result)
caffeinate -i -s .venv/bin/python src/run_model.py --split test --run test_smol_round2_vision \
    --model models/ft/full_vision_2560_5ep/epoch5 --longest-edge 2560
.venv/bin/python src/evaluate.py --split test --run test_smol_round2_vision
.venv/bin/python src/bootstrap.py --run test_smol_round2_vision
.venv/bin/python src/compare_runs.py --a test_smol_full_2560 --b test_smol_round2_vision \
    --out results/test_smol_round2_vision/compare_with_round1.csv

# Round 3 test run (the third test run, see Result); run by notes/round3_scripts/round3_select_and_test.py
caffeinate -i -s .venv/bin/python src/run_model.py --split test --run test_smol_round3_500m \
    --model models/ft/full500_vision_2560_5ep_lr3e-4/epoch5 --base-model models/SmolVLM-500M-Instruct --longest-edge 2560
.venv/bin/python src/evaluate.py --split test --run test_smol_round3_500m
.venv/bin/python src/bootstrap.py --run test_smol_round3_500m
.venv/bin/python src/compare_runs.py --a test_smol_round2_vision --b test_smol_round3_500m \
    --out results/test_smol_round3_500m/compare_with_round2.csv
.venv/bin/python src/compare_runs.py --a test_smol_full_2560 --b test_smol_round3_500m \
    --out results/test_smol_round3_500m/compare_with_round1.csv
```

`run_model.py` and `finetune.py` can be stopped and restarted: `run_model.py` skips images it has already done, and
`finetune.py --resume` continues from the last safety copy (every 25 optimizer steps).

Round 3 ran overnight without anyone watching, by `notes/round3_scripts/overnight_round3.sh`: it applied the
learning-rate rule, kept the training alive, scored epochs 3–5 on dev100 (`score_round3.sh`), applied the selection
rule, wrote and committed `FINAL_CONFIG_ROUND3.md`, and ran, scored and committed the test
(`round3_select_and_test.py`). Its log is `notes/round3_scripts/overnight_round3.log`.

## How it works

**Input.** The image is loaded at its original size, with EXIF rotation applied. The image processor (PIL backend,
LANCZOS) resizes it so that the longest edge is 2560 pixels and cuts it into 512×512 tiles plus one small global
view. Each tile becomes 64 image tokens. A typical receipt has 16 tiles (counting the global view), so about 1,024
image tokens. The 256M and the 500M have the same vision encoder and the same tokenizer; the 500M's language model
is 2.7 times bigger (362 million weights against 135 million).

**Prompt.** One sentence (`src/prompt_short.txt`):
"Extract the information from this receipt as one JSON object with the keys company, date, address, tax_number,
line_items, total, tax_amount, service_charge."

**Output.** Greedy decoding, at most 934 new tokens (1.5 × the longest train label). The answer must be one JSON
object with only the 8 keys (missing keys become null). Nothing is repaired: an answer that is not valid JSON
scores 0 on every field.

**Cleanup.** Five small format rules, all checked against the 600 train labels (`src/check_cleanup.py`; no train label
is changed by them):
1. The text "null" becomes null, and missing keys become null.
2. Amounts lose currency signs and tax codes: "RM 9.00 SR" → "9.00".
3. tax_number loses a leading label such as "GST NO:" and a trailing ")".
4. company loses a bracketed registration number: "ABC SDN BHD (123456-X)" → "ABC SDN BHD".
5. Item descriptions lose an "@ price" tail and "##".

**Fine-tuning.**
- Data: 498 train receipts, one example each. The target is the label JSON in compact form.
- Loss: on the answer tokens only, not on the image or prompt.
- What is trained: all 507 million weights of the 500M, including the vision encoder (the final model, round 3).
  - Gradient checkpointing is on, so that it fits in memory. It recomputes some values instead of storing them:
    slower, same result.
  - The vision encoder runs on 8 tiles at a time (`--vision-chunk 8`). The tiles are independent in the encoder, so
    the result is the same up to floating-point rounding (checked: bit-identical in fp32), and the peak memory of
    the heaviest steps falls from 11.3–11.6 to 7.2–9.0 GiB (measured on the steps that had failed).
  - Round 2 trained all 256 million weights of the 256M the same way (without chunking). The round-1 model trained
    only the language model and the connector (170 million), with the vision encoder frozen.
- Optimizer: Adafactor, learning rate 3e-4, no weight decay (round 3). Adafactor was used because AdamW's two
  fp32 states for 507 million weights (4 GB) do not fit next to the model, gradients and activations. Its learning
  rate is a relative step, so it is not comparable with rounds 1 and 2 (AdamW, 2e-5). 10 warmup steps, then a
  cosine decay over a 5-epoch schedule. 4 receipts per optimizer step, gradient clipping 1.0, seed 0.
- Precision: fp32 weights with bf16 autocast.
- Images: longest edge 2560, the same as at inference.
- Chosen checkpoint: epoch 5 of 5, by dev100 overall accuracy (epochs 3, 4 and 5 were scored). Its validation loss
  (0.0840) is not the lowest: epoch 3 had 0.0763, but scored 1.4 points lower on dev100. In round 2 epoch 5 also won
  (validation loss 0.0909, the lowest); in round 1 it was epoch 3 (0.1120).

## Scoring rules

These are the earlier project's rules, unchanged (`src/evaluate.py`):
- **Text fields** (company, address, tax_number): trim, collapse spaces, ignore case.
  - **Exact**: punctuation still counts.
  - **Overall (the headline)**: company, address and tax_number also count as right when their letters and digits
    match after removing all spaces and punctuation ("27,JALAN" = "27, JALAN."). Every letter and digit must still be
    right.
  - **95%-similar**: text similarity of at least 0.95.
- **Date**: compared as a calendar date (day first; "05/04/18" = "05/04/2018").
- **Amounts**: compared as numbers ("9.000" = "9.00").
- **Null** only matches null.
- **Overall, exact and 95%-similar accuracy** are the mean over the 7 single-value fields. Line items are scored
  separately.
- **Line items**: each label item is paired with at most one predicted item. An item is right when its description is
  at least 95% similar and quantity, unit price and amount are all equal. F1 combines precision (predicted items that
  are right) and recall (label items that were found).
- **All 8 fields right**: the 7 fields exactly right and every line item right.

## Data handling

- **dev100**: every 6th train receipt (receipt2, receipt13, ...), the same 100 as the earlier project
  (`reference/dev100.txt`). They were never used for training. Every choice in this project was made on dev100.
- **Left out of training**: dev100, the test split, and receipt443, receipt729 and receipt796. These 3 train
  receipts were flagged in the earlier project as near-duplicates of test receipts.
- **Test labels**: opened for the first time by `check_data.py --test-labels`, after the test answers were written.
- **Labels are never changed to raise a score.** Suspected label errors found while reading dev100 errors are listed
  in `notes/suspected_label_errors.csv` and left as they are.
- **10 train labels differ from git.** When this project started, 10 train label files already had small changes
  that are not in git: receipt9, 43, 131, 133, 192, 222, 228, 420, 660 and 661 (for example, "81760" → "81750" in
  receipt9's address). The files were last changed on 2026-11-03, before this project started (2026-11-13). The
  changes are not in any commit and not in the earlier project's `metadata/label_fix_log.csv`, so where they came
  from is not known. This project did not make them and used the files as they were. 9 of them are fine-tuning
  receipts; receipt420 is in dev100. The test labels match git.
- **One test label has a different number format.** `check_data.py --test-labels` found that receipt348's total is
  "1,007.50" (with a thousands comma), so 369 of 370 test labels pass the schema check. The scorer reads thousands
  commas as numbers, so this does not change any score. The label was left as it is.

## All runs

Every run was scored on dev100 (100 train receipts). Numbers are from `results/experiments.csv`; each run's settings
are in `outputs/<run>/run_config.json`, and each training's settings in `models/ft/<name>/train_config.json`.

| Run | What changed | Overall | Exact | Line-item F1 | Valid JSON | s per receipt |
|---|---|---|---|---|---|---|
| dev100_base_prompt_short | no fine-tuning, one-sentence prompt | 0.00% | 0.00% | 0.00% | 0% | 5.43 |
| dev100_base_prompt_fields | no fine-tuning, field-definition prompt | 0.29% | 0.29% | 0.00% | 2% | 9.68 |
| dev100_ft_lora_v1_ep1 | LoRA (rank 16, lr 1e-4, the Qwen settings), epoch 1 of 3 | 44.00% | 43.00% | 8.70% | 70% | 3.64 |
| dev100_ft_lora_v1_ep2 | same, epoch 2 | 65.43% | 63.86% | 14.39% | 92% | 2.89 |
| dev100_ft_lora_v1_ep3 | same, epoch 3 | 68.14% | 66.00% | 13.51% | 95% | 2.53 |
| dev100_ft_full_v1_ep1 | full fine-tune, vision frozen, lr 2e-5, epoch 1 of 3 | 72.00% | 69.43% | 20.36% | 95% | 1.65 |
| dev100_ft_full_v1_ep2 | same, epoch 2 | 77.14% | 74.57% | 23.49% | 98% | 1.69 |
| dev100_ft_full_v1_ep3 | same, epoch 3 | 75.71% | 73.43% | 28.95% | 96% | 1.73 |
| dev100_ft_full_v1_2560_ep1 | full fine-tune at longest edge 2560 (train and inference), epoch 1 of 3 | 74.14% | 72.00% | 22.45% | 96% | 1.99 |
| dev100_ft_full_v1_2560_ep2 | same, epoch 2 | 77.14% | 74.71% | 37.43% | 97% | 2.35 |
| dev100_ft_full_v1_2560_ep3 | same, epoch 3 (first freeze) | 80.00% | 77.43% | 40.43% | 98% | 2.29 |
| **dev100_ft_full_v1_2560_5ep_ep3** | **5-epoch schedule at 2560, epoch 3 of 5 (round-1 final)** | **82.43%** | **80.57%** | **46.15%** | **98%** | **1.73** |
| dev100_ft_full_v1_2560_5ep_ep4 | same, epoch 4 | 82.29% | 80.43% | 46.45% | 98% | 1.77 |
| dev100_ft_full_v1_2560_5ep_ep5 | same, epoch 5 | 80.57% | 78.71% | 48.00% | 96% | 1.79 |
| dev100_ft_full_vision_2560_5ep_ep3 | round 2: the same, but the vision encoder is trained too, epoch 3 of 5 | 86.43% | 83.71% | 48.84% | 100% | not valid* |
| dev100_ft_full_vision_2560_5ep_ep4 | same, epoch 4 | 85.29% | 82.71% | 63.06% | 96% | 1.65 |
| **dev100_ft_full_vision_2560_5ep_ep5** | **same, epoch 5 (round-2 final)** | **87.86%** | **84.43%** | **61.73%** | **99%** | **1.69** |
| dev100_ft_full500_vision_2560_5ep_lr3e-4_ep3 | round 3: SmolVLM-500M, the same recipe, Adafactor lr 3e-4, vision chunk 8, epoch 3 of 5 | 88.86% | 86.29% | 60.41% | 100% | 2.67 |
| dev100_ft_full500_vision_2560_5ep_lr3e-4_ep4 | same, epoch 4 | 89.86% | 86.29% | 62.63% | 100% | 2.71 |
| **dev100_ft_full500_vision_2560_5ep_lr3e-4_ep5** | **same, epoch 5 (final model)** | **90.29%** | **87.00%** | **61.93%** | **100%** | **2.72** |

\* The Mac slept many times during this run (on battery, overnight), so its time per receipt (227.20 s in
`experiments.csv`) is mostly sleep. The answers are not affected: decoding is greedy, and the run continued where it
stopped.

Commands for the training runs (all with `caffeinate -i -s .venv/bin/python src/finetune.py`):

| Model folder | Options | Training time |
|---|---|---|
| models/ft/lora_v1 | `--out models/ft/lora_v1` (defaults: LoRA rank 16, alpha 32, lr 1e-4, 3 epochs, longest edge 2048) | 57 min |
| models/ft/full_v1 | `--out models/ft/full_v1 --method full --lr 2e-5` (cap 0.9) | 34 min |
| models/ft/full_v1_2560 | `--out models/ft/full_v1_2560 --method full --lr 2e-5 --longest-edge 2560` (cap 1.0, see below) | 48 min (plus the steps lost before the restart) |
| models/ft/full_v1_2560_5ep | `--out models/ft/full_v1_2560_5ep --method full --lr 2e-5 --epochs 5 --longest-edge 2560` (cap 1.0) | 80 min |
| models/ft/full_vision_v1 | `--out models/ft/full_vision_v1 --method full --train-vision --grad-checkpoint --lr 2e-5 --save-every 50` (cap 0.8) | failed, see below |
| models/ft/full_vision_2560_5ep | `--out models/ft/full_vision_2560_5ep --method full --train-vision --grad-checkpoint --lr 2e-5 --epochs 5 --longest-edge 2560` (cap 1.0) | 5 h 40 min |
| models/ft/full500_vision_2560_5ep, first attempt | `--out models/ft/full500_vision_2560_5ep --base-model models/SmolVLM-500M-Instruct --method full --train-vision --grad-checkpoint --optimizer adafactor --lr 1e-3 --epochs 5 --longest-edge 2560` (cap 1.0) | out of memory at step 39 of 625; its 38 steps are in `notes/round3_attempt1_oom_train_log.csv` |
| models/ft/full500_vision_2560_5ep | the same with `--vision-chunk 8` (cap 1.0) | stopped after epoch 1 (66 min) by the learning-rate rule: validation loss 0.1472 |
| models/ft/full500_vision_2560_5ep_lr3e-4 | the same with `--vision-chunk 8 --lr 3e-4` (cap 1.0; the final model) | 5 h 04 min |

"Cap" is `PYTORCH_MPS_HIGH_WATERMARK_RATIO`, the share of the recommended GPU memory that PyTorch may use (default in
`finetune.py`: 0.8). Training times are from the last row of each `train_log.csv`.

What each step taught:
- **Without fine-tuning the model cannot do the task.** With either prompt it writes JSON-like text, but with keys it
  makes up (for example a "menu" list, or "service_price" repeated with longer and longer names), and it often
  repeats itself until the token limit. Only 2 of 200 answers passed the output check.
- **LoRA works but is weak** (68.14%). Training all language-model weights instead did much better (next point), so
  for this small model the LoRA adapters were the limit.
- **Full fine-tuning is clearly better** (77.14%) and faster to run.
- **Higher resolution helps most for line items** (F1 23.49% → 40.43%): at 2560 the small print has more pixels per
  letter.
- **A longer schedule helps a little more** (80.00% → 82.43%; F1 → 46.15%). Epoch 5 had the best line-item F1 but
  lower overall accuracy and two more invalid answers, so epoch 3 was kept.
- **Training the vision encoder too is the biggest later gain** (round 2: 82.43% → 87.86%; F1 46.15% → 61.73%).
  - It fits in memory with gradient checkpointing and cap 1.0.
  - Training takes about 4 times as long (5 h 40 min against 80 min).
  - This time the last epoch was best: epoch 5 had both the best overall accuracy and the lowest validation loss.
  - On the same 100 receipts, the round-2 model is better on 34 receipts and worse on 13. The difference in overall
    accuracy is +5.43 points (95% range +2.00 to +9.14, `src/compare_runs.py`). dev100 picked the epoch, so this is
    a bit optimistic.
  - A likely reason, not tested on its own: until round 2 the vision encoder kept its original weights. Trained, it
    can adapt to this small, dense receipt print. This fits the earlier finding that reading the image is the main
    limit.
- **The 500M model adds 2.4 points on dev100** (round 3: 87.86% → 90.29%; test: +3.05 points, paired).
  - On the same 100 receipts the round-3 model is better on 26 receipts and worse on 16. The difference is
    +2.43 points (95% range −0.14 to +5.14, `results/dev100_ft_full500_vision_2560_5ep_lr3e-4_ep5/compare_with_round2_dev100.csv`),
    so on dev100 alone it is not certain; the paired test difference (+1.27 to +4.86) is.
  - The vision encoder is the same as the 256M's, so the gain comes from the bigger language model (together with
    Adafactor and its learning rate, which could not be separated from it).
  - Line-item F1 on dev100 did not move (61.73% → 61.93%): the 500M misses far fewer items (27 → 7 of 293) but gets
    more numbers wrong (see [Error analysis](#error-analysis)).
  - The validation loss was lower than round 2's at every epoch (0.0961 after epoch 1, against 0.1323), and lowest
    at epoch 3 (0.0763); epochs 4 and 5 rose a little (0.0790, 0.0840) while dev100 kept improving, so the rule
    picked epoch 5.
  - The learning-rate rule fixed in the plan mattered: lr 1e-3 was too high (validation loss 0.1472 after epoch 1,
    above the 0.1323 bar), lr 3e-4 was continued.
  - Training took 5 h 04 min, less than round 2 (5 h 40 min) despite the bigger model. The reason was not
    measured; during round 3 the Mac was on the charger and otherwise idle the whole time.

## Error analysis

All examples are dev100 receipts scored with the round-1 model (`results/dev100_ft_full_v1_2560_5ep_ep3/errors.csv`
and `outputs/dev100_ft_full_v1_2560_5ep_ep3/`). No test errors were looked at. How the round-2 and the final
(round-3) models do on the same examples is shown after example 8.

**1. A few letters misread.**
receipt2: company "INDAH GIFT & HOME DECO" → "INDIA GIFT & HOME DECO"; address "JALAN DEDAP 13" → "JALAN DEHAR 12".
receipt107: "JALAN IPOH" → "JALAN INOH". The model reads most of the text, but it confuses similar letter
shapes. Address is the longest text field, so it has the most chances for such slips; it is the weakest field.

**2. Address cut short or mixed with other lines.**
receipt410: "LOT 204 & 205, JALAN BATU 12 1/4, KG. DUSUN NANDING, 43100 HULU LANGAT, ..." → "LOT 204 & 205, JALAN BATU
12 1/4TH BHD.". receipt21: the answer jumps from "TAMAN" to the postcode and then adds the phone number and GST number.
Long, multi-line addresses lose lines.

**3. The wrong line taken as the company.**
receipt38: label "OWNER BY CASTLE BLUE S/B", model "BREWERY TAP".
receipt551: label "MR. D.I.Y. (M) SDN BHD", model "UNI CLASSIC QUALITY BOND UC-1701B" (it looks like an item name).
receipt583: label "C W KHOO HARDWARE SDN BHD", model "KAWASAN PERINDUSTRIAN BUKIT SERDANG" (part of the address).
The labels use the company that issued the receipt, which is not always the biggest text at the top. Of the 24
company rows in dev100's `errors.csv`: 9 are a different line like these, 11 are misread letters, 1 drops words,
2 are the invalid answers, and 1 differs only in punctuation (right under the overall rule).

**4. A digit dropped or repeated in long numbers.**
receipt13: tax_number "001637511168" → "00163751168"; receipt905: "001123352576" → "0011233352576". Long runs of
similar digits are hard to keep track of.

**5. Wrong totals, mostly on long receipts.**
receipt309: total "122.80" → "12.78". This receipt has many line items (529 output tokens, the longest answer in
dev100). receipt230: "119.70" → "120.00" (473 output tokens).

**6. Invalid JSON (2 of 100).**
receipt488: the model stops after the last line item without closing the list, so the answer is cut off.
receipt658: the model copies a phone number into tax_number and forgets the closing quote:
`"tax_number":"016-5498845,"line_items":...`. Both answers score 0 on every field.

**7. Line items: a value taken from the next row.**
receipt341: label "BUN-SBILIS | 10 | 0.84 | 8.40", model "BUN-BISILIS | 3 | 2.40 | 7.20". The model took the numbers
of the next row (KAYA-PANDN, 3 × 2.40 = 7.20). Earlier in the same receipt, "O.C. WHITE" got quantity 1 instead of 4.

**8. Line items: an extra item invented.**
receipt85: the 4 items are right (one description has a single wrong letter, "HSB" for "HSS"), but the model adds a
fifth item "LSG TWIST DRILL 10/400" with the previous item's price.

**The later models on the same examples** (`results/dev100_ft_full_vision_2560_5ep_ep5/` and
`results/dev100_ft_full500_vision_2560_5ep_lr3e-4_ep5/`, `errors.csv`). Of the 16 errors above, round 2 fixed 12 and
the final model fixes 10:

| Example | Round 2 | Round 3 (final) |
|---|---|---|
| 1. receipt2 company and address, receipt107 address | all right | receipt107 right. receipt2 wrong again, one letter each: "INDHA" for "INDAH", "DEDAR" for "DEDAP" |
| 2. receipt410 and receipt21 address | still wrong. receipt410 now has the whole address, but with "BHD. 946207-D" inserted and "NANCING" for "NANDING". receipt21 skips "IJOK, 45600 BESTARI JAYA", writes "KOALA" for "KUALA" and adds the phone number | still wrong. receipt410 drops "KG." and writes "NANCING". receipt21 writes "JOKA" for "IJOK, 45600" |
| 3. receipt551 and receipt583 company | right | right |
| 3. receipt38 company | still "BREWERY TAP" | still "BREWERY TAP" |
| 4. receipt13 and receipt905 tax_number | right | right |
| 5. receipt309 and receipt230 total | right | right |
| 6. receipt488 and receipt658 (invalid JSON) | valid now; 7 of 7 and 6 of 7 fields right. The only invalid dev100 answer is now receipt539 | valid; 7 of 7 fields right on both. No invalid answer in dev100 |
| 7. receipt341 line items | all right | all right |
| 8. receipt85 line items | still wrong | still wrong: the 4 items are right, but a fifth, "LG32-42 - 10/400", is added with the previous item's price |

The final model also makes new errors on these receipts that the earlier models did not: a wrong digit in
receipt38's tax number, a wrong letter in receipt21's company ("MINH") and receipt13's address ("U13/EG"), the date
of receipt230 ("15-03-13" for "15-03-18"), and receipt309's company mixed with its address ("AEON CO. (M) TAMAN
MALURI SC"). The same kinds of error as before, on different receipts.

These examples were picked because round 1 got them wrong, so a new model would fix some of them by chance alone.
The fair measure is the whole of dev100: round 2 is better than round 1 on 34 receipts and worse on 13; round 3 is
better than round 2 on 26 and worse on 16 (see [All runs](#all-runs)).
What is left is mostly the same kind of error as before: single misread letters, long addresses and picking the
company line.

**Line items on dev100, by cause.** The label items are paired with the predicted items using the scorer's own
pairing; one item can have several causes.

| | Round 1 | Round 2 | Round 3 (final) |
|---|---|---|---|
| Label items | 293 | 293 | 293 |
| Right | 132 (45%) | 175 (60%) | 183 (62%) |
| Description less than 95% similar | 83 | 58 | 62 |
| Unit price wrong (in brackets: the label has no unit price, the model gave one) | 48 (22) | 20 (3) | 32 (10) |
| Amount wrong | 40 | 20 | 32 |
| Quantity wrong (in brackets: the label has no quantity, the model gave one) | 38 (10) | 20 (2) | 19 (4) |
| Missing (no predicted item paired) | 26 | 27 | 7 |
| In invalid answers | 4 (2 answers) | 6 (1 answer) | 0 |
| Extra predicted items (no label item paired) | 16 | 14 | 12 |

The description has to be at least 95% similar, so one wrong letter in a short name makes the whole item wrong.
In round 1, wrong numbers were mostly the row-shift of example 7. Round 2 halved the wrong numbers and had 30% fewer
wrong descriptions. The final model finds almost every item (7 missing instead of 27) and has no invalid answer,
but it gets more unit prices and amounts wrong, 10 of them by giving a unit price where the label has none.

## Speed

**Final model (round 3, SmolVLM-500M), Apple GPU.**
- **Test run:** 2.67 s per receipt (median 2.54 s, max 6.25 s), peak memory 2.61 GB
  (`outputs/test_smol_round3_500m/timing.csv`). 2.72 s per receipt on dev100. No receipt was slowed by sleep: the
  Mac was on the charger with the lid open, and the slowest receipt took 6.25 s.
- **Why it is slower than the 256M:** the language model is 2.7 times bigger. The answers are not longer (220
  output tokens on average, against 216 in round 2). Per output token the run took 12.13 ms, against 9.16 ms in the
  round-2 test run and 7.67–7.99 ms in the other 256M runs.
- Still about 8 times faster than Qwen3-VL-4B (about 21 s per receipt).
- The CPU check was not repeated for rounds 2 and 3.

**Round 2 (SmolVLM-256M), Apple GPU.**
- **Test run:** 1.98 s per receipt (median 1.92 s, max 5.65 s), peak memory 2.58 GB
  (`outputs/test_smol_round2_vision/timing.csv`). No receipt was slowed by sleep: the slowest took 5.65 s.
- **Why it is slower than round 1's 1.71 s:** not the model.
  - The model has the same size and settings, and its answers are not longer: 216 output tokens on average,
    against 223.
  - The same model took 1.69 s per receipt on dev100 a few minutes before.
  - Per output token this run took 9.16 ms, against 7.67–7.99 ms in the other runs, so the Mac itself was slower
    during it. It was charging from 15% after a night on battery.

**Round 1, Apple GPU and CPU.** Same model, settings and bf16 weights on both:

| | Apple GPU (MPS) | CPU only |
|---|---|---|
| Receipts timed | all 370 test receipts | the first 10 test receipts; 8 timed cleanly (see below) |
| Seconds per receipt | 1.71 mean, 1.60 median, 5.58 max | 73.5 mean (57.1–85.0) on the 8 |
| Same 8 receipts on the GPU | 1.53 s | |
| Peak memory | 2.59 GB (GPU driver memory) | 2.06 GB (process memory) |

- **The CPU is about 48 times slower** than the Apple GPU on the same 8 receipts. Only bf16 was measured on the
  CPU; fp32 was not tried.
- **2 CPU timings are left out.** After 04:25 the Mac slept (lid closed, on battery). receipt22 and receipt26 are
  recorded as 3,629 s and 18,694 s, but their output files were written at 05:26 and 10:37, so those times are mostly
  sleep. They were not rerun.
- **CPU and GPU answers are almost the same.** On the 10 receipts, 64 of 70 single-value fields and 6 of 10 line-item
  lists are identical. The two processors round bf16 numbers a little differently, which changes some of the
  model's word-by-word choices. The test scores use the GPU answers only.
- The GPU test run (04:05–04:15) finished before the Mac slept.

Files: `outputs/test_smol_full_2560/timing.csv` (GPU) and `outputs/test_smol_full_2560_cpu10/timing.csv` (CPU).

## Known limitations

- **The 90% target is not reached on the test split** (89.31%; 90.29% on dev100, where the model was chosen). See
  [Verdict](#verdict).
- **dev100 was used for many choices**: 20 runs.
  - 2 prompts without fine-tuning.
  - 18 fine-tuned checkpoints from 6 training runs: 12 in round 1, 3 in round 2 and 3 in round 3.
  - Picking the best of them on the same 100 receipts makes the dev100 score a little optimistic. In each round the
    test score was below dev100 (by 3.2, 1.6 and 1.0 points).
  - `FINAL_CONFIG.md` says "15 fine-tuned checkpoints or settings" for round 1. That was a miscount: round 1 had 12,
    as listed in [All runs](#all-runs). The file is left as it was frozen.
- **Resolutions above 2560 were not tried.** At 2560, training already came close to the GPU memory limit (see
  below).
- **Runtime.** The brief preferred mlx-vlm. It runs the model correctly, but its trainer (version 0.7.11) does not
  apply the causal mask to SmolVLM, so the model learns to read the answer from its input. Every run uses PyTorch
  instead. Details and checks: `notes/runtime_decision.md`.
- **Memory limits on a 16 GB Mac.**
  - The first try at training the vision encoder too (`full_vision_v1`, longest edge 2048, cap 0.8) ran out of GPU
    memory at step 13. The Mac had also slept for 2 hours during that run (lid closed, on battery). That run was
    stopped and not used.
  - In round 2 it fit, even at longest edge 2560. It used cap 1.0 and the cheaper loss computation described in the
    next point. The memory test before the run peaked at 10.59 GiB of the 11.84 GiB allowed.
  - The 2560 run first ran out of memory at step 47 under cap 0.9. It was resumed from its safety copy at step 25
    with cap 1.0 (`mps_memory_history` in its `train_config.json`). Before that, the loss was changed to compute
    scores only at the answer positions, which gives the same value and uses about 1 GB less.
  - The 500M (round 3) does not fit with AdamW at all: its two fp32 optimizer states take 4 GB. Adafactor was used
    instead. The first 500M run still ran out of memory at step 39: with 4 receipts per optimizer step, the earlier
    receipts' gradients stay in memory, and a receipt with 21 image tiles as the 2nd to 4th of a step peaked at
    11.3–11.6 GiB. The fix was to run the vision encoder on 8 tiles at a time (`--vision-chunk 8`), which gives the
    same result up to rounding and peaked at 9.0 GiB on the same steps (9.6 GB at most over the whole run,
    `train_log.csv`). The failed attempt's log is kept
    (`notes/round3_attempt1_oom_train_log.csv`); the measurements are in `notes/round3_plan.md`.
- **Files deleted during the project.** On 2026-11-13 the `notes/` folder and 4 output folders were deleted by
  something outside this project's scripts. They were restored from git (`git checkout HEAD -- ...`) and are
  unchanged.
- **Running on a phone was not tested.** The user plans an on-device app later. The final model's saved weights are
  2.0 GB in fp32 (1.0 GB in bf16); no export, quantization or phone timing was done in this project.
- **Assistant access.** The pipeline itself is fully local. The coding assistant that wrote the scripts read train
  labels and model outputs as text while debugging and for the error analysis. It never opened a receipt image.
  This is everything it saw of the test split:
  - **Round 1, after its test answers were written:**
    - the summary and per-field scores
    - counts made from the per-receipt scores, such as the empty-field counts
    - the model's own text for the 9 invalid answers
    - the one label value that the schema check printed (receipt348's total)
  - **Between the first two test runs:** one row of the round-1 per-receipt file, printed by mistake (receipt1's
    company label and the round-1 prediction). Every round-2 setting was already fixed by then.
  - **Round 2, after its test answers were written:** the same kinds of totals, and the model's own text near the
    error in the 6 invalid answers.
  - **Round 3, after its test answers were written:** the same kinds of totals (summary, per-field, bootstrap and
    paired-comparison files, counts from the per-receipt flags, timing), and the model's own text near the error in
    the 2 invalid answers. Nothing of the test split was seen between the round-2 and round-3 runs beyond what is
    listed above (the full list is also in `notes/round3_plan.md`).
  - `notes/round2_plan.md` and `FINAL_CONFIG_ROUND2.md` say only the summary scores were seen between the runs.
    That is incomplete; the list above is the full one. None of it was used for a round-2 or round-3 choice.
- **Test reruns: two more runs, each with a new model.** The test split was run three times: round 1 with
  `FINAL_CONFIG.md`, round 2 with `FINAL_CONFIG_ROUND2.md` and round 3 with `FINAL_CONFIG_ROUND3.md`.
  - Rounds 2 and 3 are not the same settings run again. Each is a new model, trained after the previous test result
    was known, because the user asked to keep improving.
  - That is a change after seeing a test result. The brief does not allow that without saying so, so it is said here.
  - The earlier results are reported unchanged next to the later ones. Nothing was changed after the round-3 result.
  - The round-3 model is the final model because the fixed rule picked it on dev100 (its dev100 score had to beat
    round 2's 87.86% for the test to be run at all), not because of its test score.
  - The round-1 CPU speed check has 2 timings spoiled by the Mac sleeping (see [Speed](#speed)). They were left out,
    not rerun.
- **Timing depends on what else the Mac is doing.** The 256M measured between 1.65 and 2.35 s per receipt across
  dev100 runs, and 1.71 s and 1.98 s in its two test runs; the 500M measured 2.67–2.72 s.
