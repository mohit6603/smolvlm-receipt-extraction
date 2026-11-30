# Technical report: receipt information extraction with SmolVLM (256M and 500M)

> This is the full experiment log behind the project: every round, every dev and test run, the scoring rules, the error
> analysis and the caveats. For a short overview, setup and the demo, see the [main README](../README.md). File paths
> in this report are relative to the repository root.

The model reads a receipt image and returns one JSON object with 8 fields, in the same format as the label files:
- company
- date
- address
- tax_number
- line_items (each with description, quantity, unit_price, amount)
- total
- tax_amount
- service_charge

The final model is [SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct), fine-tuned
on this project's train receipts, with the receipt's OCR text in the prompt next to the image. This is the author's
design: OCR text + image + prompt -> SmolVLM -> JSON. The OCR text comes from RapidOCR (PP-OCRv6 small models), made
by the author. The model is 16 times smaller than the Qwen3-VL-4B model used in the earlier project. Rounds 1 to 4
(SmolVLM-256M without OCR, SmolVLM-500M, and SmolVLM-256M with Google ML Kit OCR) are kept below. This report compares
the models honestly.

Everything runs locally on a MacBook Air (Apple M5, 16 GB) with PyTorch on the Apple GPU. This project's pipeline sent no receipt image
or label to an online model or API. It downloaded Python packages, the official model weights and, for round 4's
OCR, the Flutter app's packages (Google ML Kit with its bundled OCR model). The round-5 OCR text was made by the author
on their own machine. Details and caveats are under [Data handling](#data-handling) and
[Known limitations](#known-limitations).

## Result

**The 90% target is reached on the test split, by a small margin.** The final model (round 5) scores **90.36%
overall accuracy** on 360 test receipts (95% range 88.77–91.87%). On dev100, the 100 train receipts on which it was
chosen, it scored 92.00%. The range still includes values just below 90%, so the test split alone cannot rule out
that the true accuracy on receipts like these is slightly under the target.

The test split was run five times. Each time, the model and every setting were chosen on train receipts only (dev100)
and frozen before the run:
- **Round 1** (`FINAL_CONFIG.md`): SmolVLM-256M, the vision encoder frozen. 79.23% overall (370
  receipts).
- **Round 2** (`FINAL_CONFIG_ROUND2.md`): SmolVLM-256M, the vision encoder trained too.
  86.25% (370).
- **Round 3** (`FINAL_CONFIG_ROUND3.md`): SmolVLM-500M, the vision encoder trained too, with Adafactor (lr 3e-4)
  instead of AdamW. 89.31% (370).
  After this run the author ruled out the 500M: their phone app needs the 256M.
- **Round 4** (`FINAL_CONFIG_ROUND4.md`): SmolVLM-256M with Google ML Kit OCR lines and their
  boxes in the prompt. 85.71% (360).
- **Round 5, the final model** (`FINAL_CONFIG_ROUND5.md`): SmolVLM-256M with the author's
  RapidOCR row text in the prompt. 90.36% (360).

**Why there are five test runs.**
- The brief asked for one test run. After each result, the author asked to keep improving the model.
- Round 1 followed the brief's phases and froze `FINAL_CONFIG.md` before its test run. Rounds 2–5 each had a plan
  committed before any score of that round, with the rule for picking the epoch and for whether to run the test at all
  (`notes/round2_plan.md` to `notes/round5_plan.md`). These files were removed from the folder after the last test
  run and are kept in git (see [Where everything is](#where-everything-is)).
- Round 5 exists because the author said round 4 had not used the OCR the way they meant, and gave their own OCR text
  (`ocr_dataset/`).
- Rounds 4 and 5 ran on 360 of the 370 test receipts. Before any round-4 test output existed, the author kept 10 aside
  for their own manual testing (`splits/test_manual10.txt`).
- The earlier results are kept below as they were. Reporting only the best of five test runs would make the model look
  better than it is, so all five are shown. With five tries on the same receipts, even the best one is a little
  optimistic.

| Test split, the same 360 receipts | Round 1 (256M) | Round 2 (256M) | Round 3 (500M) | Round 4 (256M + ML Kit OCR) | **Round 5 (256M + RapidOCR text, final)** |
|---|---|---|---|---|---|
| **Overall accuracy** (headline, see [Scoring rules](#scoring-rules)) | 79.33% (77.06–81.55%) | 86.35% (84.40–88.21%) | 89.33% (87.70–90.83%) | 85.71% (83.57–87.74%) | **90.36%** (88.77–91.87%) |
| Exact accuracy | 77.06% | 83.53% | 86.07% | 82.66% | 86.83% (85.24–88.37%) |
| 95%-similar accuracy | 83.93% | 89.76% | 92.70% | 88.89% | 92.54% |
| Line-item F1 | 38.57% | 55.35% | 60.92% | 56.43% | 56.61% (precision 58.74%, recall 54.63%) |
| Receipts with every line item right | 23.33% | 39.72% | 44.72% | 43.89% | 43.06% |
| Receipts with all 7 single-value fields right (overall rule) | 115 | 172 | 197 | 179 | 207 (57.5%) |
| Receipts with all 8 fields right (strict) | 11.39% | 19.72% | 22.50% | 21.67% | 24.72% |
| Valid JSON output | 97.50% (351 of 360) | 98.33% (354) | 99.44% (358) | 97.78% (352) | 99.17% (357) |
| Speed on the Apple GPU (model only) | 1.71 s per receipt | 1.99 s | 2.67 s | 2.10 s | 1.88 s (see [Speed](#speed)) |
| Peak memory | 2.59 GB | 2.58 GB | 2.61 GB | 2.67 GB | 2.67 GB |

| Field, overall rule (exact in brackets where it differs) | Round 1 | Round 2 | Round 3 | Round 4 | **Round 5** |
|---|---|---|---|---|---|
| company | 75.56% (73.61%) | 82.78% (80.00%) | 85.28% (83.06%) | 82.22% (80.00%) | 84.72% (81.39%) |
| date | 89.72% | 94.44% | 93.89% | 93.89% | 95.28% |
| address | 48.61% (35.00%) | 63.06% (46.11%) | 69.72% (49.17%) | 64.72% (45.56%) | 73.33% (51.94%) |
| tax_number | 77.50% (77.22%) | 84.72% | 89.44% | 85.28% | 95.28% |
| total | 80.28% | 90.56% | 91.39% | 87.78% | 91.94% |
| tax_amount | 88.61% | 91.94% | 96.94% | 90.00% | 93.61% |
| service_charge | 95.00% | 96.94% | 98.61% | 96.11% | 98.33% |

Rounds 1–3 were scored again on these 360 receipts for this table (`results/test_smol_round4_ocr/same360_*/`); their
results on all 370, as first reported, are under Round 3, Round 2 and Round 1 below.

The final model (round 5):
- **Better than the 256M without OCR, on the same receipts.**
  - Against round 2 the paired difference in overall accuracy is +4.01 points (95% range +2.26 to +5.83,
    `results/test_smol_round5_rapidocr/compare_with_round2.csv`). Round 5 is better on 109 receipts, worse on 48 and
    the same on 203.
  - Against round 4 (ML Kit OCR) it is +4.64 points (+2.98 to +6.35; better on 103, worse on 35). Against round 1 it
    is +11.03 (+8.97 to +13.10).
- **Level with the 500M at half the size.** Against round 3 the difference is +1.03 points (95% range −0.60 to
  +2.62; better on 81 receipts, worse on 55), so neither is clearly ahead. Round 3 also used a different optimizer
  (Adafactor), so this is not a pure size comparison.
- **What the OCR text changed, against round 2 on the same 360.**
  - All seven single-value fields went up, most of all tax_number (84.72% → 95.28%) and address (63.06% → 73.33%;
    exact 46.11% → 51.94%). Company rose from 82.78% to 84.72% and total from 90.56% to 91.94%.
  - Line-item F1 rose only 1.26 points (55.35% → 56.61%); receipts with every line item right rose 3.34 points
    (39.72% → 43.06%).
- **dev100 vs test.** 92.00% on dev100 and 90.36% on test, 1.6 points lower (rounds 1–3 on all 370 receipts, as first reported: 3.2, 1.6
  and 1.0; round 4 on the 360: 4.6).
  The guess written in `FINAL_CONFIG_ROUND5.md` before the test was 1 to 5 points below dev100.
- **Per receipt, under the overall rule:**
  - 207 of 360 test receipts (57.5%) have all 7 single-value fields right.
  - 97 have one field wrong, 38 have two wrong, and 15 have three or more wrong.
  - 3 (the invalid answers) are wrong on every field.
- **Invalid answers (3 of 360)**, from `outputs/test_smol_round5_rapidocr/timing.csv` and `raw/`:
  - 1 has an inner quote that is not escaped: `"description":"M'MAN RULE TIMBANG 1E"",...`.
  - 1 has a broken amount: `"amount":"1];"`.
  - 1 repeats line items until the 934-token limit: 22 items with 4 different descriptions.
- **Empty fields.** The model filled a field that the label leaves empty 5 times (tax_amount 3, tax_number 2). It
  left a field empty that the label has 7 times (tax_number 4, service_charge 3).
- **What the score covers.** SROIE receipts (Malaysian shop receipts, mostly scanned) with the author's RapidOCR text,
  made beforehand for every image. A new photo needs the same OCR first ([Demo](#demo-web-page-and-app)). Phone
  photos and other receipt types were not tested.

All round-5 numbers come from `results/test_smol_round5_rapidocr/` (`summary.csv`, `per_field.csv`, `bootstrap.csv`,
`compare_with_round1.csv` to `compare_with_round4.csv`, and the per-receipt match flags in `per_receipt.csv`) and
`outputs/test_smol_round5_rapidocr/` (`timing.csv`, and `raw/` for the 3 invalid answers);
`notes/round5_scripts/round5_numbers.py` prints them (`round5_numbers.txt`).

### Round 4 (fourth test run): SmolVLM-256M with ML Kit OCR lines in the prompt

`FINAL_CONFIG_ROUND4.md`. After round 3 the author ruled out the 500M (their phone app needs
the 256M) and asked for their own design: OCR text with the position of each line, the image and the prompt go into
SmolVLM-256M, which writes the JSON. The OCR was Google ML Kit text recognition v2 (the Flutter app's on-device OCR),
run in the iOS simulator: one prompt line per OCR line, written `[left,top,right,bottom] text` with the box on a
0–1000 scale, in reading order (`notes/round4_plan.md`). The model was trained with round 2's recipe. On dev100 it
scored 90.29% (epoch 4 of 5), the first 256M model to reach 90% there.

- **Test: 85.71% overall on 360 test receipts** (95% range 83.57–87.74%), exact 82.66%, line-item F1 56.43%.
  That is 4.6 points below dev100, the biggest drop of all rounds. The guess written in `FINAL_CONFIG_ROUND4.md`
  before the test was 1 to 3 points below dev100. dev100 had been used to choose this design (the OCR analysis in
  `notes/round4_plan.md`) as well as the epoch; why the gap is so large this time was not measured.
- **No better than round 2 on the same receipts.** The paired difference in overall accuracy is −0.63 points (95%
  range −2.66 to +1.35, `results/test_smol_round4_ocr/compare_with_round2.csv`): better on 78 receipts, worse on 82,
  the same on 200. Against round 3 (the 500M) it is −3.61 points (−5.56 to −1.75); against round 1, +6.39 (+4.21
  to +8.57).
- **What moved, against round 2 on the same 360 receipts** (net number of receipts in brackets): five of the seven
  fields went down: total (90.56% →
  87.78%, 10 receipts), tax_amount (91.94% → 90.00%, 7), service_charge (96.94% → 96.11%, 3), company (82.78% →
  82.22%, 2) and date (94.44% → 93.89%, 2). Two went up: address under the overall rule (63.06% → 64.72%, 6) and
  tax_number (84.72% → 85.28%, 2). Receipts with every line item right rose from 39.72% to 43.89% (line-item F1
  55.35% → 56.43%).
- **Why 360 receipts.** On 2026-11-23, while the dev100 scoring was running and before any round-4 test output
  existed, the author asked to keep 10 test images aside for their own manual testing: `splits/test_manual10.txt`,
  the 7 they had copied to `new_receipts/` earlier (receipt1, 3, 4, 7, 8, 12 and 16) and 3 drawn at random with
  seed 0 (receipt71, 567 and 611). The test ran on the other 360 (`splits/test360.txt`). Rounds 1–3 were scored again
  on the same 360 for the comparisons (`results/test_smol_round4_ocr/same360_*/`); their own folders are unchanged.
- **Per receipt, under the overall rule:** 179 of 360 test receipts (49.7%) have all 7 single-value fields right
  (round 2 on the same 360: 172). 89 have one field wrong, 52 have two wrong and 32 have three or more wrong; 8 (the
  invalid answers) are wrong on every field.
- **Invalid answers (8 of 360; none of 100 on dev100)**, from `outputs/test_smol_round4_ocr/timing.csv` and `raw/`.
  They hold 56 of the 2,520 field scores, so at most 2.2 points of overall accuracy (about 1.9 points if those
  receipts had been read as well as the other 352).
  - 3 repeat line items until the 934-token limit: 24 items with 12 different descriptions, 22 with 7, and 22 with 4.
  - 5 break the JSON with a misplaced or missing quote mark or bracket: an inner quote that is not escaped
    (`"STEL670 HEATGUN 2000W "STANLEY""`), a stray `")` (`"100 PLUS CAN 325ML (ICE")"` and `"A2F1")"`), a
    description split by `":"` (`"SUGARCA":"CE")"`), and a company without its closing quote
    (`"company":"UNIT G-SB,"date":...`).
- **Empty fields.** The model filled a field that the label leaves empty 9 times (tax_number 5, tax_amount 4), and
  left a field empty that the label has 7 times (service_charge 5, tax_number 1, tax_amount 1).
- **OCR time.** ML Kit read all 370 test images in about 19 s in the iOS simulator on this Mac
  (`notes/round4_scripts/ocr_test.log`). The model took 2.10 s per receipt (median 2.00 s, max 7.27 s; round 2:
  1.99 s on the same receipts): the OCR lines make the prompt about 1,300 tokens longer (2,443 tokens on average,
  image included, against 1,123).

All round-4 test numbers come from `results/test_smol_round4_ocr/` (`summary.csv`, `per_field.csv`, `bootstrap.csv`,
`compare_with_round1.csv`, `compare_with_round2.csv`, `compare_with_round3.csv`, the per-receipt match flags in
`per_receipt.csv`, and `same360_*/` for rounds 1–3 on the same 360), from `outputs/test_smol_round4_ocr/timing.csv`
and from `outputs/test_smol_round2_vision/timing.csv` (round 2's time on the same 360).
`notes/round4_scripts/round4_numbers.py` prints them (`round4_numbers.txt`), except the item counts of the 3
answers that hit the token limit (counted in their `raw/` text) and the OCR time (`notes/round4_scripts/ocr_test.log`).

### Round 3 (third test run), as reported before round 4

`FINAL_CONFIG_ROUND3.md`. SmolVLM-500M, trained like round 2 but with Adafactor (lr 3e-4) instead of
AdamW, and the vision encoder run 8 tiles at a time. As reported then: **89.31% overall on all 370 test receipts** (95% range 87.72–90.81%), and
90.29% on dev100; the 90% target was not reached. After this run the author ruled out the 500M (their phone app needs
the 256M). The tables below are on all 370 receipts, as first reported; rounds 1–3 on the same 360 receipts as
rounds 4 and 5 are in the table at the top of this section.

| Test split, all 370 receipts (as first reported) | Round 1 (256M) | Round 2 (256M) | **Round 3 (500M)** |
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

The round-3 model:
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
Qwen's test answers from the earlier project (`outputs/test_final/`, kept in git history: `git archive 530e647
outputs/test_final`) were scored again on the same 360 receipts
as rounds 4 and 5 (`results/test_smol_round5_rapidocr/same360_qwen3vl4b_test_final/`); on all 370 it scored 96.22%.

| | Qwen3-VL-4B | SmolVLM-256M, round 2 | SmolVLM-500M, round 3 | **SmolVLM-256M + OCR text, round 5 (final)** |
|---|---|---|---|---|
| Model size | 4 billion weights (8-bit, 4.8 GB) | 256 million weights (bf16, 0.5 GB) | 507 million weights (bf16, 1.0 GB) | 256 million weights (bf16, 0.5 GB), plus RapidOCR (32 MB) |
| Input | image | image | image | image + RapidOCR text, made beforehand |
| dev100 overall, fine-tuned | 97.29% | 87.86% | 90.29% | 92.00% |
| dev100 line-item F1, fine-tuned | 84.98% | 61.73% | 61.93% | 63.51% |
| **Test overall accuracy, same 360 receipts** | **96.27%** (95.32–97.10%) | 86.35% (84.40–88.21%) | 89.33% (87.70–90.83%) | **90.36%** (88.77–91.87%) |
| Test exact accuracy | 92.54% | 83.53% | 86.07% | 86.83% |
| Test 95%-similar accuracy | 97.50% | 89.76% | 92.70% | 92.54% |
| Test line-item F1 | 83.81% | 55.35% | 60.92% | 56.61% |
| Test receipts with all 8 fields right | 44.72% | 19.72% | 22.50% | 24.72% |
| Test valid JSON | 99.72% (359 of 360) | 98.33% (354) | 99.44% (358) | 99.17% (357) |
| Speed per receipt (Apple GPU) | about 21 s | 1.99 s | 2.67 s | 1.88 s, plus the OCR (about 1–3 s on this Mac's CPU) |
| Peak memory | 6.4 GB | 2.58 GB | 2.61 GB | 2.67 GB |

Per field on the same 360 test receipts, overall rule (exact in brackets where it differs):

| Field | Qwen3-VL-4B | SmolVLM round 2 | SmolVLM round 3 | SmolVLM round 5 (final) | Gap, round 5 vs Qwen |
|---|---|---|---|---|---|
| company | 95.00% (92.78%) | 82.78% (80.00%) | 85.28% (83.06%) | 84.72% (81.39%) | −10.3 |
| date | 98.89% | 94.44% | 93.89% | 95.28% | −3.6 |
| address | 88.61% (64.72%) | 63.06% (46.11%) | 69.72% (49.17%) | 73.33% (51.94%) | −15.3 |
| tax_number | 94.44% | 84.72% | 89.44% | 95.28% | +0.8 |
| total | 98.61% | 90.56% | 91.39% | 91.94% | −6.7 |
| tax_amount | 98.89% | 91.94% | 96.94% | 93.61% | −5.3 |
| service_charge | 99.44% | 96.94% | 98.61% | 98.33% | −1.1 |
| Receipts with all 7 single-value fields right | 78.6% (283 of 360) | 47.8% (172) | 54.7% (197) | 57.5% (207) | −21.1 |

On the same receipts, round 5 is 5.91 points below Qwen (95% range −7.50 to −4.37,
`results/test_smol_round5_rapidocr/compare_with_qwen.csv`): better on 23 receipts, worse on 119.

Notes on the comparison:
- Qwen ran with MLX (8-bit weights); SmolVLM ran with PyTorch (bf16 weights). Memory is measured differently in the two
  runtimes: SmolVLM's number is the GPU driver's allocated memory, sampled during each receipt.
- Qwen's numbers on the 360 come from scoring its earlier test answers again with the same scorer; its dev100, speed
  and memory numbers come from the earlier project's README and results, not from a rerun here.
- Round 5 needs an OCR step before the model; Qwen and SmolVLM rounds 1–3 read the image alone.
- The 500M was not run on dev100 without fine-tuning. The 256M scored 0.29% that way (it cannot keep to the format),
  and the round-3 plan went straight to fine-tuning.

## Verdict

**SmolVLM-256M with the author's OCR text reaches the target, just.** The final model (round 5) scores 90.36% overall
on 360 test receipts.
- Its 95% range (88.77–91.87%) still includes values below 90%, so the target is reached by the measured score, not
  beyond doubt. It is also the best of five test runs on the same receipts, which makes it a little optimistic.
- It is 5.9 points below Qwen3-VL-4B on the same receipts (96.27%; 95% range of the difference −7.50 to −4.37).
- Line items are the weakest part (F1 56.61% against 83.81% for Qwen). Only 24.72% of receipts are fully right,
  against 44.72% for Qwen.

What it does well:
- The model takes 1.88 s per receipt against about 21 s for Qwen, and needs less than half the memory (2.67 GB
  against 6.4 GB). With the OCR (about 1–3 s on this Mac's CPU) it is still 4 to 7 times faster. The model is 0.5 GB in
  bf16 and the OCR models are 32 MB.
- After fine-tuning it almost always returns valid JSON in the right format (99.17%).
- Tax number (95.28%, a little above Qwen's 94.44%), date (95.28%), service charge (98.33%), tax amount (93.61%)
  and total (91.94%) are right more than 9 times in 10.

Why the OCR text helped this time and not in round 4:
- The small model mostly fails at reading: one wrong letter or digit, lines skipped in long addresses (see
  [Error analysis](#error-analysis)). Good OCR text lets it copy the characters instead of reading them from pixels.
- The RapidOCR text holds 546 of the 595 non-null dev100 label values word for word; the ML Kit lines of round 4
  held 409 (`notes/round5_plan.md`). It also keeps each receipt row on one line (`TOTAL AMT.  RM  60.31`), while
  round 4 split rows into separate lines with box numbers in between.
- The gain is in the fields that are copied from the receipt: tax number +10.6 points and address +10.3 against
  round 2 on the same receipts. Line-item F1 rose only 1.3 points.

What still limits it:
- Company (84.72%) and address (73.33%; exact 51.94%) are the weakest single-value fields: the model has to pick the
  right lines, and the labelled company is not always the biggest text on the receipt (Error analysis, example 3).
- Line items: F1 56.61%. The big line-item gains came from the image side in rounds 1 and 2 (more pixels, training
  the vision encoder); the OCR text did not add to them.
- New photos need the same OCR first. The test used the author's OCR text, made beforehand. For new photos the demo
  groups RapidOCR's output into rows with its own rule, which rebuilds 521 of the 600 train files exactly
  ([Demo](#demo-web-page-and-app)).

Recommendation:
- **Use SmolVLM-256M with the OCR text (round 5) for the phone app the author plans.** It is the only model that reached
  90% on the test split within the 256M limit, and it is fast. Keep the editable review screen: about 4 in 10
  receipts still have at least one wrong single-value field.
- **Use Qwen3-VL-4B when accuracy matters most.** It is still clearly ahead, though about 1 in 5 of its receipts
  still has a wrong single-value field (283 of 360 fully right).
- The 500M (round 3) is no longer needed: round 5 is level with it on the same receipts at half the size.

## Where everything is

```
.
├── README.md                        project overview, quick start and demo
├── docs/TECHNICAL_REPORT.md         this report
├── docs/assets/                     figures and screenshots used by the README
├── examples/                        sample receipts with their OCR text and the model's JSON output
├── requirements.txt                 exact Python packages used (Apple Silicon Mac)
├── train/receipt_images/            600 input images (receiptN.jpg)
├── train/receipt_labeled_text/      600 labels (receiptN.json)
├── test/receipt_images/             370 input images, run at the end of each tested round (rounds 1–3: all 370;
│                                    from round 4 on: the 360 in splits/test360.txt)
├── test/receipt_labeled_text/       370 labels, opened only after the test run
├── reference/                       files from the earlier project: scorer, dev100 list, prompts
├── splits/
│   ├── dev100.txt                   the 100 dev receipts (every 6th train receipt)
│   ├── finetune_train.txt           498 receipts used for fine-tuning
│   ├── finetune_val.txt             99 receipts used for the validation loss (dev100 minus receipt729)
│   ├── test360.txt                  the 360 test receipts used from round 4 on
│   └── test_manual10.txt            10 test receipts kept aside for the author's manual testing
├── ocr/mlkit/{train,test}/          round 4: ML Kit OCR lines with boxes, one JSON per image (src/collect_ocr.py)
├── ocr_dataset/{train,test}/        round 5: the author's RapidOCR output, <name>.txt (row text, used) and <name>.json
│                                    (boxes, texts, scores); ocr_run.log is their run's log
├── app/receipt_scanner/             the Flutter app (camera or gallery, editable fields); its
│                                    integration_test/ocr_lines_test.dart is the ML Kit OCR export of round 4
├── demo/                            local demo: model server, web page, RapidOCR rows for new photos (see Demo)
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
│   ├── make_finetune_data.py        builds finetune/train.jsonl and val.jsonl (--ocr-dir, --ocr-txt-dir: with OCR)
│   ├── collect_ocr.py               turns the ML Kit OCR export's log into ocr/mlkit/<split>/
│   └── finetune.py                  LoRA or full fine-tuning on this Mac (256M or 500M)
├── finetune/                        train.jsonl (498), val.jsonl (99); not kept, made by make_finetune_data.py when
│                                    needed (finetune_ocr/ and finetune_ocr5/: the same with the OCR of rounds 4 and 5)
├── models/
│   ├── SmolVLM-256M-Instruct/       official weights, 0.5 GB (not in git, see Setup)
│   ├── SmolVLM-500M-Instruct/       official weights, 1.0 GB (not in git, see Setup)
│   ├── SmolVLM-*-Instruct.sha256    checksums of the downloaded files
│   └── ft/<name>/                   train_config.json and train_log.csv (in git); the chosen epochN/ weights of each
│                                    tested round (not in git, see Setup)
├── outputs/<run>/receiptN.json      model output, same name as the input image
├── outputs/<run>/raw/receiptN.txt   raw model text for every image
├── outputs/<run>/timing.csv         seconds, tokens, memory and validity per image
├── outputs/<run>/run_config.json    every setting of the run
├── results/<run>/                   summary.csv, per_field.csv, per_receipt.csv, errors.csv, line_items.csv
├── results/experiments.csv          one row per dev100 run
└── notes/                           Phase 0 checks, suspected label errors, the round-3 first attempt's log (out
    │                                of memory)
    ├── round3_scripts/              the scripts that ran round 3 overnight, and their log
    ├── round4_scripts/              the same for round 4 (and round4_numbers.py: the totals in this report)
    └── round5_scripts/              the same for round 5
```

**Frozen settings and plans, kept in git.** Each round's plan and frozen settings were written and committed before
that round's training or test run. On 2026-11-24, after the last test run, these files were removed from the folder
to keep it tidy. They are unchanged in git:

| File | What it is | Read it with |
|---|---|---|
| `FINAL_CONFIG.md` | round 1: the frozen settings, written before the first test run | `git show 9b51957:FINAL_CONFIG.md` |
| `FINAL_CONFIG_ROUND2.md` | round 2: the same, before the second test run | `git show 7428914:FINAL_CONFIG_ROUND2.md` |
| `FINAL_CONFIG_ROUND3.md` | round 3 (500M): before the third test run | `git show 4a221aa:FINAL_CONFIG_ROUND3.md` |
| `FINAL_CONFIG_ROUND4.md` | round 4 (256M + ML Kit OCR): before the fourth test run | `git show daf521c:FINAL_CONFIG_ROUND4.md` |
| `FINAL_CONFIG_ROUND5.md` | round 5 (the final model): before the fifth test run | `git show 97c53aa:FINAL_CONFIG_ROUND5.md` |
| `notes/round2_plan.md` to `notes/round5_plan.md` | each round's plan and selection rule, written before its training | `git show f42f71e:notes/round2_plan.md`, `2ed97cb:notes/round3_plan.md` (as fixed before training; `5d63c90` adds the memory, chunking and learning-rate results), `95e4d17:notes/round4_plan.md`, `4ccbe95:notes/round5_plan.md` |
| `notes/runtime_decision.md` | why PyTorch and not mlx-vlm (see [Known limitations](#known-limitations)) | `git show 1da53fa:notes/runtime_decision.md` |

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

The fine-tuned models are not in git (saved in fp32). The final model is published as a GitHub release asset
(`v1.0.0`, with SHA-256 checksums; see Quick start in the [README](../README.md#quick-start)):
- `models/ft/full256_rapidocr_2560_5ep/epoch4/`: the final model (round 5), 1.0 GB. Rebuilding it takes about 5 h 15
  min.
- `models/ft/full256_ocr_2560_5ep/epoch4/`: the round-4 model (ML Kit OCR), 1.0 GB, about 6 h 40 min.
- `models/ft/full500_vision_2560_5ep_lr3e-4/epoch5/`: the round-3 model (500M), 2.0 GB, about 5 hours.
- `models/ft/full_vision_2560_5ep/epoch5/`: the round-2 model, 1.0 GB, about 5 h 40 min.
- `models/ft/full_v1_2560_5ep/epoch3/`: the round-1 model, 1.0 GB, about 80 minutes.

Keep these folders, or rebuild them with the training commands below. Retraining on the same Mac and versions should
give a very similar model, but GPU arithmetic is not guaranteed to be bit-identical. Only these chosen checkpoints are
kept: the weights of the other epochs and runs (their dev100 scores are in `results/`) were deleted on 2026-11-24 to
free about 50 GB; the project folder is now about 10 GB, Python environments and git included.

New photos need RapidOCR first. It goes in its own environment, so the project's `.venv` stays exactly as listed in
`requirements.txt`; its PP-OCRv6 small models come inside the Python package:

```bash
python3.13 -m venv .venv-ocr && .venv-ocr/bin/pip install rapidocr onnxruntime   # used: rapidocr 3.10.0, onnxruntime 1.32.0
```

## Run the model on new images

The final model needs the receipt's OCR text next to the image:

```bash
# 1. OCR: one <name>.txt per image, rows in the same format as ocr_dataset/ (see Setup for .venv-ocr)
.venv-ocr/bin/python demo/rapidocr_rows.py --images-dir ~/Desktop/new_receipts --out-dir ocr/new_receipts
# 2. The model
caffeinate -i -s .venv/bin/python src/run_model.py --images-dir ~/Desktop/new_receipts --run new_receipts \
    --model models/ft/full256_rapidocr_2560_5ep/epoch4 --longest-edge 2560 --ocr-txt-dir ocr/new_receipts
```

The answers are written to `outputs/new_receipts/receiptN.json` (one per image, same name). Use the same
`--longest-edge 2560` the model was trained with. The script never reads labels. Add `--device cpu` to run without
the GPU (much slower, see [Speed](#speed)). The models of rounds 1–3 run without the OCR step (round 3 also needs
`--base-model models/SmolVLM-500M-Instruct`).

For one receipt at a time, with editable fields, use the demo page or the Flutter app ([Demo](#demo-web-page-and-app)).
The demo's rows are grouped by its own rule, which rebuilds 521 of the 600 train `.txt` files of `ocr_dataset/`
exactly; the author's own row script is not in this project.

`caffeinate -i -s` keeps the Mac awake. A closed lid still sleeps the Mac, so keep it open for long runs.

## Demo: web page and app

The final model runs on this Mac and fills the 8 fields from a photo, as an editable form. It takes the same steps as
the test run (`src/run_model.py --ocr-txt-dir`): the OCR row text and the image go into the model, and the answer is
checked and cleaned by the same code. Nothing leaves the Mac, and no label is read. RapidOCR must be installed in
`.venv-ocr` first (see [Setup](#setup)).

```bash
caffeinate -i -s .venv/bin/python demo/server.py --model models/ft/full256_rapidocr_2560_5ep/epoch4
# wait for "ready: http://127.0.0.1:8000", then open that address in a browser
```

- **Web page.** Pick one of the 10 test receipts kept aside for manual testing (`splits/test_manual10.txt`; they use
  their OCR text from `ocr_dataset/test/`, exactly as in the test run), or **Upload / take photo**: RapidOCR reads
  the photo on this Mac first (`demo/rapidocr_rows.py`, about 1–3 s). The model takes about 2 s per receipt on the Apple GPU
  (round-5 test run: 1.88 s mean, see [Speed](#speed)). Every field can be edited, edited fields are outlined, and "Copy JSON" gives the 8-key JSON with the edits.
- **Flutter app.** The app can use the same server (see [The Flutter app](#the-flutter-app)).
- `--host 0.0.0.0` also lets a phone on the same Wi-Fi open `http://<this Mac's IP>:8000` and use its camera. Office
  Wi-Fi often blocks this; the app's USB route avoids it.
- `--ocr none --model models/ft/full_vision_2560_5ep/epoch5` runs the round-2 model, which reads the image alone.
- The limits for new photos are under [Known limitations](#known-limitations) (OCR for new photos).

## The Flutter app

`app/receipt_scanner` (Android and iOS): take a photo of a receipt or pick one from the gallery, and the app shows the
8 fields as text boxes, so a wrong value can be corrected before saving. Saved receipts are listed on the home
screen. The design is Concept B from `notes/ui_concepts.html`: soft gray background, white cards, indigo accent.

It reads a receipt in one of two ways:
- **On the phone (the default).** Google ML Kit text recognition (bundled model) turns the photo into lines, and
  written rules pick out the fields (`lib/services/receipt_parser.dart`). Fields the rules are unsure about get an
  amber CHECK chip: a total that does not match the items plus tax, a GSTIN whose check character does not match,
  or a field that was not found. On dev100 the rules score 60.29% overall (date 83%, total 61%, company 56%,
  address 29%; line-item F1 2.55%; `results/app_mlkit_dev100/`), far below the fine-tuned model.
- **With the fine-tuned model on the Mac.** Built with `--dart-define=MODEL_SERVER=...`, the app sends each photo to
  `demo/server.py` (RapidOCR and the round-5 model) and fills the same screen. Tested in the iOS simulator with a
  train receipt: 2.8 s per receipt (`integration_test/server_extract_test.dart`).

```bash
cd app/receipt_scanner
# iOS simulator on this Mac (no camera there: use the gallery; drag receipt images onto the simulator to add them)
~/flutter/bin/flutter run -d SIMULATOR_ID --dart-define=MODEL_SERVER=http://127.0.0.1:8000
# Android phone over USB (USB debugging on): the phone's port 8000 is forwarded to the Mac
adb reverse tcp:8000 tcp:8000
~/flutter/bin/flutter run -d PHONE_ID --dart-define=MODEL_SERVER=http://127.0.0.1:8000
```

**Installing on a phone.**
- Android: `flutter build apk --release` writes `build/app/outputs/flutter-apk/app-release.apk` (about 83 MB, Android
  7.0 or newer), signed with a development key: fine for testing, not for the Play Store. The release build has no
  internet permission, so the model-server mode needs a debug run (`flutter run`).
- iPhone: open `ios/Runner.xcworkspace` in Xcode, choose your Apple ID as Team under Runner › Signing & Capabilities
  (a free one works for 7 days at a time; change the bundle ID `com.receiptscanner.receiptScanner` if Xcode says it is
  taken), pick the iPhone and press Run. Then trust the developer on the phone in Settings › General › VPN & Device
  Management.

**Building it.** Tested with Flutter 3.47.8 (`~/flutter`) and 3.50.0; Android needs Java 21
(`flutter config --jdk-dir /opt/homebrew/opt/openjdk@21`); `flutter test` runs 25 tests. Three things are already done
here and must be redone if `flutter create` regenerates the platform folders:
- iOS ML Kit model: ML Kit comes through Swift Package Manager, which cannot carry its model bundle, so
  `ios/Runner/MLKitResources/LatinOCRResources.bundle` is copied into the app and the Runner target gets the linker
  flags `-ObjC -all_load` (`tool/add_mlkit_resources.rb`). Without it the first scan crashes with "Invalid model path".
- Android shrinker rules: `android/app/proguard-rules.pro` tells R8 that ML Kit's Chinese, Devanagari, Japanese and
  Korean recognisers are left out on purpose.
- Android permissions: `RECORD_AUDIO` and `INTERNET` are removed in `android/app/src/main/AndroidManifest.xml`.

If an iOS build asks for a keychain password for github.com, Xcode is offering a saved GitHub login while it downloads
ML Kit's public packages. Deny it, and build with the keychain helper switched off:
`GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=credential.helper GIT_CONFIG_VALUE_0= flutter build ios --simulator`.

**Privacy.** Photos and saved receipts stay in the app's own storage. ML Kit's usage-statistics logging is removed on
Android; on iOS ML Kit may still send Google anonymous usage statistics, but not the photo or its text. In the
model-server mode the photo goes to the Mac and nowhere else.

**Indian receipts.** The 8 Indian bills the author photographed have no label files, so they could only be checked by
hand: with the on-device rules, the store, date and total were found on 6 of 8. Measuring them properly, and
training a model for them, needs labelled Indian receipts: 200–500 photos with their correct fields in the same 8-key
JSON as this project's labels.

**Measuring the on-device rules** on labelled receipts (from the project folder, iOS simulator booted):

```bash
ls "$PWD"/train/receipt_images/receipt2*.jpg > /tmp/list.txt     # absolute paths, one per line
(cd app/receipt_scanner && ~/flutter/bin/flutter test integration_test/extract_test.dart -d SIMULATOR_ID \
    --dart-define=LIST=/tmp/list.txt > /tmp/run.log)
python3 app/receipt_scanner/tool/collect_results.py /tmp/run.log my_run
.venv/bin/python src/evaluate.py --split train --run my_run --partial
```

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

# Round-3 model: the 500M, the same recipe, Adafactor, the vision encoder run 8 tiles at a time.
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

# Round 4: ML Kit OCR of the train images in the iOS simulator (LIST is a file of absolute image paths; needs the
# Flutter app's setup, see The Flutter app), then the 256M trained with the OCR lines in the prompt
(cd app/receipt_scanner && ~/flutter/bin/flutter test integration_test/ocr_lines_test.dart -d SIMULATOR_ID \
    --dart-define=LIST=/absolute/path/train_images.txt > ../../ocr_train.log)
.venv/bin/python src/collect_ocr.py ocr_train.log --images-dir train/receipt_images --out ocr/mlkit/train
.venv/bin/python src/make_finetune_data.py --ocr-dir ocr/mlkit/train --out finetune_ocr
PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 caffeinate -i -s .venv/bin/python src/finetune.py \
    --out models/ft/full256_ocr_2560_5ep --train finetune_ocr/train.jsonl --val finetune_ocr/val.jsonl \
    --method full --train-vision --grad-checkpoint --vision-chunk 8 --lr 2e-5 --epochs 5 --longest-edge 2560
# (dev100 runs of rounds 4 and 5: the dev100 commands above with --ocr-dir ocr/mlkit/train or --ocr-txt-dir
#  ocr_dataset/train, and without --base-model)

# Round 4 test run (the fourth test run, on the 360 receipts in splits/test360.txt); run by
# notes/round4_scripts/round4_select_and_test.py, which first OCRs the 370 test images as above into ocr/mlkit/test
caffeinate -i -s .venv/bin/python src/run_model.py --split test --names-file splits/test360.txt \
    --run test_smol_round4_ocr --model models/ft/full256_ocr_2560_5ep/epoch4 --longest-edge 2560 --ocr-dir ocr/mlkit/test
.venv/bin/python src/evaluate.py --split test --names-file splits/test360.txt --run test_smol_round4_ocr
.venv/bin/python src/bootstrap.py --run test_smol_round4_ocr
for OLD in test_smol_round2_vision test_smol_round3_500m test_smol_full_2560; do   # rounds 1-3 on the same 360
  .venv/bin/python src/evaluate.py --split test --names-file splits/test360.txt --run $OLD \
      --res-dir results/test_smol_round4_ocr/same360_$OLD
  .venv/bin/python src/bootstrap.py --run test_smol_round4_ocr/same360_$OLD
done
.venv/bin/python src/compare_runs.py --a test_smol_round4_ocr/same360_test_smol_round2_vision \
    --b test_smol_round4_ocr --out results/test_smol_round4_ocr/compare_with_round2.csv   # and round3, round1

# Final model (round 5): the author's RapidOCR text (ocr_dataset/) in the prompt, otherwise round 4's recipe
.venv/bin/python src/make_finetune_data.py --ocr-txt-dir ocr_dataset/train --out finetune_ocr5
PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 caffeinate -i -s .venv/bin/python src/finetune.py \
    --out models/ft/full256_rapidocr_2560_5ep --train finetune_ocr5/train.jsonl --val finetune_ocr5/val.jsonl \
    --method full --train-vision --grad-checkpoint --vision-chunk 8 --lr 2e-5 --epochs 5 --longest-edge 2560

# Round 5 test run (the fifth test run, on the same 360 receipts); run by notes/round5_scripts/round5_select_and_test.py
caffeinate -i -s .venv/bin/python src/run_model.py --split test --names-file splits/test360.txt \
    --run test_smol_round5_rapidocr --model models/ft/full256_rapidocr_2560_5ep/epoch4 --longest-edge 2560 \
    --ocr-txt-dir ocr_dataset/test
.venv/bin/python src/evaluate.py --split test --names-file splits/test360.txt --run test_smol_round5_rapidocr
.venv/bin/python src/bootstrap.py --run test_smol_round5_rapidocr
.venv/bin/python src/compare_runs.py --a test_smol_round4_ocr --b test_smol_round5_rapidocr \
    --out results/test_smol_round5_rapidocr/compare_with_round4.csv
.venv/bin/python src/compare_runs.py --a test_smol_round4_ocr/same360_test_smol_round2_vision \
    --b test_smol_round5_rapidocr --out results/test_smol_round5_rapidocr/compare_with_round2.csv   # and round3, round1

# Qwen3-VL-4B's earlier test answers (outputs/test_final in git) scored on the same 360, after the round-5 test run
mkdir -p /tmp/qwen && git archive 530e647 outputs/test_final | tar -x -C /tmp/qwen
.venv/bin/python src/evaluate.py --split test --run test_final --pred-dir /tmp/qwen/outputs/test_final \
    --names-file splits/test360.txt --res-dir results/test_smol_round5_rapidocr/same360_qwen3vl4b_test_final
.venv/bin/python src/bootstrap.py --run test_smol_round5_rapidocr/same360_qwen3vl4b_test_final
.venv/bin/python src/compare_runs.py --a test_smol_round5_rapidocr/same360_qwen3vl4b_test_final \
    --b test_smol_round5_rapidocr --out results/test_smol_round5_rapidocr/compare_with_qwen.csv
```

`run_model.py` and `finetune.py` can be stopped and restarted: `run_model.py` skips images it has already done, and
`finetune.py --resume` continues from the last safety copy (every 25 optimizer steps).

Round 3 ran overnight without anyone watching, by `notes/round3_scripts/overnight_round3.sh`: it applied the
learning-rate rule, kept the training alive, scored epochs 3–5 on dev100 (`score_round3.sh`), applied the selection
rule, wrote and committed `FINAL_CONFIG_ROUND3.md`, and ran, scored and committed the test
(`round3_select_and_test.py`). Its log is `notes/round3_scripts/overnight_round3.log`. Rounds 4 and 5 ran the same way
(`notes/round4_scripts/overnight_round4.sh`, `notes/round5_scripts/overnight_round5.sh`, with their logs); round 4's
script also OCR'd the test images after the freeze.

## How it works

**Input.** The image is loaded at its original size, with EXIF rotation applied. The image processor (PIL backend,
LANCZOS) resizes it so that the longest edge is 2560 pixels and cuts it into 512×512 tiles plus one small global
view. Each tile becomes 64 image tokens. A typical receipt has 16 tiles (counting the global view), so about 1,024
image tokens. The 256M and the 500M have the same vision encoder and the same tokenizer; the 500M's language model
is 2.7 times bigger (362 million weights against 135 million).

**Prompt.** One sentence (`src/prompt_short.txt`):
"Extract the information from this receipt as one JSON object with the keys company, date, address, tax_number,
line_items, total, tax_amount, service_charge."

**OCR text (rounds 4 and 5).** The prompt starts with the receipt's OCR text, then the same sentence. The model still
sees the image, and the OCR text is cut from the bottom only above 3072 tokens (no train receipt needs it).
- Round 4 (`src/common.py::ocr_prompt`, format `ocr-lines-box1000-v1`): the header "Text found by OCR, one line each,
  with its box [left,top,right,bottom] on a 0-1000 scale (the OCR can be wrong):", then one line per ML Kit line,
  `[l,t,r,b] text`, in reading order (rows top to bottom, left to right in a row). Median 1,207 tokens.
- Round 5 (`src/common.py::ocr_txt_prompt`, format `ocr-rows-txt-v1`): the header "Text found by OCR, one row of the
  receipt per line (the OCR can be wrong):", then the author's RapidOCR text as given: one receipt row per line, the
  pieces of a row joined by two spaces (`TOTAL AMT.  RM  60.31`). Median 398 tokens.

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
- Data: 498 train receipts, one example each: the image, the receipt's OCR text and the sentence as the prompt
  (round 5: `finetune_ocr5/`), the label JSON in compact form as the target.
- Loss: on the answer tokens only, not on the image, the OCR text or the prompt.
- What is trained: all 256 million weights of the 256M, including the vision encoder (the final model, round 5; the
  same in rounds 2 and 4).
  - Gradient checkpointing is on, so that it fits in memory. It recomputes some values instead of storing them:
    slower, same result.
  - The vision encoder runs on 8 tiles at a time (`--vision-chunk 8`, from round 3 on). The tiles are independent in
    the encoder, so the result is the same up to floating-point rounding (checked: bit-identical in fp32). On the
    500M steps that had run out of memory in round 3, the peak fell from 11.3–11.6 to 7.2–9.0 GiB.
  - The round-3 500M trained all 507 million weights the same way. The round-1 model trained only the language model
    and the connector (170 million), with the vision encoder frozen.
- Optimizer: AdamW, learning rate 2e-5 (rounds 1, 2, 4 and 5). 10 warmup steps, then a cosine decay over a 5-epoch
  schedule. 4 receipts per optimizer step, gradient clipping 1.0, seed 0. Round 3 used Adafactor (learning rate 3e-4,
  a relative step, no weight decay): AdamW's two fp32 states for the 500M's 507 million weights (4 GB) did not fit next
  to the model, gradients and activations.
- Precision: fp32 weights with bf16 autocast.
- Images: longest edge 2560, the same as at inference.
- Chosen checkpoint: epoch 4 of 5 (round 5), by dev100 overall accuracy (epochs 3, 4 and 5 were scored); its
  validation loss (0.0636) was also the lowest. Round 4 also picked epoch 4 (0.0817, its lowest); rounds 2 and 3
  picked epoch 5 and round 1 epoch 3.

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
- **10 train labels were edited before this project.** When this project started, 10 train label files had small
  changes that were not in git: receipt9, 43, 131, 133, 192, 222, 228, 420, 660 and 661 (for example, "81760" →
  "81750" in receipt9's address). The files were last changed on 2026-11-03, before this project started
  (2026-11-13), and the changes are not in the earlier project's `metadata/label_fix_log.csv` (removed from the
  folder; `git show 530e647:metadata/label_fix_log.csv`), so where they came from is not known. This project did not
  make them and used the files as they were. They were committed unchanged on 2026-11-15 (de044ac), so git now
  matches what every model was trained and scored on. 9 of them are fine-tuning receipts; receipt420 is in dev100.
  The test labels match git.
- **10 test receipts kept aside from round 4 on.** The author asked for 10 test images for their own manual testing
  before any round-4 test output existed (`splits/test_manual10.txt`, see Round 4 under [Result](#result)). Rounds
  4 and 5 were scored on the other 360 (`splits/test360.txt`), and rounds 1–3 and Qwen's earlier test answers were
  scored again on the same 360 for the comparisons.
- **Where the OCR text comes from.**
  - Round 4: Google ML Kit text recognition v2 (Latin, bundled model), run by this project in the iOS simulator on
    this Mac (`app/receipt_scanner/integration_test/ocr_lines_test.dart`, `src/collect_ocr.py`). The train images
    were OCR'd before round-4 training, the test images only after `FINAL_CONFIG_ROUND4.md` was committed.
  - Round 5: the author's own OCR, `ocr_dataset/`, made with RapidOCR on onnxruntime (PP-OCRv6 small detection and
    recognition models, and the PP-OCR v2.0 mobile text-direction classifier) on their Linux machine, in a Claude Code session there
    (see the paths in `ocr_dataset/ocr_run.log`), and added to this folder on 2026-11-23. RapidOCR runs locally; what
    else that session read or sent is not recorded in this project. It covers all 600 train and
    370 test images. The assistant read only the train files' text; of the test files only the names were checked.
  - Neither OCR reads labels.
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
| **dev100_ft_full500_vision_2560_5ep_lr3e-4_ep5** | **same, epoch 5 (round-3 final)** | **90.29%** | **87.00%** | **61.93%** | **100%** | **2.72** |
| dev100_ft_full256_ocr_2560_5ep_ep3 | round 4: back to the 256M, round 2's recipe (vision chunk 8), with ML Kit OCR lines and boxes in the prompt, epoch 3 of 5 | 87.71% | 85.00% | 53.90% | 99% | 2.30 |
| **dev100_ft_full256_ocr_2560_5ep_ep4** | **same, epoch 4 (round-4 final)** | **90.29%** | **88.14%** | **59.47%** | **100%** | **2.41** |
| dev100_ft_full256_ocr_2560_5ep_ep5 | same, epoch 5 | 89.86% | 86.71% | 61.65% | 99% | 2.33 |
| dev100_ft_full256_rapidocr_2560_5ep_ep3 | round 5: the same, with the author's RapidOCR row text instead of the ML Kit lines, epoch 3 of 5 | 89.57% | 86.57% | 63.41% | 98% | 1.82 |
| **dev100_ft_full256_rapidocr_2560_5ep_ep4** | **same, epoch 4 (final model)** | **92.00%** | **88.14%** | **63.51%** | **99%** | **1.91** |
| dev100_ft_full256_rapidocr_2560_5ep_ep5 | same, epoch 5 | 90.29% | 87.29% | 65.40% | 98% | 1.94 |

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
| models/ft/full500_vision_2560_5ep_lr3e-4 | the same with `--vision-chunk 8 --lr 3e-4` (cap 1.0; round 3) | 5 h 04 min |
| models/ft/full256_ocr_2560_5ep | `--out models/ft/full256_ocr_2560_5ep --train finetune_ocr/train.jsonl --val finetune_ocr/val.jsonl --method full --train-vision --grad-checkpoint --vision-chunk 8 --lr 2e-5 --epochs 5 --longest-edge 2560` (cap 1.0; round 4) | 6 h 36 min |
| models/ft/full256_rapidocr_2560_5ep | `--out models/ft/full256_rapidocr_2560_5ep --train finetune_ocr5/train.jsonl --val finetune_ocr5/val.jsonl --method full --train-vision --grad-checkpoint --vision-chunk 8 --lr 2e-5 --epochs 5 --longest-edge 2560` (cap 1.0; round 5, the final model) | 5 h 13 min |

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
- **ML Kit OCR lines in the prompt (round 4) helped on dev100 but not on the test.**
  - dev100: 87.86% → 90.29% (epoch 4), level with the 500M. On the same 100 receipts it is better than round 2 on 27
    receipts and worse on 17: +2.43 points (95% range −0.14 to +5.29,
    `results/dev100_ft_full256_ocr_2560_5ep_ep4/compare_with_round2_dev100.csv`).
  - The dev100 gains were in tax_number (86% → 91%), total (90% → 95%) and the exact address (45% → 55%).
  - On the test split it scored 85.71%, against 86.35% for round 2 on the same 360 receipts: no gain (see
    [Result](#result)).
  - The validation loss was lower than round 2's at every epoch (0.1090 after epoch 1, against 0.1323) and lowest at
    epoch 4 (0.0817), the epoch the rule picked.
  - ML Kit's lines hold only 409 of the 595 non-null dev100 label values word for word (`notes/round5_plan.md`).
    Its lines split a receipt row into pieces, and the box numbers between the lines break up multi-line
    addresses.
  - Training took 6 h 36 min (round 2: 5 h 40 min). The OCR lines make the training examples about 1,300 tokens
    longer on average (631 to 2,887), and the vision encoder ran 8 tiles at a time; which of these made training
    longer was not measured.
- **The author's RapidOCR row text in the prompt (round 5) is the step that reached 90% on the test split.**
  - dev100: 92.00% (epoch 4), the best of all rounds. On the same 100 receipts it is better than round 2 on 30
    receipts and worse on 12: +4.14 points (95% range +1.71 to +6.71,
    `results/dev100_ft_full256_rapidocr_2560_5ep_ep4/compare_with_round2_dev100.csv`). Against round 4: +1.71 (−0.86
    to +4.14).
  - The biggest dev100 gain is the address: 66% → 79% under the overall rule (exact 45% → 53%) against round 2.
  - Test: 90.36%, +4.01 points over round 2 on the same 360 receipts (see [Result](#result)). This time dev100 and
    the test agreed closely (1.6 points apart, against 4.6 in round 4).
  - The validation loss was lower than in any earlier round at every epoch: 0.0875 after epoch 1 (round 4: 0.1090,
    round 2: 0.1323), lowest at epoch 4 (0.0636), the epoch the rule picked.
  - The difference from round 4 is the OCR text itself: it holds 546 of the 595 non-null dev100 label values word
    for word (ML Kit's lines: 409), and it keeps each receipt row on one line.
  - Training took 5 h 13 min (round 4: 6 h 36 min); its OCR text is much shorter (median 398 tokens, against 1,207).

## Error analysis

All examples are dev100 receipts scored with the round-1 model (`results/dev100_ft_full_v1_2560_5ep_ep3/errors.csv`
and `outputs/dev100_ft_full_v1_2560_5ep_ep3/`). No test errors were looked at. How the later models (rounds 2
and 3, and the final round-5 model) do on the same examples is shown after example 8.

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

**The later models on the same examples** (`results/dev100_ft_full_vision_2560_5ep_ep5/`,
`results/dev100_ft_full500_vision_2560_5ep_lr3e-4_ep5/` and `results/dev100_ft_full256_rapidocr_2560_5ep_ep4/`,
`errors.csv` and `per_receipt.csv`). Of the 16 errors above, round 2 fixed 12, round 3 fixed 10 and the final model
(round 5) fixes 11:

| Example | Round 2 | Round 3 | Round 5 (final) |
|---|---|---|---|
| 1. receipt2 company and address, receipt107 address | all right | receipt107 right. receipt2 wrong again, one letter each: "INDHA" for "INDAH", "DEDAR" for "DEDAP" | receipt2 right. receipt107 wrong by one letter: "SIMPÁNG" for "SIMPANG" |
| 2. receipt410 and receipt21 address | still wrong. receipt410 now has the whole address, but with "BHD. 946207-D" inserted and "NANCING" for "NANDING". receipt21 skips "IJOK, 45600 BESTARI JAYA", writes "KOALA" for "KUALA" and adds the phone number | still wrong. receipt410 drops "KG." and writes "NANCING". receipt21 writes "JOKA" for "IJOK, 45600" | receipt21 right. receipt410 drops "KG. DUSUN NANDING, 43100 HULU LANGAT" |
| 3. receipt551 and receipt583 company | right | right | right |
| 3. receipt38 company | still "BREWERY TAP" | still "BREWERY TAP" | still "BREWERY TAP" |
| 4. receipt13 and receipt905 tax_number | right | right | right |
| 5. receipt309 and receipt230 total | right | right | receipt230 right. receipt309 "122.78" for "122.80" |
| 6. receipt488 and receipt658 (invalid JSON) | valid now; 7 of 7 and 6 of 7 fields right. The only invalid dev100 answer is now receipt539 | valid; 7 of 7 fields right on both. No invalid answer in dev100 | valid; 7 of 7 and 6 of 7 fields right. The only invalid dev100 answer is receipt539 again |
| 7. receipt341 line items | all right | all right | all right |
| 8. receipt85 line items | still wrong | still wrong: the 4 items are right, but a fifth, "LG32-42 - 10/400", is added with the previous item's price | still wrong: the 4 descriptions and the first item are right, but items 2–4 each take the price of the row above, and a fifth item, "HSS TWIST DRILL 10/400", gets the last one (3.30) |

The round-3 model also makes three new errors on these receipts: a wrong digit in receipt38's tax number, a wrong
letter in receipt21's company ("MINH"), and receipt309's company mixed with its address ("AEON CO. (M) TAMAN MALURI
SC"). It also repeats round 2's "U13/EG" in receipt13's address, and the date "15-03-13" for "15-03-18" on receipt230
that rounds 1 and 2 gave. The same kinds of error as before. Of the final model's other errors on these
receipts, four are new: receipt230 "1351-A" for "1851-A", receipt341 "SHAH ALAMN", a garbled company on receipt410
("SKCA HARDWARE & TMBERSN BHD.") and receipt658's total ("170.00" for "1.70"). The others repeat earlier models:
receipt341's total "32.05" (as round 1), receipt38's tax number "002108047369" (as round 3), "U13/EG" in receipt13's
address (as rounds 2 and 3), and receipt38's address, wrong in every round.

These examples were picked because round 1 got them wrong, so a new model would fix some of them by chance alone.
The fair measure is the whole of dev100: round 2 is better than round 1 on 34 receipts and worse on 13; round 3 is
better than round 2 on 26 and worse on 16; round 5 is better than round 2 on 30 and worse on 12 (see
[All runs](#all-runs)).
What is left is mostly the same kind of error as before: single misread letters, long addresses and picking the
company line.

**Line items on dev100, by cause.** The label items are paired with the predicted items using the scorer's own
pairing; one item can have several causes.

| | Round 1 | Round 2 | Round 3 |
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
wrong descriptions. The round-3 model finds almost every item (7 missing instead of 27) and has no invalid answer,
but it gets more unit prices and amounts wrong, 10 of them by giving a unit price where the label has none. This
breakdown was not made for rounds 4 and 5; their line-item F1 on dev100 is 59.47% and 63.51% (round 3: 61.93%).

## Speed

**Final model (round 5: SmolVLM-256M with RapidOCR text), Apple GPU.**
- **Test run:** 1.88 s per receipt (median 1.81 s, max 5.14 s), peak memory 2.67 GB
  (`outputs/test_smol_round5_rapidocr/timing.csv`); 1.91 s per receipt on dev100. The OCR is not included.
- On the same 360 receipts it was faster than rounds 2 and 4 (1.99 s and 2.10 s), although its prompt is longer than
  round 2's (1,568 tokens on average, image included, against 1,123; round 4: 2,443). The answers have the same length
  (216 output tokens on average). Why it was faster than round 2 was not measured; during this run the Mac was on the
  charger and otherwise idle.
- **OCR:** the test used the author's RapidOCR text, made beforehand on their machine (about 3.3 s per image there,
  `ocr_dataset/ocr_run.log`). On this Mac's CPU, RapidOCR took about 1–3 s per photo in the demo, loading its models
  each time. On a phone it was not timed.

**Round 4 (SmolVLM-256M with ML Kit OCR lines), Apple GPU.**
- **Test run:** 2.10 s per receipt (median 2.00 s, max 7.27 s), peak memory 2.67 GB
  (`outputs/test_smol_round4_ocr/timing.csv`); 2.41 s per receipt on dev100. The OCR is not included.
- Round 2 took 1.99 s on the same 360 receipts. Round 4's prompt is about 1,300 tokens longer (2,443 tokens on
  average, image included, against 1,123), which adds work to every receipt; the answers have the same length (216
  output tokens on average).
- **OCR:** ML Kit read the 370 test images in about 19 s in the iOS simulator on this Mac (0.05 s per image,
  `notes/round4_scripts/ocr_test.log`). On a phone it was not timed.

**Round 3 (SmolVLM-500M), Apple GPU.**
- **Test run:** 2.67 s per receipt (median 2.54 s, max 6.25 s), peak memory 2.61 GB
  (`outputs/test_smol_round3_500m/timing.csv`). 2.72 s per receipt on dev100. No receipt was slowed by sleep: the
  Mac was on the charger with the lid open, and the slowest receipt took 6.25 s.
- **Why it is slower than the 256M:** the language model is 2.7 times bigger. The answers are not longer (220
  output tokens on average, against 216 in round 2). Per output token the run took 12.13 ms, against 9.16 ms in the
  round-2 test run and 7.67–7.99 ms in the round-1 test run and the round-1 and round-2 final
  dev100 runs (the round-4 and round-5 test runs, with OCR text in the prompt: 9.71 and 8.73 ms).
- Still about 8 times faster than Qwen3-VL-4B (about 21 s per receipt).
- The CPU check was not repeated for rounds 2 to 5.

**Round 2 (SmolVLM-256M), Apple GPU.**
- **Test run:** 1.98 s per receipt (median 1.92 s, max 5.65 s), peak memory 2.58 GB
  (`outputs/test_smol_round2_vision/timing.csv`). No receipt was slowed by sleep: the slowest took 5.65 s.
- **Why it is slower than round 1's 1.71 s:** not the model.
  - The model has the same size and settings, and its answers are not longer: 216 output tokens on average,
    against 223.
  - The same model took 1.69 s per receipt on dev100 a few minutes before.
  - Per output token this run took 9.16 ms, against 7.67–7.99 ms in the round-1 test run and the round-1 and round-2 final dev100 runs (all
    without OCR text), so the Mac itself was slower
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

- **The 90% target is reached by a small margin** (90.36% on 360 test receipts; 95% range 88.77–91.87%; 92.00% on
  dev100, where the model was chosen). It is the best of five test runs on the same receipts. See
  [Verdict](#verdict).
- **dev100 was used for many choices**: 26 runs, and the OCR analyses that led to rounds 4 and 5.
  - 2 prompts without fine-tuning.
  - 24 fine-tuned checkpoints from 8 training runs: 12 in round 1, and 3 in each of rounds 2 to 5.
  - Picking the best of them on the same 100 receipts makes the dev100 score a little optimistic. In each round the
    test score was below dev100 (by 3.2, 1.6 and 1.0 points on all 370 receipts in rounds 1–3, and by 4.6 and 1.6 on the 360
    in rounds 4 and 5).
  - `FINAL_CONFIG.md` says "15 fine-tuned checkpoints or settings" for round 1. That was a miscount: round 1 had 12,
    as listed in [All runs](#all-runs). The file is left as it was frozen.
- **Resolutions above 2560 were not tried.** At 2560, training already came close to the GPU memory limit (see
  below).
- **Runtime.** The brief preferred mlx-vlm. It runs the model correctly, but its trainer (version 0.7.11) does not
  apply the causal mask to SmolVLM, so the model learns to read the answer from its input. Every run uses PyTorch
  instead. Details and checks: `notes/runtime_decision.md` (in git: `git show 1da53fa:notes/runtime_decision.md`).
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
    (`notes/round3_attempt1_oom_train_log.csv`); the measurements are in `notes/round3_plan.md` (in git, see
    [Where everything is](#where-everything-is)).
- **Files deleted during the project.** On 2026-11-13 the `notes/` folder and 4 output folders were deleted by
  something outside this project's scripts. They were restored from git (`git checkout HEAD -- ...`) and are
  unchanged.
- **Running on a phone was not tested.** The author plans an on-device app later. The final model's saved weights are
  1.0 GB in fp32 (0.5 GB in bf16) and RapidOCR's models 32 MB. The Flutter app in `app/receipt_scanner` can send a
  photo to the model on the Mac (`demo/server.py`); no export, quantization or phone timing of SmolVLM was done.
- **OCR for new photos.** The test used the author's RapidOCR text, made beforehand for every image. For new photos
  RapidOCR runs on this Mac with the same models (`demo/rapidocr_rows.py`), but two things differ:
  - The rows are grouped by the demo's own rule, which rebuilds 521 of the 600 train `.txt` files exactly; the
    user's row script is not in this project.
  - On the train receipts compared, the Mac's RapidOCR text matched the author's closely but not exactly (for example
    `TOTAL AMT...` for `TOTAL AMT.`).
  - How much this changes the accuracy on new photos was not measured.
- **Downloads beyond Python packages and model weights.** The ML Kit OCR of round 4 came with the Flutter app's
  packages, installed for the app the author asked for. The round-5 OCR text was made by the author on their own machine.
  For new photos, RapidOCR and onnxruntime (Python packages, with the OCR models inside) are installed in a separate
  `.venv-ocr`. No receipt image or label was sent to any online service.
- **Assistant access.** The pipeline itself is local (except that ML Kit on iOS, the round-4
  OCR in the simulator, may send Google anonymous usage statistics, not the image or its text). The coding assistant that wrote the scripts read train
  labels and model outputs as text while debugging and for the error analysis. It never opened a test image (while
  building the Flutter app it worked with screenshots of the app showing a train receipt). This is everything it saw
  of the test split:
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
    listed above (the full list is also in `notes/round3_plan.md`, in git).
  - **Round 4, after its test answers were written:** the same kinds of totals for round 4 and for rounds 1–3 scored
    again on the same 360, the model's own text near the error in the 8 invalid answers, and the item counts of the
    3 that hit the token limit. Before round 4, the author copied 7 test images to `new_receipts/` to look at them, and
    the round-3 model was run on them (`outputs/new15/`, not in git); the assistant did not read those answers.
  - **Between the round-4 and round-5 test runs:** only the file names of the author's `ocr_dataset/test/`. No test OCR
    text was read in either round.
  - **Round 5, after its test answers were written:** the same kinds of totals, the model's own text near the error
    in the 3 invalid answers, and Qwen's earlier test answers scored on the same 360 (totals only).
  - `notes/round2_plan.md` says only the summary scores were seen between the runs; `FINAL_CONFIG_ROUND2.md` adds
    the receipt1 row printed by mistake. Both are incomplete; the list above is the full one. None of it was used for a choice in a later round.
- **Test reruns: four more runs, each with a new model.** The test split was run five times: round 1 with
  `FINAL_CONFIG.md`, then rounds 2 to 5 with `FINAL_CONFIG_ROUND2.md` to `FINAL_CONFIG_ROUND5.md`.
  - Rounds 2 to 5 are not the same settings run again. Each is a new model, trained after the previous test result
    was known, because the author asked to keep improving (round 5: the author's own OCR, after round 4 had not used the
    OCR the way they meant).
  - That is a change after seeing a test result. The brief does not allow that without saying so, so it is said here.
  - Rounds 4 and 5 used 360 of the 370 receipts; the author kept 10 aside before any round-4 test output existed.
  - The earlier results are reported unchanged next to the later ones. Nothing was changed after the round-5 result.
  - The round-5 model is the final model because the fixed rule picked it on dev100 (its dev100 score had to beat
    round 4's 90.29% for the test to be run at all), not because of its test score.
  - The round-1 CPU speed check has 2 timings spoiled by the Mac sleeping (see [Speed](#speed)). They were left out,
    not rerun.
- **Timing depends on the prompt and on what else the Mac is doing.** The fully fine-tuned 256M measured between 1.65
  and 2.41 s per receipt across dev100 runs (2.30–2.41 s for round 4, whose prompts are about 1,300 tokens longer;
  the base-model and LoRA runs took 2.53–9.68 s, and one run was spoiled by sleep), and 1.71, 1.98, 2.10 and 1.88 s in
  its four test runs; the 500M measured 2.67–2.72 s.
