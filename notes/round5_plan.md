# Round 5 plan: the user's OCR text + image + prompt -> SmolVLM-256M (written 2026-11-23, before any round-5 training or score)

**Why there is a round 5.** Round 4 (SmolVLM-256M with ML Kit OCR lines and boxes in the prompt) scored 85.71% on the
360 test receipts, no better than round 2 without OCR on the same receipts (86.35%; paired difference -0.63 points,
95% range -2.66 to +1.35). The user then said the OCR was not used the way they meant. Their design is in their
sketch: receipt -> OCR -> text; OCR text + image + prompt -> SmolVLM-256M -> structured output. On 2026-11-23 at about
21:25 they added `ocr_dataset/`: OCR text for all 600 train and 370 test receipts, made by them with RapidOCR (PP-OCR
models on onnxruntime, run locally on their Linux machine; `ocr_dataset/ocr_run.log`), and confirmed that this is
the approach. The 256M is still the only model that can be used. If the round-5 model is tested, it is the **fifth
test run**, on the same 360 receipts as round 4 (`splits/test360.txt`; the 10 in `splits/test_manual10.txt` stay
aside for the user's manual testing), and the README says so.

**What was seen of the test split before this plan**: everything listed in `notes/round4_plan.md` and
`FINAL_CONFIG_ROUND4.md`, plus, after the round-4 test answers were written, the same kinds of totals as before
(summary, per-field, bootstrap and paired-comparison files, counts from the per-receipt flags, timing; rounds 1-3 scored
again on the same 360) and the model's own text near the error in its 8 invalid answers. Of `ocr_dataset/test/` only
the file names were checked (370, the same names as the test images); no test OCR text and no test label has been
seen. None of this is used below.

## What was measured on dev100 before choosing this design (train receipts only)

`ocr_dataset/train/<name>.txt` is the OCR text with one receipt row per line; the pieces of a row are joined by two
spaces, so a line item or a total keeps its number on the same line (`TOTAL AMT.  RM  60.31`). The `.json` files
hold the boxes, texts and scores; they are not used.

| dev100, non-null label values found word for word in the OCR text | RapidOCR text (round 5) | ML Kit lines (round 4) |
|---|---|---|
| All 7 single-value fields | 546 of 595 | 409 of 595 |
| company | 89 of 100 | 65 of 100 |
| date | 98 of 100 | 90 of 100 |
| address | 75 of 100 | 1 of 100 (the box numbers between the lines break it up) |
| tax_number | 90 of 96 | 84 of 96 |
| total | 100 of 100 | 89 of 100 |
| tax_amount | 92 of 97 | 79 of 97 |

- Of the 81 non-null dev100 fields the round-2 model gets wrong, the RapidOCR text has the right value for 59 (ML Kit:
  28). If all 59 were fixed and nothing broken, dev100 would be about 96%; that is a ceiling, not a forecast.
- Round 4's test score was 4.6 points below its dev100 score (90.29% -> 85.71%), more than in rounds 1-3 (3.2, 1.6,
  1.0). The honest expectation written before training: dev100 92-94%, test 1 to 5 points lower.

## Prompt (`src/common.py::ocr_txt_prompt`, format `ocr-rows-txt-v1`)

A header line ("Text found by OCR, one row of the receipt per line (the OCR can be wrong):"), the `.txt` text as given
(trailing spaces and leading/trailing blank lines removed), a blank line, then the round-1 instruction
(`src/prompt_short.txt`). The image comes first in the chat turn, as before. Rows would be cut from the bottom above
3072 tokens; no train receipt needs it (median 398 tokens, longest 961, against 1,207 and 2,924 for round 4's boxes).

## Training: round 4's recipe with the RapidOCR text instead of the ML Kit lines

```bash
.venv/bin/python src/make_finetune_data.py --ocr-txt-dir ocr_dataset/train --out finetune_ocr5
PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 caffeinate -i -s .venv/bin/python src/finetune.py \
    --out models/ft/full256_rapidocr_2560_5ep --train finetune_ocr5/train.jsonl --val finetune_ocr5/val.jsonl \
    --method full --train-vision --grad-checkpoint --vision-chunk 8 --lr 2e-5 --epochs 5 --longest-edge 2560
```

Everything else as in rounds 2 and 4: SmolVLM-256M, full fine-tune including the vision encoder, AdamW lr 2e-5,
gradient checkpointing, 5-epoch cosine schedule with 10 warmup steps, 4 examples per optimizer step, seed 0, the same
498 training and 99 validation receipts, MPS cap 1.0. The prompts are shorter than round 4's, whose memory test peaked
at 8.05 GB, so no new memory test was run. Expected training time: 5.5-6.5 hours (round 4: 6.6 h).

## Selection rule (fixed now)

1. After 5 epochs, score epochs 3, 4 and 5 on dev100 with the OCR text (`src/run_model.py --ocr-txt-dir
   ocr_dataset/train`, otherwise the round-2/4 inference settings: 934 max new tokens, greedy, bf16, longest edge 2560).
2. The best epoch is the one with the best dev100 overall accuracy; a tie goes to the lower validation loss.
3. The bar is **90.29%**, the best dev100 score of a 256M model so far (round 4). The best epoch is tested only if it
   is above the bar; otherwise there is no fifth test run and the README reports the dev100 scores.
4. Before the test: freeze the settings in `FINAL_CONFIG_ROUND5.md` (earlier files unchanged) and commit; then run the
   model once on the 360 test receipts with `--ocr-txt-dir ocr_dataset/test`, score, bootstrap, and compare (paired,
   on the same 360) with the round-4, round-2, round-3 and round-1 test runs. Run name `test_smol_round5_rapidocr`.

## Code changes made for this round, before any training

- `src/common.py`: `ocr_txt_prompt` (format above).
- `src/make_finetune_data.py` and `src/run_model.py`: `--ocr-txt-dir`; `run_config.json` records the folder and
  format.
- Check: without OCR options the round-2 model gives byte-identical answers to
  `outputs/dev100_ft_full_vision_2560_5ep_ep5/raw/` on receipt2, receipt13 and receipt21, and with `--ocr-dir` the
  round-4 model gives byte-identical answers to `outputs/dev100_ft_full256_ocr_2560_5ep_ep4/raw/` on receipt2 and
  receipt13. Result: identical.

**Not covered by this round**: running RapidOCR on new photos (the app or a demo) needs the same row text as
`ocr_dataset/`; the script that built the rows was the user's and is not in this project. The test uses the user's
`.txt` files as they are.

The night is run by `notes/round5_scripts/overnight_round5.sh`; its log is `notes/round5_scripts/overnight_round5.log`.
