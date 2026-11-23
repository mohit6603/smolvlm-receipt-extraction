# Round 4 plan: OCR + SmolVLM-256M (written 2026-11-23, before any round-4 training or score)

**Why there is a round 4.** The round-3 model (SmolVLM-500M) scored 89.31% overall on the test split, 0.7 points
short of the 90% target. The user then asked for this design (their sketch): the receipt goes through OCR first, and
the OCR text **with the position of each line**, the image and the prompt go into **SmolVLM-256M**, which writes the
JSON. On 2026-11-23 the user also said that **the 500M cannot be used** (the phone app needs the smaller model), so
the 256M is the only model in this round. Rounds 1–3 stay in the README as they are. If the round-4 model is tested,
it is the **fourth test run** on the same 370 receipts, and the README says so.

**What was seen of the test split before this plan**: everything listed in `notes/round3_plan.md`, plus, after the
round-3 test answers were written, the same kinds of totals as before (summary, per-field, bootstrap and
paired-comparison files, counts from the per-receipt flags, timing) and the model's own text near the error in its
2 invalid answers. During the app work (2026-11-17) the user copied 7 test images (receipt1, 3, 4, 7, 8, 12, 16) into
`new_receipts/` to check them by eye; the round-3 model was run on them (`outputs/new15/`), and the assistant did
not read those outputs. No test label and no test OCR text has been seen. None of this is used below.

## What was measured on dev100 before choosing this design

- ML Kit's OCR text (the app's on-device OCR) contains the right value for 41 of the 85 dev100 fields the round-2
  256M gets wrong. If all of those were fixed and nothing broken, dev100 would be 93.71% (round 2: 87.86%).
- The other way round, OCR lacks the right value for 92 fields the round-2 model already gets right, so the model has
  to learn when to trust the OCR. That is why the OCR goes into the prompt during training and is not pasted over
  the model's answer afterwards.
- The test has been 1.0–3.2 points below dev100 in every round, so a test score above 90% needs dev100 near 91.5%:
  the model would have to fix about 26 of the 41 OCR-fixable fields without breaking others. This is possible but
  not likely; the honest expectation written before training is a test score between 87% and 90%.

## The OCR step

- Engine: Google ML Kit text recognition v2, Latin script, bundled model (the same OCR the Flutter app uses on the
  phone), run in the iOS simulator by `app/receipt_scanner/integration_test/ocr_lines_test.dart`; `src/collect_ocr.py`
  saves one JSON per image: the image size and every OCR line with its box in image pixels.
- Train images (all 600) were OCR'd on 2026-11-23: `ocr/mlkit/train/`. **Test images are OCR'd only after the
  round-4 configuration is frozen**, with the same tool, into `ocr/mlkit/test/`.
- Prompt (`src/common.py::ocr_prompt`, format `ocr-lines-box1000-v1`): a header line, then one line per OCR line in
  reading order (rows top to bottom, left to right), written `[left,top,right,bottom] text` with the box scaled to
  0–1000 of the image width and height, then a blank line and the round-1 instruction (`src/prompt_short.txt`).
  OCR lines are cut from the bottom only if the block exceeds 3072 tokens (no train receipt does; the longest has
  2,924).
- Size: median 1,207 OCR tokens per receipt (median 48 lines), on top of the image tokens.

## Training: the round-2 recipe with the OCR in the prompt

The only other change from round 2: the vision encoder runs on 8 tiles at a time (round 3's `--vision-chunk 8`:
the same result up to floating-point rounding, lower memory).

```bash
.venv/bin/python src/make_finetune_data.py --ocr-dir ocr/mlkit/train --out finetune_ocr
PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 caffeinate -i -s .venv/bin/python src/finetune.py \
    --out models/ft/full256_ocr_2560_5ep --train finetune_ocr/train.jsonl --val finetune_ocr/val.jsonl \
    --method full --train-vision --grad-checkpoint --vision-chunk 8 --lr 2e-5 --epochs 5 --longest-edge 2560
```

Everything else as in round 2: full fine-tune including the vision encoder, AdamW lr 2e-5, gradient checkpointing,
5-epoch cosine schedule with 10 warmup steps, 4 examples per optimizer step, seed 0, the same 498 training and 99
validation receipts, MPS cap 1.0. Memory test before this plan (3 optimizer steps on the 11 heaviest training
receipts: up to 25 image tiles and 2,924 OCR tokens): 8.05 GB (MPS driver) against the 11.84 GiB cap. Expected
training time: 6–7 hours.

## Selection rule (fixed now)

1. After 5 epochs, score epochs 3, 4 and 5 on dev100 with the OCR prompt (`src/run_model.py --ocr-dir
   ocr/mlkit/train`, otherwise the round-2 inference settings: 934 max new tokens, greedy, bf16, longest edge 2560).
2. The best epoch is the one with the best dev100 overall accuracy; a tie goes to the lower validation loss.
3. The bar is **87.86%**, the best dev100 score of a 256M model so far (round 2, the best model that can be used).
   The best epoch is tested only if it is above the bar; otherwise there is no fourth test run and the README
   reports the dev100 scores.
4. Before the test: freeze the settings in `FINAL_CONFIG_ROUND4.md` (rounds 1–3 files unchanged) and commit; then
   OCR the 370 test images, run the model once with `--ocr-dir ocr/mlkit/test`, score, bootstrap, and compare
   (paired) with the round-2 (the 256M without OCR), round-3 and round-1 test runs. Run name `test_smol_round4_ocr`.

## Code changes made for this round, before any training

- `src/common.py`: `ocr_reading_order`, `ocr_lines_text`, `ocr_prompt` (format above).
- `src/make_finetune_data.py`: `--ocr-dir`, `--max-ocr-tokens`, `--out`.
- `src/run_model.py`: `--ocr-dir`, `--max-ocr-tokens`; `run_config.json` records the OCR folder and format.
- `src/collect_ocr.py` and `app/receipt_scanner/integration_test/ocr_lines_test.dart`: the OCR export.
- Check: with the round-2 model and no `--ocr-dir`, the new `run_model.py` gives byte-identical answers to
  `outputs/dev100_ft_full_vision_2560_5ep_ep5/raw/` on receipt2, receipt13 and receipt21. Result: identical.

The night is run by `notes/round4_scripts/overnight_round4.sh`; its log is `notes/round4_scripts/overnight_round4.log`.
