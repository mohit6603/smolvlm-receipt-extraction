# Round 2 plan (written 2026-11-15, before any round-2 dev100 score)

**Why there is a round 2.** After the one test run of round 1 (overall 79.23%, see README.md), the user asked to keep
improving the model. The brief says nothing may change after seeing test results. So round 2 is a separate
experiment: its result will be reported in the README as a **second test run**, next to the round-1 result, which
stays as it is. No test errors or test labels were looked at between the rounds (only the summary scores).

**The one change.** The vision encoder is trained too. Everything else is the same as the round-1 frozen model
(`FINAL_CONFIG.md`): full fine-tune, lr 2e-5, 5-epoch cosine schedule, longest edge 2560, seed 0, MPS cap 1.0,
the same 498 training receipts and the same inference settings.

```bash
PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 caffeinate -i -s .venv/bin/python src/finetune.py \
    --out models/ft/full_vision_2560_5ep --method full --train-vision --grad-checkpoint \
    --lr 2e-5 --epochs 5 --longest-edge 2560
```

Gradient checkpointing is needed to fit in memory; it changes speed, not the result. Memory test before the run
(heaviest receipts, cap 1.0): peak 10.59 GiB of the 11.84 GiB allowed.

**Selection rule (fixed now, before scoring):**
1. When all 5 epochs are trained, score epochs 3, 4 and 5 on dev100 with the round-1 inference settings
   (`src/prompt_short.txt`, 934 max new tokens, greedy, bf16, longest edge 2560), as was done for the round-1 run.
2. Pick the epoch with the best dev100 overall accuracy; on a tie, the one with the lower validation loss.
3. Run the test split once with that epoch **only if its dev100 overall accuracy is above 82.43%** (the round-1
   frozen model). Otherwise there is no second test run, and the README reports the round-2 dev100 scores only.
4. If the test is run: freeze the settings in `FINAL_CONFIG_ROUND2.md` first (`FINAL_CONFIG.md` is not changed),
   then run, score and bootstrap exactly as in round 1, with the run name `test_smol_round2_vision`.
