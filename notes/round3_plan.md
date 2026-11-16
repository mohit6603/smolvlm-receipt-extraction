# Round 3 plan (written 2026-11-16, before any round-3 training or score)

**Why there is a round 3.** After the second test run (round 2: 86.25% overall, see README.md), the user asked to
try the bigger SmolVLM-500M-Instruct. The brief says nothing may change after seeing test results, so this is again
a separate experiment. It will be reported in the README as a **third test run**, next to rounds 1 and 2, which
stay as they are.

**What was seen of the test split before this plan** (the full list; nothing else):
- Round 1, after its answers were written: the summary and per-field scores, counts made from the per-receipt
  scores (wrong-field counts, empty fields), the model's own text for its 9 invalid answers, and receipt348's total
  (printed by the schema check).
- Between rounds 1 and 2, by mistake: one row of the round-1 per-receipt file (receipt1's company label and the
  round-1 prediction).
- Round 2, after its answers were written: the same kinds of totals, and the model's own text near the error in its
  6 invalid answers.

No test error rows and no test labels were read. None of this was used for a round-3 choice: the choices below come
from the model card, from memory and speed measurements with random weights, and from the round-2 dev100 results.

## The changes from round 2 (`FINAL_CONFIG_ROUND2.md`)

1. **Base model: `HuggingFaceTB/SmolVLM-500M-Instruct`**, revision `753c1752602b5e739af7a7fa6947a635051897a3`.
   The Hub's LFS record gives `model.safetensors` sha256 `d05b567eeaf534e83d375551f068ed57b5f52d37c657197f644af5ef9db091a2`
   (to be checked after the download; checksums of all files go to `models/SmolVLM-500M-Instruct.sha256`).
   - Same vision encoder (86.4 M weights) and the same tokenizer as the 256M. The language model has 361.9 M
     weights instead of 134.6 M and the connector 11.8 M instead of 7.1 M: 507.5 M in all.
   - Its own processor (tokenizer, chat template, image processor) is used for training and inference, through the
     new `--base-model` option of `src/finetune.py` and `src/run_model.py`.
   - Official model card: DocVQA 58.3 → 70.5, OCRBench 52.6 → 61, TextVQA 49.9 → 60.5 (256M → 500M).
2. **Optimizer: Adafactor instead of AdamW** (`--optimizer adafactor`: `torch.optim.Adafactor` with its defaults,
   beta2_decay −0.8, eps (None, 1e-3), clipping d 1.0, no momentum; no weight decay and gradient clipping 1.0 as
   before). Reason: AdamW's two fp32 states for 507.5 M weights (4 GB) do not fit. Measured with random weights on
   the heaviest train receipts (receipt6, 21 tiles; receipt245, 11 tiles), longest edge 2560, gradient
   checkpointing, cap 1.0 (11.84 GiB):

   | Setting | Peak memory | Time per step on receipt6 |
   |---|---|---|
   | 256M, AdamW, vision trained (the round-2 recipe) | 10.45 GiB | 7.5–8.3 s |
   | 500M, AdamW, vision trained | out of memory at the 3rd step | — |
   | 500M, AdamW, vision frozen | out of memory at the 3rd step | — |
   | 500M, SGD without state (the floor) | 10.13 GiB | 8.3–8.5 s |
   | 500M, Adafactor, vision trained | 10.14–10.25 GiB | 8.9–9.0 s |

3. **Learning rate.** Adafactor's lr is a relative step (a fraction of each weight's size per step), so round 2's
   2e-5 does not carry over. Rule, fixed now: **lr 1e-3** with the same warmup and cosine schedule. If the
   validation loss after epoch 1 is above **0.1323** (the round-2 run's epoch 1), the run is stopped and **3e-4** is
   tried the same way; the run with the lower epoch-1 validation loss is continued to 5 epochs. If both are above
   0.1323, there is no round-3 test run, and the README reports that.

Everything else is the same as round 2: full fine-tune including the vision encoder, gradient checkpointing,
5-epoch cosine schedule, longest edge 2560, seed 0, 4 examples per step, the same 498 training receipts and 99
validation receipts, MPS cap 1.0; inference with `src/prompt_short.txt`, 934 max new tokens, greedy, bf16.

```bash
PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 caffeinate -i -s .venv/bin/python src/finetune.py \
    --out models/ft/full500_vision_2560_5ep --base-model models/SmolVLM-500M-Instruct --method full \
    --train-vision --grad-checkpoint --optimizer adafactor --lr 1e-3 --epochs 5 --longest-edge 2560
```

**Expected cost.** Training about 15% slower per step than round 2, so about 6.5 hours for 5 epochs. Inference
measured with random weights at 216 new tokens: 2.50 s per receipt against 1.53 s for the 256M, peak memory
2.50 GiB.

## Selection rule (the same as round 2, with the bar raised to round 2's dev100 score)

1. When all 5 epochs are trained, score epochs 3, 4 and 5 on dev100 with the round-2 inference settings
   (`src/prompt_short.txt`, 934 max new tokens, greedy, bf16, longest edge 2560).
2. Pick the epoch with the best dev100 overall accuracy; on a tie, the one with the lower validation loss.
3. Run the test split once with that epoch **only if its dev100 overall accuracy is above 87.86%** (the round-2
   frozen model). Otherwise there is no third test run, and the README reports the round-3 dev100 scores only.
4. If the test is run: freeze the settings in `FINAL_CONFIG_ROUND3.md` first (the round-1 and round-2 files are not
   changed), then run, score and bootstrap exactly as before, with the run name `test_smol_round3_500m`, and the
   paired comparison (`src/compare_runs.py`) against the round-2 and round-1 test runs.

## First attempt: out of memory at step 39 (added 2026-11-16 19:50, before any round-3 score)

The run started 18:57 with the command above and stopped at step 39 of 625 with `MPS backend out of memory (MPS
allocated: 10.95 GiB, other allocations: 257 MiB, max allowed: 11.84 GiB). Tried to allocate 1008 MiB`. Its log is
kept as `notes/round3_attempt1_oom_train_log.csv` (38 steps; loss 0.99 → 0.24; validation loss before training
0.6738, against 1.0434 for the 256M).

**Cause.** The memory test above ran one receipt per optimizer step, so the 2 GB of gradients only existed during
the backward pass. In training, 4 receipts share one step and the gradients of the earlier receipts stay in memory.
Replaying steps 38 and 39 with the real weights: a 21-tile receipt as the 2nd to 4th receipt of a step peaks at
11.3–11.6 GiB (receipt645 11.38, receipt288 11.31; a repeat gave 11.55), against the 11.84 GiB cap. Run-to-run
variation is about 0.2 GiB, so such receipts fail by chance. Step 39 had two of them (receipt946, receipt288).
The optimizer step itself peaks at only 6.5 GiB, so it is not the problem. The 1008 MiB allocation is the vision
encoder's attention scores for 21 tiles (21 × 12 heads × 1024 × 1024 fp32 values).

**Fix: `--vision-chunk 8`** (new option of `src/finetune.py`): the vision encoder runs on at most 8 tiles at a
time instead of all tiles of a receipt at once. The tiles are independent in the encoder, so the result is the same
up to floating-point rounding; only the peak memory changes. Checked before the restart, on receipt6 (21 tiles):
- In fp32 (no autocast) the vision features and the answer loss are bit-identical with and without chunking.
- With bf16 autocast, as in training, they differ by rounding only: mean |difference| 6.4e-3 on features of mean
  size 0.40 (max 2.1 on values up to 30); answer loss 0.76836 against 0.76982.
- Replay of steps 38 and 39 with chunks of 8: peaks 7.2–9.0 GiB instead of 11.3–11.6 GiB (receipt645 8.99,
  receipt288 9.03); the optimizer step peaks at 6.1 GiB.

The run was restarted from scratch at 20:28 (the first attempt's 38 steps are discarded), with everything else
unchanged:

```bash
PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 caffeinate -i -s .venv/bin/python src/finetune.py \
    --out models/ft/full500_vision_2560_5ep --base-model models/SmolVLM-500M-Instruct --method full \
    --train-vision --grad-checkpoint --vision-chunk 8 --optimizer adafactor --lr 1e-3 --epochs 5 --longest-edge 2560
```

## Learning-rate rule applied (added 2026-11-16 21:45, before the lr 3e-4 result)

The restarted lr 1e-3 run reached epoch 1 at 21:34 with validation loss **0.1472**, above the 0.1323 bar. As the
rule says, it was stopped (safety copy at step 125, the end of epoch 1) and **lr 3e-4** is being trained the same
way; the run with the lower epoch-1 validation loss will be continued to 5 epochs.

**Amendment, made before the 3e-4 result is known:** if both are above 0.1323, the lower one is continued anyway
instead of ending round 3. Reason: the user asked for the work to go on overnight, and the test is still protected
by the dev100 bar (87.86%): a weak model gets no third test run. The README will say which case happened.

The night is run by `notes/round3_scripts/overnight_round3.sh` (comparison, continuation, dev100 scoring, freeze,
test); its log is `notes/round3_scripts/overnight_round3.log`.

## Code changes made for this round, before any training

- `src/common.py`: `load_processor(base_model)`.
- `src/finetune.py`: `--base-model` and `--optimizer`; `train_config.json` records both.
- `src/run_model.py`: `--base-model`; `run_config.json` records it and the sha256 of the rendered chat text.
- Check before the commit: with the round-2 model and the default base model, the new `run_model.py` must give
  byte-identical raw answers to `outputs/dev100_ft_full_vision_2560_5ep_ep5/raw/` on receipt2, receipt13 and
  receipt21. Result: identical on all three (checked before the commit of this plan).
- Download check: `model.safetensors` sha256 matches the Hub's LFS record. Of the processor files, only
  `chat_template.json` and `tokenizer_config.json` differ from the 256M's: the 500M's chat template adds a branch
  for messages whose content is a plain string. Our messages are lists (image + text), so the rendered chat text is
  the same for both models (`run_config.json` records its sha256).

**Result (22:39, before any round-3 score):** lr 3e-4 reached epoch 1 with validation loss **0.0961**, against 0.1472
for lr 1e-3 and the 0.1323 bar, so lr 3e-4 is the one continued to 5 epochs (`models/ft/full500_vision_2560_5ep_lr3e-4`);
the lr 1e-3 run is dropped (its log stays in `models/ft/full500_vision_2560_5ep/train_log.csv`). The amendment case
did not happen. Its epoch 1 took 61 minutes (about 28 s per step of 4 receipts, peak 9.0 GiB), so the 5 epochs should
end at about 02:40; the chain then scores epochs 3–5 on dev100 and applies the selection rule above. The decision is in
`notes/round3_scripts/lr_rule.json`.
