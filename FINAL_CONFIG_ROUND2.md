# Final configuration, round 2 (frozen 2026-11-16, before the second test run)

Everything below was chosen on dev100 only. Nothing in this file may change after the test run.
`FINAL_CONFIG.md` (round 1) is not changed, and its test result stays in the README as it is.

**Why there is a round 2.** After the round-1 test run (overall 79.23%), the user asked to keep improving the model.
The plan, the one change and the rule for picking the epoch were written and committed before any round-2 score
(`notes/round2_plan.md`, commit `b58ede2`). This is a **second test run on the same 370 test receipts**, and the
README says so. Reporting only the better of the two runs would make the model look better than it is, so the README
shows both.

**What was seen of the test split between the two runs.** The round-1 summary scores. And by mistake, while this
file was being prepared, one row of `results/test_smol_full_2560/per_receipt.csv` was printed: receipt1's company
label and the round-1 prediction for it. Every setting below was already fixed by then (the selection rule and the
dev100 scores decide it), so nothing was changed because of it.

## Model

| Item | Value |
|---|---|
| Base model | `HuggingFaceTB/SmolVLM-256M-Instruct`, revision `7e3e67edbbed1bf9888184d9df282b700a323964` |
| Base weights sha256 (`model.safetensors`) | `74dea5904032e5ae99a2e0eef5179e6ac0f1dedc3ab0c7c2a5d4d387c843203e` (matches the Hub's LFS record) |
| Fine-tuned model | `models/ft/full_vision_2560_5ep/epoch5/` (not in git: 1.0 GB; keep this folder) |
| Fine-tuned weights sha256 (`model.safetensors`) | `14fe7b4019fa8440ea3b6a29dd5a92d82a69cc2d33a008a6709eacadb9aca7cd` |
| Fine-tuned `config.json` sha256 | `d8167eff087677675cc0d7f14726c573441c8f7c1bc7a922c28771af85754605` (same as round 1: same model shape) |

How it was trained (`models/ft/full_vision_2560_5ep/train_config.json`, `train_log.csv`):
- **The one change from round 1**: the vision encoder is trained too. So all 256.48 M weights are trained
  (language model, connector and vision encoder), against 170 M in round 1.
- **Gradient checkpointing** is on, because training the vision encoder does not fit in memory without it.
  It changes speed, not the result.
- **Same as round 1**:
  - **Data**: the same 498 train receipts (train − dev100 − receipt443/729/796), one example each.
  - **Target and loss**: the compact label JSON; the loss is on the answer tokens only.
  - **Optimizer and schedule**: AdamW, lr 2e-5, no weight decay. Warmup over 10 steps, then cosine decay to lr/10
    over a 5-epoch schedule (625 optimizer steps). Batch 1 with 4 examples per step, gradient clipping 1.0.
  - **Precision and seed**: seed 0; fp32 weights with bf16 autocast.
  - **Images and memory**: longest edge 2560; MPS cap 1.0.
- **Memory**: the memory test before the run (heaviest receipts) peaked at 10.59 GiB of the 11.84 GiB allowed.
- **Training time**: 5 h 40 min on the Apple GPU, against 80 min for the round-1 run.
- **Epoch choice**: epoch 5 (step 625), picked by the fixed rule: the best dev100 overall accuracy of epochs 3, 4
  and 5. Its validation loss, 0.0909, is also the lowest of the 5 epochs.

| Epoch | Validation loss | dev100 overall | Exact | Line-item F1 | Valid JSON |
|---|---|---|---|---|---|
| 1 | 0.1323 | not scored | | | |
| 2 | 0.1061 | not scored | | | |
| 3 | 0.0993 | 86.43% | 83.71% | 48.84% | 100.00% |
| 4 | 0.0910 | 85.29% | 82.71% | 63.06% | 96.00% |
| **5** | **0.0909** | **87.86%** | **84.43%** | **61.73%** | **99.00%** |

## Inference (the same as round 1)

| Item | Value |
|---|---|
| Prompt | `src/prompt_short.txt`: "Extract the information from this receipt as one JSON object with the keys company, date, address, tax_number, line_items, total, tax_amount, service_charge." |
| Prompt sha256 (stripped text) | `c9570f57176bc67dcce84897ccd9c4cb4f2fbd2ac523e4296e635204a8c0d894` |
| Chat format | `processor.apply_chat_template` with one image and the prompt, generation prompt added |
| Image loading | EXIF rotation, RGB, original size; no pre-shrinking |
| Resolution | processor `size.longest_edge` = **2560**, PIL backend (LANCZOS), 512×512 tiles + 1 global image |
| Max new tokens | 934 |
| Decoding | greedy: `do_sample=False`, `num_beams=1` |
| Precision | bf16 weights, not quantized |
| Output check | one JSON object; markdown code fences may be stripped; nothing repaired; keys must be among the 8 (items: among the 4); missing keys become null; invalid answers get no `.json` and score 0 on every field |
| Cleanup | rules 1–5 in `src/run_model.py::clean_values` |
| Runtime | PyTorch 2.15.0 + transformers 5.22.2 on the Apple GPU (MPS), Python 3.13.13, macOS 27.2, Apple M5, 16 GB |
| Scoring | `src/evaluate.py` (sha256 `4ef9a045fa5d5424aa9702823e5a48d5b6996c8a979e366c8ed339922fc079fd`) |

Inference code, unchanged since round 1 (checked again for this file):
- `src/run_model.py` sha256 `1bc7eb0350618b7da4dec5d5813d7e45f69c36f43b7c8c29eb9b536de345d569`
- `src/common.py` sha256 `07987cd01655c95f7cc6fe1065b8fc8e77dbc80823117759cc6c506e8cac9b14`

## dev100 result of this configuration

From `results/dev100_ft_full_vision_2560_5ep_ep5/summary.csv`, with the round-1 model for comparison:

| Metric | Round 2 (epoch 5) | Round 1 (`FINAL_CONFIG.md`) |
|---|---|---|
| Overall accuracy | **87.86%** | 82.43% |
| Exact accuracy | 84.43% | 80.57% |
| 95%-similar | 91.00% | 85.86% |
| Line-item F1 | 61.73% | 46.15% |
| All 8 fields right | 19.00% | 12.00% |
| Valid JSON | 99.00% | 98.00% |
| Time | 1.69 s per receipt | 1.73 s per receipt |
| Peak memory | 2.58 GB (MPS driver) | 2.55 GB |

On the same 100 receipts, the paired difference in overall accuracy is +5.43 points (95% range +2.00 to +9.14;
`src/compare_runs.py`). This is on dev100, which was used to pick the epoch, so it is a bit optimistic.

The 90% target is not reached on dev100. dev100 has now been used to choose among 2 prompts and 15 fine-tuned
checkpoints (12 in round 1, 3 in round 2), so the test result is expected to be lower. In round 1 the test was 3.2
points below dev100. A guess written before the test: about 84–85% overall on test.

## Test run plan (round 2, once)

On the charger, with the lid open.

```bash
# 1. Inference on all 370 test receipts (labels are not read)
caffeinate -i -s .venv/bin/python src/run_model.py --split test --run test_smol_round2_vision \
    --model models/ft/full_vision_2560_5ep/epoch5 --longest-edge 2560
# 2. Score and 95% ranges (20,000 bootstrap resamples), as in round 1
.venv/bin/python src/evaluate.py --split test --run test_smol_round2_vision
.venv/bin/python src/bootstrap.py --run test_smol_round2_vision
# 3. Paired comparison with the round-1 test run on the same 370 receipts (20,000 resamples, seed 0)
.venv/bin/python src/compare_runs.py --a test_smol_full_2560 --b test_smol_round2_vision \
    --out results/test_smol_round2_vision/compare_with_round1.csv
```

Not repeated from round 1:
- **The test-label schema check**: it was done before the round-1 scoring.
- **The CPU speed check**: the model has the same shape and image settings, so only the weight values changed.
  The GPU time is measured again in step 1.
