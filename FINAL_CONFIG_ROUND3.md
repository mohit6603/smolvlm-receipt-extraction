# Final configuration, round 3 (frozen 2026-11-17, before the third test run)

Everything below was chosen on dev100 only, by the rule fixed in `notes/round3_plan.md` before any round-3 score.
Nothing in this file may change after the test run. `FINAL_CONFIG.md` (round 1) and `FINAL_CONFIG_ROUND2.md`
(round 2) are not changed; their test results stay in the README as they are.

**Why there is a round 3.** After the round-2 test run (86.25% overall), the user asked to try the bigger
SmolVLM-500M-Instruct. This is a **third test run on the same 370 test receipts**; the README reports all three.
What was seen of the test split before this round is listed in `notes/round3_plan.md`. Nothing more was seen
since: the choices below come from dev100 scores and the validation loss only.

## Model

| Item | Value |
|---|---|
| Base model | `HuggingFaceTB/SmolVLM-500M-Instruct`, revision `753c1752602b5e739af7a7fa6947a635051897a3` |
| Base weights sha256 (`model.safetensors`) | `d05b567eeaf534e83d375551f068ed57b5f52d37c657197f644af5ef9db091a2` (matches the Hub's LFS record; all files in `models/SmolVLM-500M-Instruct.sha256`) |
| Fine-tuned model | `models/ft/full500_vision_2560_5ep_lr3e-4/epoch5/` (not in git: 2.0 GB; keep this folder) |
| Fine-tuned weights sha256 (`model.safetensors`) | `b0903e88c35c23a9cec2dd196f2a2043616c17328a1f0931aaf5b84e207d439c` |
| Fine-tuned `config.json` sha256 | `978316ca85895f583a32c9ad401b615a31fdd6f55703030e28def996d7b7c52a` |

How it was trained (`models/ft/full500_vision_2560_5ep_lr3e-4/train_config.json`, `train_log.csv`):
- **Changes from round 2**: the 500M base model (the same vision encoder, a 2.7× larger language model; 507.5 M
  weights trained in all); Adafactor instead of AdamW, because AdamW's states do not fit in memory; and the vision
  encoder run on 8 tiles at a time (`--vision-chunk 8`: the same result up to floating-point rounding, lower peak
  memory). Reasons and measurements: `notes/round3_plan.md`.
- **Same as rounds 1 and 2**: full fine-tune including the vision encoder, gradient checkpointing, the same 498
  training receipts, loss on the answer tokens only, 5-epoch cosine schedule with 10 warmup steps, 4 examples per
  optimizer step, gradient clipping 1.0, seed 0, fp32 weights with bf16 autocast, longest edge 2560, MPS cap 1.0.
- **Learning rate**: Adafactor lr 3e-4 (a relative step, a fraction of each weight's size). Rule from the plan:
  continue if epoch 1's validation loss is at most 0.1323 (round 2's epoch 1), otherwise try 3e-4 and continue the
  lower one. Outcome: lr 1e-3 gave 0.1472 after epoch 1, above the 0.1323 bar, so lr 3e-4 was tried as the plan says: 0.0960. The lower one, lr 3e-4, was continued to 5 epochs.
- **First attempt**: out of memory at step 39, before the chunking fix; discarded (`notes/round3_plan.md`).
- **Training time**: 5.1 h on the Apple GPU (round 2: 5 h 40 min).
- **Epoch choice**: epoch 5, by the fixed rule: the best dev100 overall accuracy of epochs 3, 4 and 5; a tie
  goes to the lower validation loss.

| Epoch | Validation loss | dev100 overall | Exact | Line-item F1 | Valid JSON |
|---|---|---|---|---|---|
| 1 | 0.0960 | not scored | | | |
| 2 | 0.0803 | not scored | | | |
| 3 | 0.0763 | 88.86% | 86.29% | 60.41% | 100.00% |
| 4 | 0.0790 | 89.86% | 86.29% | 62.63% | 100.00% |
| **5** | **0.0840** | **90.29%** | **87.00%** | **61.93%** | **100.00%** |

## Inference (the same as rounds 1 and 2, with the 500M's own processor)

| Item | Value |
|---|---|
| Prompt | `src/prompt_short.txt`: "Extract the information from this receipt as one JSON object with the keys company, date, address, tax_number, line_items, total, tax_amount, service_charge." |
| Prompt sha256 (stripped text) | `c9570f57176bc67dcce84897ccd9c4cb4f2fbd2ac523e4296e635204a8c0d894` |
| Processor | `models/SmolVLM-500M-Instruct` (`--base-model`): the same tokenizer and image processor as the 256M; its chat template renders the same text for our messages (`run_config.json` records the chat text's sha256) |
| Chat format | `processor.apply_chat_template` with one image and the prompt, generation prompt added |
| Image loading | EXIF rotation, RGB, original size; no pre-shrinking |
| Resolution | processor `size.longest_edge` = **2560**, PIL backend (LANCZOS), 512×512 tiles + 1 global image |
| Max new tokens | 934 |
| Decoding | greedy: `do_sample=False`, `num_beams=1` |
| Precision | bf16 weights, not quantized |
| Output check | one JSON object; markdown code fences may be stripped; nothing repaired; keys must be among the 8 (items: among the 4); missing keys become null; invalid answers get no `.json` and score 0 on every field |
| Cleanup | rules 1–5 in `src/run_model.py::clean_values` |
| Runtime | PyTorch 2.15.0 + transformers 5.22.2 on the Apple GPU (MPS), Python 3.13.13, macOS 27.2, Apple M5, 16 GB |
| Scoring | `src/evaluate.py` (sha256 `4ef9a045fa5d5424aa9702823e5a48d5b6996c8a979e366c8ed339922fc079fd`, unchanged since round 1) |

Code checksums for this file:
- `src/run_model.py` sha256 `c457f7c76fb59bcd7b71a8fe9a5ab1d43ad632fd97f2ab389ab875f81098c2ad` (changed in round 3: the `--base-model` option;
  checked to give byte-identical answers for the round-2 model, see `notes/round3_plan.md`)
- `src/common.py` sha256 `9dc7f1dbe0809fd1a3ff2d22a3792602ded91dd127b3b21324e74eee6620f673` (changed in round 3: `load_processor(base_model)`)
- `src/finetune.py` sha256 `1462463c743c45abd623d1f1390d886acbaa33ed44c62e4a073740210eea7e19`
- `src/compare_runs.py` sha256 `08df57523d51f0a79efe01a7d51f1aa7140e864463e7eb94d426adc9e371aec1`

## dev100 result of this configuration

From `results/dev100_ft_full500_vision_2560_5ep_lr3e-4_ep5/summary.csv`, with the round-2 model for comparison:

| Metric | Round 3 (500M, epoch 5) | Round 2 (`FINAL_CONFIG_ROUND2.md`) |
|---|---|---|
| Overall accuracy | **90.29%** | 87.86% |
| Exact accuracy | 87.00% | 84.43% |
| 95%-similar | 93.29% | 91.00% |
| Line-item F1 | 61.93% | 61.73% |
| All 8 fields right | 28.00% | 19.00% |
| Valid JSON | 100.00% | 99.00% |
| Time | 2.72 s per receipt | 1.69 s per receipt |
| Peak memory | 2.61 GB (MPS driver) | 2.58 GB |

The 90% target is reached on dev100. dev100 has now been used to choose among 2 prompts and 18 fine-tuned
checkpoints (12 in round 1, 3 in round 2, 3 in round 3), so the test result is expected to be lower. In rounds 1
and 2 the test was 3.2 and 1.6 points below dev100. A guess written before the test: 1 to 3 points below dev100.

## Test run plan (round 3, once)

On the charger, with the lid open. Run by `notes/round3_scripts/round3_select_and_test.py` right after this file
is committed (the whole night's chain is `notes/round3_scripts/overnight_round3.sh`).

```bash
# 1. Inference on all 370 test receipts (labels are not read)
caffeinate -i -s .venv/bin/python src/run_model.py --split test --run test_smol_round3_500m \
    --model models/ft/full500_vision_2560_5ep_lr3e-4/epoch5 --base-model models/SmolVLM-500M-Instruct --longest-edge 2560
# 2. Score and 95% ranges (20,000 bootstrap resamples), as before
.venv/bin/python src/evaluate.py --split test --run test_smol_round3_500m
.venv/bin/python src/bootstrap.py --run test_smol_round3_500m
# 3. Paired comparisons with the round-2 and round-1 test runs on the same 370 receipts
.venv/bin/python src/compare_runs.py --a test_smol_round2_vision --b test_smol_round3_500m \
    --out results/test_smol_round3_500m/compare_with_round2.csv
.venv/bin/python src/compare_runs.py --a test_smol_full_2560 --b test_smol_round3_500m \
    --out results/test_smol_round3_500m/compare_with_round1.csv
```

Not repeated: the test-label schema check (done before round 1) and the CPU speed check.
