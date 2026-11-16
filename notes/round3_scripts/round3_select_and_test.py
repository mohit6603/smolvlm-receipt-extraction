"""Round 3, steps 2-4 of the selection rule fixed in notes/round3_plan.md, done mechanically after the dev100
scoring of epochs 3, 4 and 5: pick the epoch (best dev100 overall; tie -> lower validation loss); if it beats the
round-2 model (87.86%), write FINAL_CONFIG_ROUND3.md and commit it, then run the test split once, score it,
bootstrap it, compare it with the round-2 and round-1 test runs, and commit. Otherwise stop: no third test run.
Only aggregate files are read; no test label or error row. The README is written by hand afterwards."""
import csv
import datetime
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path("/Users/mohitpatle/Downloads/Project-Receipt Data Extraction Project - SmolVLM")
MODEL_DIR, LR = sys.argv[1], sys.argv[2]  # e.g. models/ft/full500_vision_2560_5ep_lr3e-4 3e-4
NAME = Path(MODEL_DIR).name
BASE = "models/SmolVLM-500M-Instruct"
RUN = "test_smol_round3_500m"
BAR = 87.86
ATTRIBUTION = "\n\nCo-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"


def sh(cmd, log=None):
    print("$", " ".join(cmd), flush=True)
    out = open(log, "a") if log else None
    subprocess.run(cmd, cwd=ROOT, check=True, stdout=out, stderr=subprocess.STDOUT if out else None)


def sha256(path):
    h = hashlib.sha256()
    with open(ROOT / path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def summary(run):
    return {r["metric"]: r["value"] for r in csv.DictReader(open(ROOT / "results" / run / "summary.csv"))}


def metric(s, prefix):
    keys = [k for k in s if k.startswith(prefix)]
    assert len(keys) == 1, (prefix, keys)
    return float(s[keys[0]])


train_rows = list(csv.DictReader(open(ROOT / MODEL_DIR / "train_log.csv")))
val = {int(r["epoch"]): float(r["loss"]) for r in train_rows if r["kind"] == "val"}
assert 5 in val, "training is not finished"
hours = float(train_rows[-1]["elapsed_s"]) / 3600
exp = {r["run"]: r for r in csv.DictReader(open(ROOT / "results/experiments.csv"))}
rows = {}
for n in (3, 4, 5):
    s = summary(f"dev100_ft_{NAME}_ep{n}")
    rows[n] = dict(overall=metric(s, "overall_accuracy_pct"), exact=metric(s, "macro_exact_accuracy_pct"),
                   fuzzy=metric(s, "macro_fuzzy_accuracy_pct"), f1=metric(s, "line_items_f1_pct"),
                   all8=metric(s, "receipts_all_fields_correct_pct"), valid=metric(s, "valid_json_pct"), val=val[n])
best = max((3, 4, 5), key=lambda n: (rows[n]["overall"], -rows[n]["val"]))
for n in (3, 4, 5):
    print(f"epoch {n}: {rows[n]}", flush=True)
print(f"best epoch by the rule: {best} ({rows[best]['overall']:.2f}% overall)", flush=True)
if rows[best]["overall"] <= BAR:
    print(f"NOT above {BAR}%: no third test run (the README reports the dev100 scores only)", flush=True)
    sys.exit(0)

b = rows[best]
e = exp[f"dev100_ft_{NAME}_ep{best}"]
# the learning-rate rule's outcome (epoch-1 validation losses of both trials)
A = ROOT / "models/ft/full500_vision_2560_5ep/train_log.csv"
vA = [float(r["loss"]) for r in csv.DictReader(open(A)) if r["kind"] == "val" and r["epoch"] == "1"][0]
Bp = ROOT / "models/ft/full500_vision_2560_5ep_lr3e-4/train_log.csv"
vB = ([float(r["loss"]) for r in csv.DictReader(open(Bp)) if r["kind"] == "val" and r["epoch"] == "1"] or [None])[0]
lr_note = (f"lr 1e-3 gave {vA:.4f} after epoch 1, above the 0.1323 bar, so lr 3e-4 was tried as the plan says: "
           f"{vB:.4f}. The lower one, lr {LR}, was continued to 5 epochs" if vB is not None else
           f"lr 1e-3 gave {vA:.4f} after epoch 1 (bar 0.1323) and was continued")
epoch_rows = "\n".join(
    (f"| **{n}** | **{rows[n]['val']:.4f}** | **{rows[n]['overall']:.2f}%** | **{rows[n]['exact']:.2f}%** | "
     f"**{rows[n]['f1']:.2f}%** | **{rows[n]['valid']:.2f}%** |") if n == best else
    (f"| {n} | {rows[n]['val']:.4f} | {rows[n]['overall']:.2f}% | {rows[n]['exact']:.2f}% | "
     f"{rows[n]['f1']:.2f}% | {rows[n]['valid']:.2f}% |") for n in (3, 4, 5))
reached = "is reached" if b["overall"] >= 90 else "is not reached"

TEXT = f"""# Final configuration, round 3 (frozen {datetime.date.today().isoformat()}, before the third test run)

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
| Fine-tuned model | `{MODEL_DIR}/epoch{best}/` (not in git: 2.0 GB; keep this folder) |
| Fine-tuned weights sha256 (`model.safetensors`) | `{sha256(f"{MODEL_DIR}/epoch{best}/model.safetensors")}` |
| Fine-tuned `config.json` sha256 | `{sha256(f"{MODEL_DIR}/epoch{best}/config.json")}` |

How it was trained (`{MODEL_DIR}/train_config.json`, `train_log.csv`):
- **Changes from round 2**: the 500M base model (the same vision encoder, a 2.7× larger language model; 507.5 M
  weights trained in all); Adafactor instead of AdamW, because AdamW's states do not fit in memory; and the vision
  encoder run on 8 tiles at a time (`--vision-chunk 8`: the same result up to floating-point rounding, lower peak
  memory). Reasons and measurements: `notes/round3_plan.md`.
- **Same as rounds 1 and 2**: full fine-tune including the vision encoder, gradient checkpointing, the same 498
  training receipts, loss on the answer tokens only, 5-epoch cosine schedule with 10 warmup steps, 4 examples per
  optimizer step, gradient clipping 1.0, seed 0, fp32 weights with bf16 autocast, longest edge 2560, MPS cap 1.0.
- **Learning rate**: Adafactor lr {LR} (a relative step, a fraction of each weight's size). Rule from the plan:
  continue if epoch 1's validation loss is at most 0.1323 (round 2's epoch 1), otherwise try 3e-4 and continue the
  lower one. Outcome: {lr_note}.
- **First attempt**: out of memory at step 39, before the chunking fix; discarded (`notes/round3_plan.md`).
- **Training time**: {hours:.1f} h on the Apple GPU (round 2: 5 h 40 min).
- **Epoch choice**: epoch {best}, by the fixed rule: the best dev100 overall accuracy of epochs 3, 4 and 5; a tie
  goes to the lower validation loss.

| Epoch | Validation loss | dev100 overall | Exact | Line-item F1 | Valid JSON |
|---|---|---|---|---|---|
| 1 | {val[1]:.4f} | not scored | | | |
| 2 | {val[2]:.4f} | not scored | | | |
{epoch_rows}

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
| Scoring | `src/evaluate.py` (sha256 `{sha256("src/evaluate.py")}`, unchanged since round 1) |

Code checksums for this file:
- `src/run_model.py` sha256 `{sha256("src/run_model.py")}` (changed in round 3: the `--base-model` option;
  checked to give byte-identical answers for the round-2 model, see `notes/round3_plan.md`)
- `src/common.py` sha256 `{sha256("src/common.py")}` (changed in round 3: `load_processor(base_model)`)
- `src/finetune.py` sha256 `{sha256("src/finetune.py")}`
- `src/compare_runs.py` sha256 `{sha256("src/compare_runs.py")}`

## dev100 result of this configuration

From `results/dev100_ft_{NAME}_ep{best}/summary.csv`, with the round-2 model for comparison:

| Metric | Round 3 (500M, epoch {best}) | Round 2 (`FINAL_CONFIG_ROUND2.md`) |
|---|---|---|
| Overall accuracy | **{b['overall']:.2f}%** | 87.86% |
| Exact accuracy | {b['exact']:.2f}% | 84.43% |
| 95%-similar | {b['fuzzy']:.2f}% | 91.00% |
| Line-item F1 | {b['f1']:.2f}% | 61.73% |
| All 8 fields right | {b['all8']:.2f}% | 19.00% |
| Valid JSON | {b['valid']:.2f}% | 99.00% |
| Time | {float(e['mean_seconds_per_receipt']):.2f} s per receipt | 1.69 s per receipt |
| Peak memory | {float(e['peak_memory_gb']):.2f} GB (MPS driver) | 2.58 GB |

The 90% target {reached} on dev100. dev100 has now been used to choose among 2 prompts and 18 fine-tuned
checkpoints (12 in round 1, 3 in round 2, 3 in round 3), so the test result is expected to be lower. In rounds 1
and 2 the test was 3.2 and 1.6 points below dev100. A guess written before the test: 1 to 3 points below dev100.

## Test run plan (round 3, once)

On the charger, with the lid open. Run by `notes/round3_scripts/round3_select_and_test.py` right after this file
is committed (the whole night's chain is `notes/round3_scripts/overnight_round3.sh`).

```bash
# 1. Inference on all 370 test receipts (labels are not read)
caffeinate -i -s .venv/bin/python src/run_model.py --split test --run {RUN} \\
    --model {MODEL_DIR}/epoch{best} --base-model {BASE} --longest-edge 2560
# 2. Score and 95% ranges (20,000 bootstrap resamples), as before
.venv/bin/python src/evaluate.py --split test --run {RUN}
.venv/bin/python src/bootstrap.py --run {RUN}
# 3. Paired comparisons with the round-2 and round-1 test runs on the same 370 receipts
.venv/bin/python src/compare_runs.py --a test_smol_round2_vision --b {RUN} \\
    --out results/{RUN}/compare_with_round2.csv
.venv/bin/python src/compare_runs.py --a test_smol_full_2560 --b {RUN} \\
    --out results/{RUN}/compare_with_round1.csv
```

Not repeated: the test-label schema check (done before round 1) and the CPU speed check.
"""

assert not (ROOT / "outputs" / RUN).exists() and not (ROOT / "results" / RUN).exists(), "test run folder exists"
(ROOT / "FINAL_CONFIG_ROUND3.md").write_text(TEXT)
sh(["git", "add", "FINAL_CONFIG_ROUND3.md"])
sh(["git", "commit", "-q", "-m", f"Round 3 freeze: SmolVLM-500M epoch {best} (dev100 {b['overall']:.2f}%), "
                                 f"before the third test run{ATTRIBUTION}"])
print(f"frozen and committed; test run starts {datetime.datetime.now():%H:%M:%S}", flush=True)
sh(["caffeinate", "-i", "-s", ".venv/bin/python", "src/run_model.py", "--split", "test", "--run", RUN,
    "--model", f"{MODEL_DIR}/epoch{best}", "--base-model", BASE, "--longest-edge", "2560"],
   log=ROOT / "outputs" / f"{RUN}.log")
sh([".venv/bin/python", "src/evaluate.py", "--split", "test", "--run", RUN])
sh([".venv/bin/python", "src/bootstrap.py", "--run", RUN])
sh([".venv/bin/python", "src/compare_runs.py", "--a", "test_smol_round2_vision", "--b", RUN,
    "--out", f"results/{RUN}/compare_with_round2.csv"])
sh([".venv/bin/python", "src/compare_runs.py", "--a", "test_smol_full_2560", "--b", RUN,
    "--out", f"results/{RUN}/compare_with_round1.csv"])
s = summary(RUN)
boot = {r["metric"]: r for r in csv.DictReader(open(ROOT / "results" / RUN / "bootstrap.csv"))}
ov = boot["overall_accuracy_pct"]
sh(["git", "add", f"outputs/{RUN}", f"results/{RUN}"])
sh(["git", "commit", "-q", "-m",
    f"Round 3 test run: {ov['value']}% overall ({ov['low_2.5pct']}-{ov['high_97.5pct']}%), "
    f"line-item F1 {metric(s, 'line_items_f1_pct'):.2f}%\n\nThe SmolVLM-500M model frozen in FINAL_CONFIG_ROUND3.md, "
    f"run once on the 370 test receipts, scored, bootstrapped and compared with the round-2 and round-1 test runs "
    f"(paired). README to follow.{ATTRIBUTION}"])
print(f"TEST DONE {datetime.datetime.now():%H:%M:%S}: overall {ov['value']}% ({ov['low_2.5pct']}-{ov['high_97.5pct']}%), "
      f"exact {metric(s, 'macro_exact_accuracy_pct'):.2f}%, F1 {metric(s, 'line_items_f1_pct'):.2f}%, "
      f"all 8 {metric(s, 'receipts_all_fields_correct_pct'):.2f}%, valid {metric(s, 'valid_json_pct'):.2f}%", flush=True)
