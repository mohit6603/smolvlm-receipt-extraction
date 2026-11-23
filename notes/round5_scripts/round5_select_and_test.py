"""Round 5, steps 2-4 of the selection rule fixed in notes/round5_plan.md, done mechanically after the dev100 scoring
of epochs 3, 4 and 5: pick the epoch (best dev100 overall; tie -> lower validation loss); if it beats the best 256M
model so far on dev100 (round 4, 90.29%), write FINAL_CONFIG_ROUND5.md and commit it, then run the 360 test receipts
once with the user's OCR text, score, bootstrap, compare (paired, same 360) with the round-4, -2, -3 and -1 test runs,
and commit. Otherwise stop: no fifth test run. Only aggregate files are read; no test label, error row or test OCR
text. The README is written by hand afterwards."""
import csv
import datetime
import hashlib
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/Users/mohitpatle/Downloads/Project-Receipt Data Extraction Project - SmolVLM")
MODEL_DIR = "models/ft/full256_rapidocr_2560_5ep"
NAME = Path(MODEL_DIR).name
RUN = "test_smol_round5_rapidocr"
BAR = 90.29
R2_DEV, R4_DEV = "dev100_ft_full_vision_2560_5ep_ep5", "dev100_ft_full256_ocr_2560_5ep_ep4"
TEST_NAMES, MANUAL_NAMES = "splits/test360.txt", "splits/test_manual10.txt"
OCR_TRAIN, OCR_TEST = "ocr_dataset/train", "ocr_dataset/test"
R4 = "test_smol_round4_ocr"
EARLIER = [(R4, "round4"), (f"{R4}/same360_test_smol_round2_vision", "round2"),
           (f"{R4}/same360_test_smol_round3_500m", "round3"), (f"{R4}/same360_test_smol_full_2560", "round1")]
ATTRIBUTION = "\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"


def sh(cmd, log=None, cwd=ROOT):
    print("$", " ".join(cmd), flush=True)
    out = open(log, "a") if log else None
    subprocess.run(cmd, cwd=cwd, check=True, stdout=out, stderr=subprocess.STDOUT if out else None)


def git(*args):
    """git with retries: VS Code's own git calls can hold .git/index.lock for a moment."""
    for _ in range(20):
        r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
        if r.returncode == 0 or "index.lock" not in r.stderr:
            break
        time.sleep(3)
    print("$ git", *args, flush=True)
    if (r.stdout + r.stderr).strip():
        print((r.stdout + r.stderr).strip(), flush=True)
    r.check_returncode()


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


def scores(run):
    s = summary(run)
    return dict(overall=metric(s, "overall_accuracy_pct"), exact=metric(s, "macro_exact_accuracy_pct"),
                fuzzy=metric(s, "macro_fuzzy_accuracy_pct"), f1=metric(s, "line_items_f1_pct"),
                all8=metric(s, "receipts_all_fields_correct_pct"), valid=metric(s, "valid_json_pct"))


train_rows = list(csv.DictReader(open(ROOT / MODEL_DIR / "train_log.csv")))
val = {int(r["epoch"]): float(r["loss"]) for r in train_rows if r["kind"] == "val"}
assert 5 in val, "training is not finished"
hours = float(train_rows[-1]["elapsed_s"]) / 3600
exp = {r["run"]: r for r in csv.DictReader(open(ROOT / "results/experiments.csv"))}
rows = {n: dict(scores(f"dev100_ft_{NAME}_ep{n}"), val=val[n]) for n in (3, 4, 5)}
best = max((3, 4, 5), key=lambda n: (rows[n]["overall"], -rows[n]["val"]))
for n in (3, 4, 5):
    print(f"epoch {n}: {rows[n]}", flush=True)
print(f"best epoch by the rule: {best} ({rows[best]['overall']:.2f}% overall)", flush=True)
if rows[best]["overall"] <= BAR:
    print(f"NOT above {BAR}%: no fifth test run (the README reports the dev100 scores only)", flush=True)
    sys.exit(0)

b, r2, r4 = rows[best], scores(R2_DEV), scores(R4_DEV)
e, e2, e4 = exp[f"dev100_ft_{NAME}_ep{best}"], exp[R2_DEV], exp[R4_DEV]
epoch_rows = "\n".join(
    (f"| **{n}** | **{rows[n]['val']:.4f}** | **{rows[n]['overall']:.2f}%** | **{rows[n]['exact']:.2f}%** | "
     f"**{rows[n]['f1']:.2f}%** | **{rows[n]['valid']:.2f}%** |") if n == best else
    (f"| {n} | {rows[n]['val']:.4f} | {rows[n]['overall']:.2f}% | {rows[n]['exact']:.2f}% | "
     f"{rows[n]['f1']:.2f}% | {rows[n]['valid']:.2f}% |") for n in (3, 4, 5))
reached = "is reached" if b["overall"] > 90 else "is not reached"

TEXT = f"""# Final configuration, round 5 (frozen {datetime.date.today().isoformat()}, before the fifth test run)

Everything below was chosen on dev100 only, by the rule fixed in `notes/round5_plan.md` before any round-5 score.
Nothing in this file may change after the test run. The round-1 to round-4 files are not changed; their test results
stay in the README as they are.

**Why there is a round 5.** Round 4 (ML Kit OCR lines with boxes in the prompt) was no better than round 2 on the test
split. The user said the OCR was not used the way they meant and gave their own OCR text (`ocr_dataset/`, RapidOCR,
one receipt row per line). Their design: OCR text + image + prompt -> SmolVLM-256M -> JSON. This is a **fifth test
run, on the same 360 test receipts as round 4** (`{TEST_NAMES}`; the 10 in `{MANUAL_NAMES}` stay aside for the user's
manual testing); the README reports all five. What was seen of the test split before this round is listed in
`notes/round5_plan.md`; nothing more was seen since.

## Model

| Item | Value |
|---|---|
| Base model | `HuggingFaceTB/SmolVLM-256M-Instruct`, revision `7e3e67edbbed1bf9888184d9df282b700a323964` |
| Base weights sha256 (`model.safetensors`) | `74dea5904032e5ae99a2e0eef5179e6ac0f1dedc3ab0c7c2a5d4d387c843203e` |
| Fine-tuned model | `{MODEL_DIR}/epoch{best}/` (not in git: 1.0 GB; keep this folder) |
| Fine-tuned weights sha256 (`model.safetensors`) | `{sha256(f"{MODEL_DIR}/epoch{best}/model.safetensors")}` |
| Fine-tuned `config.json` sha256 | `{sha256(f"{MODEL_DIR}/epoch{best}/config.json")}` |

How it was trained (`{MODEL_DIR}/train_config.json`, `train_log.csv`):
- **Change from round 4**: the prompt starts with the user's RapidOCR row text (`{OCR_TRAIN}/<name>.txt`) instead of
  the ML Kit lines and boxes.
- **Same as rounds 2 and 4**: SmolVLM-256M, full fine-tune including the vision encoder (8 tiles at a time), AdamW lr
  2e-5, gradient checkpointing, the same 498 training receipts, loss on the answer tokens only, 5-epoch cosine
  schedule with 10 warmup steps, 4 examples per optimizer step, gradient clipping 1.0, seed 0, fp32 weights with bf16
  autocast, longest edge 2560, MPS cap 1.0. Training data: `finetune_ocr5/` (`src/make_finetune_data.py
  --ocr-txt-dir {OCR_TRAIN} --out finetune_ocr5`).
- **Training time**: {hours:.1f} h on the Apple GPU (round 4: 6.6 h).
- **Epoch choice**: epoch {best}, by the fixed rule: the best dev100 overall accuracy of epochs 3, 4 and 5; a tie
  goes to the lower validation loss.

| Epoch | Validation loss | dev100 overall | Exact | Line-item F1 | Valid JSON |
|---|---|---|---|---|---|
| 1 | {val[1]:.4f} | not scored | | | |
| 2 | {val[2]:.4f} | not scored | | | |
{epoch_rows}

## Inference

| Item | Value |
|---|---|
| OCR | the user's RapidOCR text (`{OCR_TEST}/<name>.txt` for the test split; `ocr_dataset/ocr_run.log`), used as given |
| Prompt | `src/common.py::ocr_txt_prompt`, format `ocr-rows-txt-v1`: the header "Text found by OCR, one row of the receipt per line (the OCR can be wrong):", the OCR text (trailing spaces and leading/trailing blank lines removed), a blank line, then `src/prompt_short.txt` ("Extract the information from this receipt as one JSON object with the keys company, date, address, tax_number, line_items, total, tax_amount, service_charge."). Rows cut from the bottom only above 3072 tokens |
| Chat format | `processor.apply_chat_template` with one image and the prompt, generation prompt added |
| Image loading | EXIF rotation, RGB, original size; no pre-shrinking |
| Resolution | processor `size.longest_edge` = **2560**, PIL backend (LANCZOS), 512×512 tiles + 1 global image |
| Max new tokens | 934 |
| Decoding | greedy: `do_sample=False`, `num_beams=1` |
| Precision | bf16 weights, not quantized |
| Output check | one JSON object; markdown code fences may be stripped; nothing repaired; keys must be among the 8 (items: among the 4); missing keys become null; invalid answers get no `.json` and score 0 on every field |
| Cleanup | rules 1–5 in `src/run_model.py::clean_values` |
| Scoring | `src/evaluate.py` (sha256 `{sha256("src/evaluate.py")}`, unchanged since round 1) |

Code checksums for this file:
- `src/run_model.py` sha256 `{sha256("src/run_model.py")}` (changed in round 5: `--ocr-txt-dir`; checked to give
  byte-identical answers without it and with `--ocr-dir`, see `notes/round5_plan.md`)
- `src/common.py` sha256 `{sha256("src/common.py")}` (changed in round 5: `ocr_txt_prompt`)
- `src/make_finetune_data.py` sha256 `{sha256("src/make_finetune_data.py")}`
- `src/finetune.py` sha256 `{sha256("src/finetune.py")}`
- `src/compare_runs.py` sha256 `{sha256("src/compare_runs.py")}`

## dev100 result of this configuration

From `results/dev100_ft_{NAME}_ep{best}/summary.csv`, with the round-2 (256M, no OCR) and round-4 (256M, ML Kit OCR)
models for comparison:

| Metric | Round 5 (256M + RapidOCR text, epoch {best}) | Round 2 (256M) | Round 4 (256M + ML Kit) |
|---|---|---|---|
| Overall accuracy | **{b['overall']:.2f}%** | {r2['overall']:.2f}% | {r4['overall']:.2f}% |
| Exact accuracy | {b['exact']:.2f}% | {r2['exact']:.2f}% | {r4['exact']:.2f}% |
| 95%-similar | {b['fuzzy']:.2f}% | {r2['fuzzy']:.2f}% | {r4['fuzzy']:.2f}% |
| Line-item F1 | {b['f1']:.2f}% | {r2['f1']:.2f}% | {r4['f1']:.2f}% |
| All 8 fields right | {b['all8']:.2f}% | {r2['all8']:.2f}% | {r4['all8']:.2f}% |
| Valid JSON | {b['valid']:.2f}% | {r2['valid']:.2f}% | {r4['valid']:.2f}% |
| Time (model only, OCR not included) | {float(e['mean_seconds_per_receipt']):.2f} s per receipt | {float(e2['mean_seconds_per_receipt']):.2f} s | {float(e4['mean_seconds_per_receipt']):.2f} s |
| Peak memory | {float(e['peak_memory_gb']):.2f} GB (MPS driver) | {float(e2['peak_memory_gb']):.2f} GB | {float(e4['peak_memory_gb']):.2f} GB |

The 90% target {reached} on dev100. dev100 has now been used to choose among 2 prompts and 24 fine-tuned
checkpoints (12 in round 1, 3 each in rounds 2 to 5), and for the OCR analyses that led to rounds 4 and 5, so the
test result is expected to be lower. In rounds 1–4 the test was 3.2, 1.6, 1.0 and 4.6 points below dev100. A guess
written before the test: 1 to 5 points below dev100.

## Test run plan (round 5, once)

Run by `notes/round5_scripts/round5_select_and_test.py` right after this file is committed (the chain is
`notes/round5_scripts/overnight_round5.sh`).

```bash
# 1. Inference on the 360 test receipts (not the 10 in {MANUAL_NAMES}), with the user's OCR text
caffeinate -i -s .venv/bin/python src/run_model.py --split test --names-file {TEST_NAMES} --run {RUN} \\
    --model {MODEL_DIR}/epoch{best} --longest-edge 2560 --ocr-txt-dir {OCR_TEST}
# 2. Score and 95% ranges (20,000 bootstrap resamples), as before
.venv/bin/python src/evaluate.py --split test --names-file {TEST_NAMES} --run {RUN}
.venv/bin/python src/bootstrap.py --run {RUN}
# 3. Paired comparisons on the same 360 with round 4 and with rounds 2, 3 and 1 (scored on the 360 in round 4)
.venv/bin/python src/compare_runs.py --a {R4} --b {RUN} --out results/{RUN}/compare_with_round4.csv
.venv/bin/python src/compare_runs.py --a {R4}/same360_test_smol_round2_vision --b {RUN} --out results/{RUN}/compare_with_round2.csv
.venv/bin/python src/compare_runs.py --a {R4}/same360_test_smol_round3_500m --b {RUN} --out results/{RUN}/compare_with_round3.csv
.venv/bin/python src/compare_runs.py --a {R4}/same360_test_smol_full_2560 --b {RUN} --out results/{RUN}/compare_with_round1.csv
```
"""

t360 = (ROOT / TEST_NAMES).read_text().split()
ocr_test = {p.stem for p in (ROOT / OCR_TEST).glob("*.txt")}
assert len(t360) == 360 and set(t360) <= ocr_test and len(ocr_test) == 370, "test OCR text files do not match"
assert not (ROOT / "outputs" / RUN).exists() and not (ROOT / "results" / RUN).exists(), "test run folder exists"
(ROOT / "FINAL_CONFIG_ROUND5.md").write_text(TEXT)
git("add", "FINAL_CONFIG_ROUND5.md")
git("commit", "-q", "-m", f"Round 5 freeze: SmolVLM-256M + the user's RapidOCR text, epoch {best} "
                          f"(dev100 {b['overall']:.2f}%), before the fifth test run{ATTRIBUTION}")
print(f"frozen and committed; test run starts {datetime.datetime.now():%H:%M:%S}", flush=True)

sh(["caffeinate", "-i", "-s", ".venv/bin/python", "src/run_model.py", "--split", "test", "--names-file", TEST_NAMES,
    "--run", RUN, "--model", f"{MODEL_DIR}/epoch{best}", "--longest-edge", "2560", "--ocr-txt-dir", OCR_TEST],
   log=ROOT / "outputs" / f"{RUN}.log")
n_raw = len(list((ROOT / "outputs" / RUN / "raw").glob("*.txt")))
assert n_raw == 360, f"{n_raw} answers written, expected 360"
sh([".venv/bin/python", "src/evaluate.py", "--split", "test", "--names-file", TEST_NAMES, "--run", RUN])
sh([".venv/bin/python", "src/bootstrap.py", "--run", RUN])
for other, tag in EARLIER:
    sh([".venv/bin/python", "src/compare_runs.py", "--a", other, "--b", RUN, "--out", f"results/{RUN}/compare_with_{tag}.csv"])
s = summary(RUN)
boot = {r["metric"]: r for r in csv.DictReader(open(ROOT / "results" / RUN / "bootstrap.csv"))}
ov = boot["overall_accuracy_pct"]
git("add", f"outputs/{RUN}", f"results/{RUN}")
git("commit", "-q", "-m",
    f"Round 5 test run: {ov['value']}% overall ({ov['low_2.5pct']}-{ov['high_97.5pct']}%), "
    f"line-item F1 {metric(s, 'line_items_f1_pct'):.2f}%\n\nSmolVLM-256M + the user's RapidOCR text (FINAL_CONFIG_ROUND5.md), "
    f"run once on the 360 test receipts of round 4 ({MANUAL_NAMES} kept aside), scored, bootstrapped and compared "
    f"(paired, same 360) with the round-4, round-2, round-3 and round-1 test runs. README to follow.{ATTRIBUTION}")
print(f"TEST DONE {datetime.datetime.now():%H:%M:%S}: overall {ov['value']}% ({ov['low_2.5pct']}-{ov['high_97.5pct']}%), "
      f"exact {metric(s, 'macro_exact_accuracy_pct'):.2f}%, F1 {metric(s, 'line_items_f1_pct'):.2f}%, "
      f"all 8 {metric(s, 'receipts_all_fields_correct_pct'):.2f}%, valid {metric(s, 'valid_json_pct'):.2f}%", flush=True)
