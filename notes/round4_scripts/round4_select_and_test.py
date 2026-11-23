"""Round 4, steps 2-4 of the selection rule fixed in notes/round4_plan.md, done mechanically after the dev100 scoring
of epochs 3, 4 and 5: pick the epoch (best dev100 overall; tie -> lower validation loss); if it beats the best 256M
model so far (round 2, 87.86%), write FINAL_CONFIG_ROUND4.md and commit it, then OCR the 370 test images, run the
test split once, score it, bootstrap it, compare it with the round-2, round-3 and round-1 test runs, and commit.
Otherwise stop: no fourth test run. Only aggregate files are read; no test label, error row or test OCR text.
The README is written by hand afterwards."""
import csv
import datetime
import hashlib
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/Users/mohitpatle/Downloads/Project-Receipt Data Extraction Project - SmolVLM")
# Hold added 2026-11-23 20:47 when the user asked to keep 10 test images aside: wait until the 360/10 split is set up,
# then restart this script so the updated code runs.
GO = Path(__file__).with_name("GO_360")
if not GO.exists():
    print(f"{datetime.datetime.now():%H:%M:%S} waiting for {GO.name} (360/10 test split being set up)", flush=True)
    while not GO.exists():
        time.sleep(15)
    os.execv(sys.executable, [sys.executable, *sys.argv])
MODEL_DIR = "models/ft/full256_ocr_2560_5ep"
NAME = Path(MODEL_DIR).name
RUN = "test_smol_round4_ocr"
TEST_NAMES, MANUAL_NAMES = "splits/test360.txt", "splits/test_manual10.txt"  # 360 tested, 10 kept aside by the user
EARLIER = [("test_smol_round2_vision", "round2"), ("test_smol_round3_500m", "round3"), ("test_smol_full_2560", "round1")]
BAR = 87.86
R2_DEV, R3_DEV = "dev100_ft_full_vision_2560_5ep_ep5", "dev100_ft_full500_vision_2560_5ep_lr3e-4_ep5"
SIMULATOR = "5F6ABBBF-958D-441B-BA25-11B554EBDAA7"  # iPhone 17 simulator used for all OCR so far
FLUTTER = str(Path.home() / "flutter/bin/flutter")  # the user's Flutter 3.47.8 (VS Code uses it too)
ATTRIBUTION = "\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"


def sh(cmd, log=None, cwd=ROOT, env=None):
    print("$", " ".join(cmd), flush=True)
    out = open(log, "a") if log else None
    subprocess.run(cmd, cwd=cwd, check=True, stdout=out, stderr=subprocess.STDOUT if out else None, env=env)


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
    print(f"NOT above {BAR}%: no fourth test run (the README reports the dev100 scores only)", flush=True)
    sys.exit(0)

b, r2, r3 = rows[best], scores(R2_DEV), scores(R3_DEV)
e, e2, e3 = exp[f"dev100_ft_{NAME}_ep{best}"], exp[R2_DEV], exp[R3_DEV]
epoch_rows = "\n".join(
    (f"| **{n}** | **{rows[n]['val']:.4f}** | **{rows[n]['overall']:.2f}%** | **{rows[n]['exact']:.2f}%** | "
     f"**{rows[n]['f1']:.2f}%** | **{rows[n]['valid']:.2f}%** |") if n == best else
    (f"| {n} | {rows[n]['val']:.4f} | {rows[n]['overall']:.2f}% | {rows[n]['exact']:.2f}% | "
     f"{rows[n]['f1']:.2f}% | {rows[n]['valid']:.2f}% |") for n in (3, 4, 5))
reached = "is reached" if b["overall"] > 90 else "is not reached"

TEXT = f"""# Final configuration, round 4 (frozen {datetime.date.today().isoformat()}, before the fourth test run)

Everything below was chosen on dev100 only, by the rule fixed in `notes/round4_plan.md` before any round-4 score.
Nothing in this file may change after the test run. The round-1 to round-3 files are not changed; their test results
stay in the README as they are.

**Why there is a round 4.** The user asked for their OCR + SmolVLM design: ML Kit OCR text with the position of each
line, the image and the prompt go into SmolVLM-256M (the 500M cannot be used in the app). This is a **fourth test run,
on 360 of the same 370 test receipts**: on 2026-11-23 at 20:47, while the dev100 scoring was running and before any
dev100 or test score of this round had been seen, the user asked to keep 10 test images aside for their own manual
testing. They are listed in `splits/test_manual10.txt`: the 7 the user had already copied to `new_receipts/` (receipt1,
3, 4, 7, 8, 12 and 16) and 3 drawn at random with seed 0 from the other 363 (receipt71, 567 and 611). The other 360
are in `splits/test360.txt`. The earlier test runs are scored again on the same 360, so the comparison stays like for
like; the README reports all four. What was seen of the test split before this round is listed in
`notes/round4_plan.md`; nothing more was seen since.

## Model

| Item | Value |
|---|---|
| Base model | `HuggingFaceTB/SmolVLM-256M-Instruct`, revision `7e3e67edbbed1bf9888184d9df282b700a323964` |
| Base weights sha256 (`model.safetensors`) | `74dea5904032e5ae99a2e0eef5179e6ac0f1dedc3ab0c7c2a5d4d387c843203e` |
| Fine-tuned model | `{MODEL_DIR}/epoch{best}/` (not in git: 1.0 GB; keep this folder) |
| Fine-tuned weights sha256 (`model.safetensors`) | `{sha256(f"{MODEL_DIR}/epoch{best}/model.safetensors")}` |
| Fine-tuned `config.json` sha256 | `{sha256(f"{MODEL_DIR}/epoch{best}/config.json")}` |

How it was trained (`{MODEL_DIR}/train_config.json`, `train_log.csv`):
- **Change from round 2**: the prompt starts with the receipt's ML Kit OCR lines and their boxes (below); the vision
  encoder runs on 8 tiles at a time (`--vision-chunk 8`, as in round 3: the same result up to rounding).
- **Same as round 2**: SmolVLM-256M, full fine-tune including the vision encoder, AdamW lr 2e-5, gradient
  checkpointing, the same 498 training receipts, loss on the answer tokens only, 5-epoch cosine schedule with 10
  warmup steps, 4 examples per optimizer step, gradient clipping 1.0, seed 0, fp32 weights with bf16 autocast,
  longest edge 2560, MPS cap 1.0. Training data: `finetune_ocr/` (`src/make_finetune_data.py --ocr-dir
  ocr/mlkit/train --out finetune_ocr`).
- **Training time**: {hours:.1f} h on the Apple GPU (round 2: 5 h 40 min).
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
| OCR | Google ML Kit text recognition v2, Latin script, bundled model, in the iOS simulator (`app/receipt_scanner/integration_test/ocr_lines_test.dart`, sha256 `{sha256("app/receipt_scanner/integration_test/ocr_lines_test.dart")}`), saved by `src/collect_ocr.py` (sha256 `{sha256("src/collect_ocr.py")}`): every text line with its box in image pixels |
| Prompt | `src/common.py::ocr_prompt`, format `ocr-lines-box1000-v1`: a header line, the OCR lines in reading order as `[left,top,right,bottom] text` (box scaled to 0-1000), a blank line, then `src/prompt_short.txt` ("Extract the information from this receipt as one JSON object with the keys company, date, address, tax_number, line_items, total, tax_amount, service_charge."). OCR lines cut from the bottom only above 3072 tokens |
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
- `src/run_model.py` sha256 `{sha256("src/run_model.py")}` (changed in round 4: `--ocr-dir`; checked to give
  byte-identical answers without it, see `notes/round4_plan.md`)
- `src/common.py` sha256 `{sha256("src/common.py")}` (changed in round 4: the OCR prompt)
- `src/make_finetune_data.py` sha256 `{sha256("src/make_finetune_data.py")}`
- `src/finetune.py` sha256 `{sha256("src/finetune.py")}`
- `src/compare_runs.py` sha256 `{sha256("src/compare_runs.py")}`

## dev100 result of this configuration

From `results/dev100_ft_{NAME}_ep{best}/summary.csv`, with the round-2 (256M, no OCR) and round-3 (500M, cannot be
used) models for comparison:

| Metric | Round 4 (256M + OCR, epoch {best}) | Round 2 (256M) | Round 3 (500M) |
|---|---|---|---|
| Overall accuracy | **{b['overall']:.2f}%** | {r2['overall']:.2f}% | {r3['overall']:.2f}% |
| Exact accuracy | {b['exact']:.2f}% | {r2['exact']:.2f}% | {r3['exact']:.2f}% |
| 95%-similar | {b['fuzzy']:.2f}% | {r2['fuzzy']:.2f}% | {r3['fuzzy']:.2f}% |
| Line-item F1 | {b['f1']:.2f}% | {r2['f1']:.2f}% | {r3['f1']:.2f}% |
| All 8 fields right | {b['all8']:.2f}% | {r2['all8']:.2f}% | {r3['all8']:.2f}% |
| Valid JSON | {b['valid']:.2f}% | {r2['valid']:.2f}% | {r3['valid']:.2f}% |
| Time (model only, OCR not included) | {float(e['mean_seconds_per_receipt']):.2f} s per receipt | {float(e2['mean_seconds_per_receipt']):.2f} s | {float(e3['mean_seconds_per_receipt']):.2f} s |
| Peak memory | {float(e['peak_memory_gb']):.2f} GB (MPS driver) | {float(e2['peak_memory_gb']):.2f} GB | {float(e3['peak_memory_gb']):.2f} GB |

The 90% target {reached} on dev100. dev100 has now been used to choose among 2 prompts and 21 fine-tuned
checkpoints (12 in round 1, 3 each in rounds 2, 3 and 4), and for the OCR analysis that led to this design, so the
test result is expected to be lower. In rounds 1–3 the test was 3.2, 1.6 and 1.0 points below dev100. A guess
written before the test: 1 to 3 points below dev100.

## Test run plan (round 4, once)

Run by `notes/round4_scripts/round4_select_and_test.py` right after this file is committed (the chain is
`notes/round4_scripts/overnight_round4.sh`).

```bash
# 1. OCR of all 370 test images (images only; labels are not read; the 10 kept aside get OCR for manual testing);
#    display kept on, as for the train OCR
(cd app/receipt_scanner && caffeinate -d -u -i -s ~/flutter/bin/flutter test integration_test/ocr_lines_test.dart -d {SIMULATOR} \\
    --dart-define=LIST="$PWD/../../notes/round4_scripts/test_images.txt" > ../../notes/round4_scripts/ocr_test.log)
.venv/bin/python src/collect_ocr.py notes/round4_scripts/ocr_test.log --images-dir test/receipt_images --out ocr/mlkit/test
# 2. Inference on the 360 test receipts (not the 10 in {MANUAL_NAMES})
caffeinate -i -s .venv/bin/python src/run_model.py --split test --names-file {TEST_NAMES} --run {RUN} \\
    --model {MODEL_DIR}/epoch{best} --longest-edge 2560 --ocr-dir ocr/mlkit/test
# 3. Score and 95% ranges (20,000 bootstrap resamples), as before
.venv/bin/python src/evaluate.py --split test --names-file {TEST_NAMES} --run {RUN}
.venv/bin/python src/bootstrap.py --run {RUN}
# 4. The earlier test runs scored again on the same 360 (their own results folders are not touched), then paired
#    comparisons on the 360
for OLD in test_smol_round2_vision test_smol_round3_500m test_smol_full_2560; do
  .venv/bin/python src/evaluate.py --split test --names-file {TEST_NAMES} --run $OLD --res-dir results/{RUN}/same360_$OLD
  .venv/bin/python src/bootstrap.py --run {RUN}/same360_$OLD
done
.venv/bin/python src/compare_runs.py --a {RUN}/same360_test_smol_round2_vision --b {RUN} --out results/{RUN}/compare_with_round2.csv
.venv/bin/python src/compare_runs.py --a {RUN}/same360_test_smol_round3_500m --b {RUN} --out results/{RUN}/compare_with_round3.csv
.venv/bin/python src/compare_runs.py --a {RUN}/same360_test_smol_full_2560 --b {RUN} --out results/{RUN}/compare_with_round1.csv
```
"""

t360, m10 = ((ROOT / f).read_text().split() for f in (TEST_NAMES, MANUAL_NAMES))
all370 = {p.stem for p in (ROOT / "test/receipt_images").glob("*.jpg")}
assert len(t360) == 360 and len(m10) == 10 and not set(t360) & set(m10) and set(t360) | set(m10) == all370
assert not (ROOT / "outputs" / RUN).exists() and not (ROOT / "results" / RUN).exists(), "test run folder exists"
assert not (ROOT / "ocr/mlkit/test").exists(), "test OCR exists already"
(ROOT / "FINAL_CONFIG_ROUND4.md").write_text(TEXT)
git("add", "FINAL_CONFIG_ROUND4.md", TEST_NAMES, MANUAL_NAMES)
git("commit", "-q", "-m", f"Round 4 freeze: SmolVLM-256M + OCR epoch {best} (dev100 {b['overall']:.2f}%), "
                          f"before the fourth test run{ATTRIBUTION}")
print(f"frozen and committed; test OCR starts {datetime.datetime.now():%H:%M:%S}", flush=True)

# 1. OCR of the test images. The display is switched on and kept on while the simulator runs (caffeinate -d -u), as
# it was during the train OCR; up to 3 attempts. Only the Flutter tool's own lines of the log are printed, no OCR text.
images = sorted((ROOT / "test/receipt_images").glob("*.jpg"), key=lambda p: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.stem)])
assert len(images) == 370
lst = ROOT / "notes/round4_scripts/test_images.txt"
lst.write_text("\n".join(str(p) for p in images) + "\n")
env = dict(os.environ, GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="credential.helper", GIT_CONFIG_VALUE_0="",
           GIT_TERMINAL_PROMPT="0")
ocr_log = ROOT / "notes/round4_scripts/ocr_test.log"
ocr_cmd = ["caffeinate", "-d", "-u", "-i", "-s", FLUTTER, "test", "integration_test/ocr_lines_test.dart",
           "-d", SIMULATOR, f"--dart-define=LIST={lst}"]
n_ocr = 0
for attempt in (1, 2, 3):
    if attempt > 1:  # clean restart: stray flutter run, simulator
        subprocess.run(["pkill", "-f", "integration_test/ocr_lines_test.dart"], capture_output=True)
        subprocess.run(["xcrun", "simctl", "shutdown", SIMULATOR], capture_output=True)
        time.sleep(10)
    subprocess.run(["xcrun", "simctl", "boot", SIMULATOR], capture_output=True)  # fails harmlessly when already booted
    print(f"$ {' '.join(ocr_cmd)}  (attempt {attempt}, {datetime.datetime.now():%H:%M:%S})", flush=True)
    with open(ocr_log, "w") as out:
        try:
            code = subprocess.run(ocr_cmd, cwd=ROOT / "app/receipt_scanner", stdout=out, stderr=subprocess.STDOUT,
                                  env=env, timeout=90 * 60).returncode
        except subprocess.TimeoutExpired:
            code = "timeout after 90 min"
    tool = [ln[:300] for ln in ocr_log.read_text(errors="replace").splitlines()
            if "OCRLINES" not in ln and '","' not in ln and not ln.lstrip().startswith("[")]
    print(f"flutter test exit {code} at {datetime.datetime.now():%H:%M:%S}; last tool lines:\n" + "\n".join(tool[-12:]),
          flush=True)
    if code != 0:
        continue
    sh([".venv/bin/python", "src/collect_ocr.py", str(ocr_log), "--images-dir", "test/receipt_images", "--out", "ocr/mlkit/test"])
    n_ocr = len(list((ROOT / "ocr/mlkit/test").glob("*.json")))
    if n_ocr == 370:
        break
    print(f"OCR saved for {n_ocr} of 370 test images", flush=True)
assert n_ocr == 370, f"test OCR failed after 3 attempts ({n_ocr} of 370 images saved)"

# 2-4. Inference on the 360 (not the 10 kept aside) and scoring; the earlier test runs scored again on the same 360
# into results/{RUN}/same360_<run>/ (their own folders untouched); paired comparisons on the 360
sh(["caffeinate", "-i", "-s", ".venv/bin/python", "src/run_model.py", "--split", "test", "--names-file", TEST_NAMES,
    "--run", RUN, "--model", f"{MODEL_DIR}/epoch{best}", "--longest-edge", "2560", "--ocr-dir", "ocr/mlkit/test"],
   log=ROOT / "outputs" / f"{RUN}.log")
n_raw = len(list((ROOT / "outputs" / RUN / "raw").glob("*.txt")))
assert n_raw == 360, f"{n_raw} answers written, expected 360"
sh([".venv/bin/python", "src/evaluate.py", "--split", "test", "--names-file", TEST_NAMES, "--run", RUN])
sh([".venv/bin/python", "src/bootstrap.py", "--run", RUN])
for other, tag in EARLIER:
    same = f"{RUN}/same360_{other}"
    sh([".venv/bin/python", "src/evaluate.py", "--split", "test", "--names-file", TEST_NAMES, "--run", other,
        "--res-dir", f"results/{same}"])
    sh([".venv/bin/python", "src/bootstrap.py", "--run", same])
    sh([".venv/bin/python", "src/compare_runs.py", "--a", same, "--b", RUN, "--out", f"results/{RUN}/compare_with_{tag}.csv"])
s = summary(RUN)
boot = {r["metric"]: r for r in csv.DictReader(open(ROOT / "results" / RUN / "bootstrap.csv"))}
ov = boot["overall_accuracy_pct"]
git("add", f"outputs/{RUN}", f"results/{RUN}", "ocr/mlkit/test")
git("commit", "-q", "-m",
    f"Round 4 test run: {ov['value']}% overall ({ov['low_2.5pct']}-{ov['high_97.5pct']}%), "
    f"line-item F1 {metric(s, 'line_items_f1_pct'):.2f}%\n\nSmolVLM-256M + ML Kit OCR (FINAL_CONFIG_ROUND4.md), run once on "
    f"360 of the 370 test receipts (10 kept aside for the user's manual testing: {MANUAL_NAMES}), scored, "
    f"bootstrapped and compared (paired, on the same 360) with the round-2, round-3 and round-1 test runs. "
    f"README to follow.{ATTRIBUTION}")
print(f"TEST DONE {datetime.datetime.now():%H:%M:%S}: overall {ov['value']}% ({ov['low_2.5pct']}-{ov['high_97.5pct']}%), "
      f"exact {metric(s, 'macro_exact_accuracy_pct'):.2f}%, F1 {metric(s, 'line_items_f1_pct'):.2f}%, "
      f"all 8 {metric(s, 'receipts_all_fields_correct_pct'):.2f}%, valid {metric(s, 'valid_json_pct'):.2f}%", flush=True)
