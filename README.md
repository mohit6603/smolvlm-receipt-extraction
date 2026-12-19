<div align="center">

# SmolVLM Receipt Extraction

**A 256M-parameter vision-language model, fine-tuned to turn a receipt image into structured JSON. It runs locally on a laptop.**

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.15%20(MPS)-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Transformers-5.22-FFD21E?logo=huggingface&logoColor=black)](https://github.com/huggingface/transformers)
[![Model](https://img.shields.io/badge/Base%20model-SmolVLM--256M--Instruct-8A2BE2)](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct)
[![Flutter](https://img.shields.io/badge/App-Flutter-02569B?logo=flutter&logoColor=white)](app/receipt_scanner)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Live demo](https://img.shields.io/badge/Live%20demo-Azure-0078D4?logo=microsoftazure&logoColor=white)](https://receipt-extraction.whitebeach-77a88ac6.centralindia.azurecontainerapps.io)

**90.36%** field accuracy on 360 held-out test receipts · **1.9 s** per receipt · **2.7 GB** peak memory · **99.2%** valid JSON

**[▶ Try the live demo](https://receipt-extraction.whitebeach-77a88ac6.centralindia.azurecontainerapps.io)** · [Results](#results) · [How it works](#how-it-works) · [Demo](#demo) · [Quick start](#quick-start) · [Technical report](docs/TECHNICAL_REPORT.md)

</div>

<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/pipeline-example-dark.png">
  <img alt="A held-out test receipt, its RapidOCR row text, and the JSON returned by the fine-tuned SmolVLM-256M. All 8 fields are correct." src="docs/assets/pipeline-example-light.png">
</picture>

## Overview

Receipts are messy: thermal-printer fonts, crumpled paper, many layouts. This project fine-tunes
[SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct), one of the smallest open
vision-language models, to read a receipt and return **one JSON object with 8 fields**. The model sees two inputs: the
image, and the receipt's OCR text from [RapidOCR](https://github.com/RapidAI/RapidOCR).

| Field | Type | Example |
|---|---|---|
| `company` | string | `"ONE ONE THREE SEAFOOD RESTAURANT SDN BHD"` |
| `date` | string | `"22-05-2018"` |
| `address` | string | `"NO.1, TAMAN SRI DENGKIL, JALAN AIR HITAM 43800 DENGKIL, SELANGOR."` |
| `tax_number` | string | `"000670224384"` |
| `line_items` | list of `{description, quantity, unit_price, amount}` | `[{"description": "WHITE RICE", "quantity": 1, "unit_price": null, "amount": "4.00"}]` |
| `total` | string (amount) | `"71.00"` |
| `tax_amount` | string (amount) | `"4.02"` |
| `service_charge` | string (amount) or `null` | `null` |

**Highlights**

- 🎯 **90.36% overall accuracy** on 360 held-out [SROIE](https://rrc.cvc.uab.es/?ch=13) test receipts (95% bootstrap interval 88.77–91.87%).
- 🪶 **Small and fast.** 256M parameters, 16× smaller than the Qwen3-VL-4B baseline. About 1.9 s per receipt on an Apple M5 GPU, against about 21 s for Qwen.
- 🔒 **Fully local.** Training, inference and OCR all run on one MacBook Air (16 GB). No receipt is sent to an external API (the hosted demo runs the same model and OCR on its own Azure server).
- 🧪 **Careful evaluation.** Every model was frozen on a dev split before its test run. All 5 experiment rounds are reported, with bootstrap intervals and paired comparisons.
- 📱 **End to end.** A web demo ([live on Azure](https://receipt-extraction.whitebeach-77a88ac6.centralindia.azurecontainerapps.io)) and a Flutter app (Android/iOS) with editable fields, served by a model server.

## Results

The final model (round 5) is SmolVLM-256M, fully fine-tuned (vision encoder included), with RapidOCR row text in the
prompt.

| Metric (360 held-out test receipts) | Final model |
|---|---|
| **Overall field accuracy**: 7 single-value fields; spaces and punctuation ignored for text | **90.36%** (88.77–91.87%) |
| Exact-match field accuracy | 86.83% (85.24–88.37%) |
| 95%-similar field accuracy | 92.54% |
| Line-item F1: description, quantity, unit price and amount must all match | 56.61% |
| Receipts with all 7 single-value fields right | 57.5% (207 of 360) |
| Valid JSON output | 99.17% (357 of 360) |
| Speed, model only, Apple M5 GPU (MPS, bf16) | 1.88 s mean · 1.81 s median |
| Peak GPU memory | 2.67 GB |

<table>
<tr>
<td width="50%">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/accuracy-by-round-dark.png">
  <img alt="Overall test accuracy by round: 79.33%, 86.35%, 89.33%, 85.71%, 90.36%" src="docs/assets/accuracy-by-round-light.png">
</picture>
</td>
<td width="50%">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/accuracy-per-field-dark.png">
  <img alt="Per-field accuracy of the final model: service_charge 98.3%, date 95.3%, tax_number 95.3%, tax_amount 93.6%, total 91.9%, company 84.7%, address 73.3%" src="docs/assets/accuracy-per-field-light.png">
</picture>
</td>
</tr>
</table>

### Five rounds of experiments

Each round asked one question. Its plan and its rule for choosing a checkpoint were committed before training, and the
chosen configuration was frozen before its single test run.

| Round | Model and input | What changed | Test overall (same 360 receipts) | Line-item F1 |
|---|---|---|---|---|
| 1 | SmolVLM-256M, image only | Full fine-tune of the language model; vision encoder frozen | 79.33% | 38.57% |
| 2 | SmolVLM-256M, image only | Vision encoder trained too | 86.35% | 55.35% |
| 3 | SmolVLM-500M, image only | 2× larger model, Adafactor optimizer | 89.33% | 60.92% |
| 4 | SmolVLM-256M + Google ML Kit OCR | OCR lines with bounding boxes in the prompt | 85.71% | 56.43% |
| **5** | **SmolVLM-256M + RapidOCR text** | **OCR row text (one receipt row per line) in the prompt** | **90.36%** | **56.61%** |

### Comparison with a larger model

| | Qwen3-VL-4B (baseline) | **SmolVLM-256M + OCR (this project)** |
|---|---|---|
| Parameters | 4 B (8-bit, 4.8 GB) | **256 M** (bf16, 0.5 GB) + 32 MB OCR models |
| Test overall accuracy (same 360) | 96.27% | 90.36% |
| Line-item F1 | 83.81% | 56.61% |
| Seconds per receipt (Apple GPU) | ~21 s | **1.88 s** (+ 1–3 s OCR on CPU) |
| Peak memory | 6.4 GB | **2.67 GB** |

**Takeaways**

- **Good OCR text beats more parameters.** The small model mostly fails at *reading*: one wrong digit, or a skipped
  line in a long address. With clean row text it can copy characters instead of reading them from pixels. Against
  round 2, tax-number accuracy rose by 10.6 points and address accuracy by 10.3.
- **The OCR format matters.** ML Kit lines with box coordinates (round 4) *hurt*. RapidOCR row text keeps each
  receipt row on one line (`TOTAL AMT.  RM  60.31`) and contains 546 of 595 dev label values word for word,
  against 409 for ML Kit.
- **Training the vision encoder** gave the largest single jump: +7.0 points overall and +16.8 points line-item F1
  (round 1 → 2).
- **The 256M with OCR matches the 500M at half the size.** The difference is +1.03 points (95% interval −0.60 to
  +2.62).
- **Line items are still the weak spot** (F1 56.6%). That is why the demo and the app make every field editable
  before saving.

The full numbers, error analysis and caveats are in the [technical report](docs/TECHNICAL_REPORT.md): see
[Result](docs/TECHNICAL_REPORT.md#result), [Error analysis](docs/TECHNICAL_REPORT.md#error-analysis) and
[Known limitations](docs/TECHNICAL_REPORT.md#known-limitations).

## How it works

### System architecture

```mermaid
flowchart LR
    web["Web demo<br/>browser"] --> up
    app["Flutter app<br/>Android · iOS"] --> up

    subgraph server["Local model server · demo/server.py"]
        direction LR
        up["Photo upload<br/>EXIF rotation fix"] --> ocr["RapidOCR<br/>PP-OCRv6 · ONNX"]
        ocr --> rows["OCR row text<br/>one row per line"]
        rows --> vlm["SmolVLM-256M<br/>fine-tuned"]
        up -- "image" --> vlm
        vlm --> clean["Validate + clean<br/>8 keys, 5 rules"]
    end

    clean --> form["Editable form<br/>in the client"]
    app -. "offline mode" .-> mlkit["On-device ML Kit OCR<br/>+ rule-based parser"]

    classDef model fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    class vlm model
```

### Inside the model

```mermaid
flowchart LR
    img["Receipt image"] --> resize["Resize<br/>longest edge 2560 px"]
    resize --> tiles["512×512 tiles<br/>+ 1 global view"]
    tiles --> enc["Vision encoder<br/>(SigLIP)"]
    enc --> conn["Pixel-shuffle connector<br/>64 tokens per tile"]

    txt["OCR row text<br/>+ one-line instruction"] --> tok["Tokenizer"]

    conn -- "~1,024 image tokens" --> lm["Language model<br/>SmolLM2-135M"]
    tok -- "OCR text: median ~400 tokens" --> lm
    lm --> gen["Greedy decoding<br/>≤ 934 new tokens"]
    gen --> post["JSON parse<br/>+ 5 cleanup rules"]
    post --> out["8-field JSON"]

    classDef model fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    class enc,conn,lm model
```

- **Prompt.** The receipt's OCR text (*"Text found by OCR, one row of the receipt per line (the OCR can be wrong):"*),
  followed by one sentence: *"Extract the information from this receipt as one JSON object with the keys company,
  date, address, tax_number, line_items, total, tax_amount, service_charge."*
- **Output.** The answer must be one JSON object with only the 8 keys. Nothing is repaired: invalid JSON scores zero
  on every field. Five small format rules then normalize the values (for example `"RM 9.00 SR"` → `"9.00"`). All
  five were checked against the 600 train labels.

### Training

| Setting | Value |
|---|---|
| Base model | `HuggingFaceTB/SmolVLM-256M-Instruct` (pinned revision) |
| What is trained | All 256M weights: vision encoder, connector and language model |
| Data | 498 train receipts: image + OCR text + instruction → label JSON |
| Loss | Cross-entropy on the answer tokens only |
| Optimizer | AdamW, lr 2e-5, 10 warmup steps, cosine decay, 5 epochs |
| Batch | 4 receipts per optimizer step (gradient accumulation), gradient clipping 1.0, seed 0 |
| Precision and memory | fp32 weights with bf16 autocast, gradient checkpointing, vision encoder run 8 tiles at a time |
| Image size | Longest edge 2560 px, the same for training and inference |
| Checkpoint selection | Epoch 4 of 5, best dev accuracy (92.00%) and lowest validation loss (0.0636) |
| Hardware and time | MacBook Air, Apple M5, 16 GB, PyTorch MPS · about 5 h 15 min |

### Data and evaluation protocol

```mermaid
flowchart LR
    sroie["SROIE receipts<br/>970 images + labels"] --> train["Train split<br/>600"]
    sroie --> test["Test split<br/>370"]
    train --> ft["Fine-tuning<br/>498"]
    train --> dev["dev100<br/>model selection only"]
    train --> dup["Near-duplicates of<br/>test receipts · 2, excluded"]
    test --> t360["Scored test set<br/>360"]
    test --> t10["Kept aside for<br/>manual testing · 10"]

    classDef held fill:#fef3c7,stroke:#d97706,color:#78350f
    class t360,t10 held
```

Every round followed the same protocol:

```mermaid
flowchart LR
    p1["Commit plan +<br/>selection rule"] --> p2["Fine-tune<br/>5 epochs"] --> p3["Score epochs 3–5<br/>on dev100"] --> p4["Freeze config<br/>git commit"] --> p5["Single test run<br/>on 360 receipts"] --> p6["Bootstrap CI +<br/>paired comparison"]

    classDef held fill:#fef3c7,stroke:#d97706,color:#78350f
    class p5 held
```

No test receipt was used for training or for any choice. The test labels were first read by the scorer after
round 1's answers were written. Scores use the same scorer as the earlier Qwen project (`src/evaluate.py`):
- Text fields are compared after collapsing spaces and ignoring case. In the headline score, punctuation is ignored
  too, but every letter and digit must match.
- Dates are compared as calendar dates, and amounts as numbers.
- Every interval is a 95% bootstrap over receipts (20,000 resamples).

## Demo

A web page that runs the final model on a receipt and shows the 8 fields as an editable form. The screenshot
shows a held-out test receipt. Every field, including all 4 line items, matches the label.

**Live demo: [receipt-extraction.whitebeach-77a88ac6.centralindia.azurecontainerapps.io](https://receipt-extraction.whitebeach-77a88ac6.centralindia.azurecontainerapps.io)**, the same page and model on Azure Container Apps (2 vCPU, no GPU).

- It scales to zero after about 5 minutes without visitors. The **first visit after that waits while the server starts
  and loads the model**. This took 12 s when measured, and takes longer if Azure has to download the 1.5 GB image
  again.
- A receipt then takes about 20–35 s: 21–25 s for a sample receipt, and about 34 s for an uploaded photo, OCR included.
- On CPU the model runs in fp32, because bf16 is about 20× slower there. Answers can differ slightly from the bf16 runs
  scored in [Results](#results).
- Uploaded photos are deleted after 30 minutes, or sooner when the server scales down. Please don't upload receipts
  with personal details.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/web-demo-dark.png">
  <img alt="Web demo: receipt image on the left, the extracted fields as an editable form on the right" src="docs/assets/web-demo-light.png">
</picture>

Run it on your Mac:

```bash
.venv/bin/python demo/server.py --model models/ft/full256_rapidocr_2560_5ep/epoch4
# wait for "ready: http://127.0.0.1:8000", then open it in a browser
```

- Pick one of the 10 kept-aside test receipts, or **upload or take a photo**. RapidOCR reads the photo first (about
  1–3 s on the CPU).
- Edited fields are outlined, and **Copy JSON** returns the 8-key JSON with your edits.
- The OCR text and the raw model output are shown under the form.
- `--host 0.0.0.0` lets a phone on the same Wi-Fi open the page and use its camera.

**Flutter app** ([`app/receipt_scanner`](app/receipt_scanner)): camera or gallery, editable fields, and a list of
saved receipts. It works in two modes:
- **Offline:** on-device Google ML Kit OCR and a rule-based parser.
- **Model server:** built with `--dart-define=MODEL_SERVER=http://<mac>:8000`, it sends the photo to the server above
  (`MODEL_SERVER=https://receipt-extraction.whitebeach-77a88ac6.centralindia.azurecontainerapps.io` uses the live demo).

Build steps are in the [technical report](docs/TECHNICAL_REPORT.md#the-flutter-app).

More examples, including a failure case, with the image, OCR text, model output and ground truth for each:
[`examples/`](examples).

**Deploy your own copy to Azure** ([`deploy/azure/`](deploy/azure)). You need the Azure CLI (logged in), Docker, an
Azure Container Registry, and the fine-tuned weights from step 4 of the [Quick start](#quick-start). The script builds a
`linux/amd64` image with only what the demo reads (its code, the 10 sample receipts and the weights) and pushes it to
the registry. It then creates a Container App (2 vCPU, 4 GiB) that scales to zero:

```bash
ACR=<your registry name> deploy/azure/deploy.sh   # prints the live URL; run it again to deploy a new version
```

- `BUILD=acr` builds in the registry instead, so Docker is not needed. ACR Tasks must be allowed, which free-trial
  subscriptions do not allow.
- `ENV_NAME=<name> ENV_RG=<group>` puts the app in an existing Container Apps environment. Some subscriptions allow
  only one environment per region.

## Quick start

**Requirements:** macOS on Apple Silicon (PyTorch MPS), Python 3.13, about 3 GB free for the models. A CPU fallback
exists (`--device cpu`), but it is about 48× slower.

```bash
# 1. Clone (about 580 MB including the SROIE images; --depth 1 skips the history)
git clone --depth 1 https://github.com/mohit6603/smolvlm-receipt-extraction.git
cd smolvlm-receipt-extraction

# 2. Python environment
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 3. Base model (processor and tokenizer), pinned to the revision used in this project
.venv/bin/hf download HuggingFaceTB/SmolVLM-256M-Instruct --revision 7e3e67edbbed1bf9888184d9df282b700a323964 \
    --local-dir models/SmolVLM-256M-Instruct
(cd models/SmolVLM-256M-Instruct && shasum -a 256 -c ../SmolVLM-256M-Instruct.sha256)

# 4. Fine-tuned weights (1.0 GB, fp32) from the GitHub release
mkdir -p models/ft/full256_rapidocr_2560_5ep/epoch4
gh release download v1.0.0 --repo mohit6603/smolvlm-receipt-extraction \
    --dir models/ft/full256_rapidocr_2560_5ep/epoch4
(cd models/ft/full256_rapidocr_2560_5ep/epoch4 && shasum -a 256 -c SHA256SUMS)
#    (without the GitHub CLI: download the release files from the Releases page into that folder)

# 5. RapidOCR, in its own environment (needed for new photos)
python3.13 -m venv .venv-ocr && .venv-ocr/bin/pip install rapidocr==3.10.0 onnxruntime==1.32.0
```

**Run on your own receipts**

```bash
# OCR: one <name>.txt of row text per image
.venv-ocr/bin/python demo/rapidocr_rows.py --images-dir path/to/receipts --out-dir ocr/my_receipts

# Extraction: writes outputs/my_receipts/<name>.json
.venv/bin/python src/run_model.py --images-dir path/to/receipts --run my_receipts \
    --model models/ft/full256_rapidocr_2560_5ep/epoch4 --longest-edge 2560 --ocr-txt-dir ocr/my_receipts
```

**Reproduce the test score.** The OCR text for all test images is already in `ocr_dataset/`.

```bash
.venv/bin/python src/run_model.py --split test --names-file splits/test360.txt --run my_test \
    --model models/ft/full256_rapidocr_2560_5ep/epoch4 --longest-edge 2560 --ocr-txt-dir ocr_dataset/test
.venv/bin/python src/evaluate.py --split test --names-file splits/test360.txt --run my_test
.venv/bin/python src/bootstrap.py --run my_test
```

**Train the model yourself** (about 5 h on an M5 MacBook Air):

```bash
.venv/bin/python src/make_finetune_data.py --ocr-txt-dir ocr_dataset/train --out finetune_ocr5
PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 .venv/bin/python src/finetune.py \
    --out models/ft/full256_rapidocr_2560_5ep --train finetune_ocr5/train.jsonl --val finetune_ocr5/val.jsonl \
    --method full --train-vision --grad-checkpoint --vision-chunk 8 --lr 2e-5 --epochs 5 --longest-edge 2560
```

The commands for every round, data check and comparison are in
[Reproduce everything](docs/TECHNICAL_REPORT.md#reproduce-everything).

## Repository structure

```
.
├── src/                      training, inference and evaluation code
│   ├── finetune.py           full or LoRA fine-tuning on Apple Silicon (MPS)
│   ├── run_model.py          batch inference: images (+ OCR text) → one JSON per image
│   ├── evaluate.py           scorer: per-field, exact / overall / 95%-similar, line-item F1
│   ├── bootstrap.py          95% bootstrap intervals
│   ├── compare_runs.py       paired comparison of two runs on the same receipts
│   ├── make_finetune_data.py builds the JSONL training sets
│   └── common.py             shared helpers: model loading, prompts, chat format
├── demo/                     model server, web page, RapidOCR row grouping
├── deploy/azure/             Dockerfile and deploy script for the live demo (Azure Container Apps)
├── app/receipt_scanner/      Flutter app (Android / iOS)
├── examples/                 sample receipts with OCR text, model output and ground truth
├── docs/
│   ├── TECHNICAL_REPORT.md   the full experiment log, analysis and limitations
│   └── assets/               figures and screenshots
├── train/, test/             SROIE receipt images and label JSONs (600 / 370)
├── ocr_dataset/              RapidOCR row text for every train and test image (round 5)
├── ocr/mlkit/                Google ML Kit OCR lines with boxes (round 4)
├── splits/                   dev100, fine-tuning, validation and test lists
├── outputs/<run>/            raw and parsed model outputs, timing and run config, for every run
├── results/<run>/            scores for every run: summary, per field, per receipt, errors
├── models/                   checksums, training configs and logs (weights in the release)
├── notes/                    data checks, plans and the scripts that ran each round
└── reference/                scorer and prompts from the earlier Qwen project
```

## Limitations

- **Domain.** Malaysian shop receipts from SROIE, mostly scanned. Phone photos and other countries' receipts were not
  measured.
- **New photos.** The test used OCR text made in advance. For new photos the demo builds the rows with its own
  grouping rule, which rebuilds 521 of the 600 train OCR files exactly. Its effect on accuracy was not measured.
- **Margin.** The 90% target is reached, but the 95% interval (88.77–91.87%) still includes values below it. The
  final model is also the best of five test runs on the same receipts, so its score is slightly optimistic.
- **On-device.** The model has not been exported, quantized or timed on a phone. The app uses the Mac server for
  the model.

See [Known limitations](docs/TECHNICAL_REPORT.md#known-limitations) for the full list.

## Acknowledgements

- [SmolVLM](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) by Hugging Face (Apache-2.0)
- [SROIE](https://rrc.cvc.uab.es/?ch=13): the ICDAR 2019 Robust Reading Challenge on Scanned Receipts OCR and Information Extraction
- [RapidOCR](https://github.com/RapidAI/RapidOCR) with [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) PP-OCRv6 models
- [Google ML Kit](https://developers.google.com/ml-kit/vision/text-recognition/v2) text recognition, in the Flutter app

## License

The code is released under the [MIT License](LICENSE). The receipt images and labels come from the ICDAR 2019 SROIE
dataset and remain under its original terms. The fine-tuned weights are a derivative of SmolVLM-256M-Instruct
(Apache-2.0).
