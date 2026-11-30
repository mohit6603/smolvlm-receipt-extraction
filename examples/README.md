# Examples

Three held-out SROIE **test** receipts, none of them used for training or model selection. Each comes with every file
in the pipeline, so you can compare the model's answer with the ground truth yourself.

| File | What it is |
|---|---|
| `<name>.jpg` | the input receipt image |
| `<name>.ocr.txt` | RapidOCR row text, one receipt row per line (the model's second input) |
| `<name>.output.json` | what the fine-tuned SmolVLM-256M returned (unchanged) |
| `<name>.label.json` | the ground-truth label from the dataset |

| Receipt | Source of the output | Result |
|---|---|---|
| [`receipt594`](receipt594.jpg) | official round-5 test run (`outputs/test_smol_round5_rapidocr/`) | ✅ all 8 fields match the label exactly, including 5 line items |
| [`receipt567`](receipt567.jpg) | the web demo (`demo/server.py`), the same screenshot as in the main README | ✅ all 8 fields match the label exactly, including 4 line items |
| [`receipt71`](receipt71.jpg) | the web demo | ⚠️ 6 of 7 single-value fields right. The address picked up the branch name ("… MALAYSIA **SUNWAY VELOCITY**"), and only 1 of 3 line items was found |

`receipt71` is a typical failure: line items are the model's weakest part (test F1 56.6%), and long addresses sometimes
gain or lose a line. This is why the demo and the mobile app let you edit every field before saving.

Compare an output with its label:

```bash
diff <(python3 -m json.tool --sort-keys examples/receipt71.label.json) \
     <(python3 -m json.tool --sort-keys examples/receipt71.output.json)
```
