# Receipt demo

The fine-tuned SmolVLM-256M runs on this Mac and fills the 8 receipt fields from a photo, as an editable form.
It follows the same steps as the test run (`src/run_model.py --ocr-txt-dir`): OCR row text and the image go into the
model, and the answer is checked and cleaned by the same code. Nothing leaves the Mac, and no label is read.

## Start the model server

```bash
# once: RapidOCR for new photos, in its own environment (the project's .venv stays as it is)
python3.13 -m venv .venv-ocr && .venv-ocr/bin/pip install rapidocr onnxruntime

caffeinate -i -s .venv/bin/python demo/server.py --model models/ft/full256_rapidocr_2560_5ep/epoch4
# wait for "ready: http://127.0.0.1:8000"
```

- `epoch4`: the round-5 model frozen in `FINAL_CONFIG_ROUND5.md` (test: 90.36% overall on 360 receipts).
- A model trained without OCR text (round 2) runs with `--model models/ft/full_vision_2560_5ep/epoch5 --ocr none`.
- `--host 0.0.0.0` also lets a phone on the same Wi-Fi open `http://<this Mac's IP>:8000`, so it can use the phone
  camera. Office Wi-Fi often blocks this; the USB route below avoids it.

## Web page

Open http://127.0.0.1:8000 and either:
- pick one of the 10 test receipts kept aside for manual testing (`splits/test_manual10.txt`). They use their
  OCR text from `ocr_dataset/test/`, exactly as in the test run; or
- **Upload / take photo**. RapidOCR reads it on this Mac first (`demo/rapidocr_rows.py`), about 2–3 s.

The model takes about 2 s per receipt on the Apple GPU. Every field can be edited, and edited fields are outlined.
"Copy JSON" gives the 8-key JSON with the edits.

## Flutter app (`app/receipt_scanner`)

With `MODEL_SERVER` set, the app sends each photo to the server instead of reading it on the phone:

```bash
cd app/receipt_scanner
# iOS simulator on this Mac (no camera: use the gallery; drag receipt images onto the simulator to add them)
~/flutter/bin/flutter run -d SIMULATOR_ID --dart-define=MODEL_SERVER=http://127.0.0.1:8000
# Android phone over USB (USB debugging on): the phone's port 8000 is forwarded to the Mac
adb reverse tcp:8000 tcp:8000
~/flutter/bin/flutter run -d PHONE_ID --dart-define=MODEL_SERVER=http://127.0.0.1:8000
```

Without `MODEL_SERVER` the app works as before: on-device ML Kit OCR and the rule parser.

## Limits

- The OCR rows for new photos are grouped by `demo/rapidocr_rows.py`. That rule rebuilds 521 of the 600 train
  `.txt` files of `ocr_dataset/` exactly; the user's own script is not in this project. RapidOCR on this Mac uses the
  same PP-OCRv6 small models as `ocr_dataset/`, and its text matched closely on the train receipts compared.
- The model was trained and tested on SROIE receipts (Malaysian, mostly scanned). Phone photos and other receipt
  types were not tested and may score lower.
- The model runs on the Mac. Running it on the phone itself is not done yet.
