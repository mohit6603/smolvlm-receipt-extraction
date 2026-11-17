# Receipt Scanner (Flutter, Android and iOS)

Take a photo of a receipt, and the app shows its fields: store, date, address, GSTIN or tax number, total, tax,
service charge, and the items. Every field is a text box, so a wrong value can be corrected before saving.
Saved receipts are listed on the home screen and can be opened, edited or deleted.

The receipt is read on the phone. Google ML Kit text recognition, with its model bundled in the app, turns the
photo into lines of text. Simple written rules then pick out the fields (`lib/services/receipt_parser.dart`).
Fields the rules are unsure about get an amber **CHECK** chip:
- a total that does not match the items plus tax;
- a GSTIN whose last character (the GST check character) does not match the first 14, which usually means
  one character was misread;
- a field that was not found.

The design is Concept B ("Card Summary") from the UI concepts: soft gray background, white cards, indigo accent.

## Install

**Android.** The file is `build/app/outputs/flutter-apk/app-release.apk` (about 83 MB, Android 7.0 or newer).
Copy it to the phone, open it, and allow "install unknown apps" when Android asks. It is signed with a
development key, which is fine for testing but not for the Play Store.

**iPhone.** Apple only installs apps signed with an Apple ID, so this step needs you:
1. Open `ios/Runner.xcworkspace` in Xcode and connect the iPhone by cable.
2. In Runner › Signing & Capabilities, choose your Apple ID as Team (a free one works for 7 days at a time).
   If Xcode says the bundle ID is taken, change `com.receiptscanner.receiptScanner` to something of your own.
3. Pick the iPhone at the top and press Run. On the phone, trust the developer in Settings › General ›
   VPN & Device Management.

From VS Code or a terminal, `flutter run` does the same once signing is set up.

## How well it works

Measured, not guessed:

| Receipts | How they were checked | Result |
|---|---|---|
| 100 Malaysian receipts (dev100, the project's development set) | the project's scorer (`src/evaluate.py`), same rules as for SmolVLM | **60.29%** overall; date 83%, total 61%, company 56%, address 29%; line-item F1 2.55% |
| 8 Indian bills from the phone (`new_receipts/test_receipt1–8`) | against the OCR text and each bill's own arithmetic: there are no answer files for them | on 6 of 8 the store, date and total are found and the items plus tax add up to the total (some item names have OCR slips such as "1DLY"); GSTIN passes the check character on 4 and is flagged CHECK on 2; a bus ticket and a faded print come out partly |

For comparison, the fine-tuned SmolVLM-500M model from this project scores 90.29% on the same 100 Malaysian
receipts but reads the Indian bills badly (it was trained on Malaysian receipts only). It is also 2 GB and was
never converted for phones. So the app uses ML Kit.

Known weak spots of the rules:
- Line items on Malaysian receipts, where the item name and its numbers sit on separate lines with barcodes.
  F1 is only 2.55%.
- Addresses: OCR sometimes splits a word ("Koramanga la").
- Logo text: when a store name is printed as a logo, OCR cannot read it.
- Tax wording: the app adds up CGST + SGST (+ IGST). On a bill that prints both a tax summary and the tax lines,
  check the tax.

The real fix is labelled Indian receipts. With 200–500 phone photos and their correct fields (same 8-key JSON as
the project's labels), the rules can be measured properly, and a model can be trained and plugged in. The screens
only talk to `ReceiptExtractor` in `lib/services/extractor.dart`, so the rules can be swapped for a model without
touching the UI.

## Privacy

- Photos and saved receipts stay in the app's own storage on the phone.
- The Android app has no internet permission. ML Kit's usage-statistics logging is switched off by removing it.
- On iOS, ML Kit may still send Google anonymous usage statistics; the photo and its text are not sent.

## Files

```
lib/main.dart                     app entry
lib/theme.dart                    Concept B colours and button styles
lib/screens/home_screen.dart      saved receipts + "Scan a receipt"
lib/screens/camera_screen.dart    camera with guide frame, gallery, torch
lib/screens/review_screen.dart    the editable fields (summary card, details card, items card)
lib/services/extractor.dart       ML Kit OCR → parser; straightens tilted photos first
lib/services/receipt_parser.dart  the rules: rows, numbers, GSTIN (+ check character), date, totals, tax, items
lib/services/storage.dart         saving receipts (JSON + photo) on the phone
lib/models/receipt.dart           the 8 fields, same keys as the project's label files
test/                             25 unit and widget tests (flutter test)
integration_test/extract_test.dart  runs the real extractor on photos in the iOS simulator, prints JSON
integration_test/screens_test.dart  walks through the screens in the simulator for screenshots
tool/collect_results.py           turns extract_test output into outputs/<run>/ for the project's scorer
tool/make_icon.py, apply_icon.py  the app icon
tool/add_mlkit_resources.rb       iOS setup ML Kit needs (see below)
```

## Building it yourself

Tested with Flutter 3.50.0 (Homebrew); Flutter 3.47.8 can resolve the packages too. Android needs Java 21
(`flutter config --jdk-dir /opt/homebrew/opt/openjdk@21`).

```bash
flutter test                         # 25 tests
flutter build apk --release          # Android
flutter build ios --simulator        # iOS simulator; for a phone, use Xcode as above
```

Three things that are already done in this project, and must be redone after `flutter create` regenerates the
platform folders:
- **iOS ML Kit model.** ML Kit comes through Swift Package Manager here, which cannot carry its model bundle.
  `ios/Runner/MLKitResources/LatinOCRResources.bundle` is copied into the app, and the Runner target gets the
  linker flags `-ObjC -all_load` (script: `tool/add_mlkit_resources.rb`). Without the bundle the first scan
  crashes with "Invalid model path".
- **Android shrinker rules.** `android/app/proguard-rules.pro` tells R8 that ML Kit's Chinese, Devanagari,
  Japanese and Korean recognisers are intentionally left out.
- **Android permissions.** `RECORD_AUDIO` and `INTERNET` are removed in `android/app/src/main/AndroidManifest.xml`.

If an iOS build asks for a keychain password for github.com, Xcode is offering your saved GitHub login while it
downloads ML Kit's public packages. Deny it, and build with the keychain helper switched off:

```bash
GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=credential.helper GIT_CONFIG_VALUE_0= flutter build ios --simulator
```

To measure the rules on receipts with labels (from the project folder, with the iOS simulator booted):

```bash
ls "$PWD"/train/receipt_images/receipt2*.jpg > /tmp/list.txt     # absolute paths, one per line
(cd app/receipt_scanner && flutter test integration_test/extract_test.dart -d <simulator-id> \
    --dart-define=LIST=/tmp/list.txt > /tmp/run.log)
python3 app/receipt_scanner/tool/collect_results.py /tmp/run.log my_run
.venv/bin/python src/evaluate.py --split train --run my_run --partial
```
