import 'dart:math';

import 'package:google_mlkit_text_recognition/google_mlkit_text_recognition.dart';

import '../models/receipt.dart';
import 'ocr_line.dart';
import 'receipt_parser.dart';

/// What an extractor returns: the fields, the text it read (for the "raw text" view) and the time taken.
class ExtractionResult {
  const ExtractionResult({required this.receipt, required this.rawText, required this.elapsed});

  final Receipt receipt;
  final String rawText;
  final Duration elapsed;
}

/// Anything that turns a receipt photo into fields. The screens only know this interface,
/// so the on-device OCR parser can later be swapped for a fine-tuned model.
abstract class ReceiptExtractor {
  Future<ExtractionResult> extract(String imagePath);

  void dispose() {}
}

/// On-device OCR (Google ML Kit, Latin script, bundled model) followed by the rule parser.
/// The photo never leaves the phone.
class MlKitExtractor implements ReceiptExtractor {
  final TextRecognizer _recognizer = TextRecognizer(script: TextRecognitionScript.latin);

  @override
  Future<ExtractionResult> extract(String imagePath) async {
    final watch = Stopwatch()..start();
    final recognized = await _recognizer.processImage(InputImage.fromFilePath(imagePath));
    final raw = <(String, List<Point<double>>)>[];
    for (final block in recognized.blocks) {
      for (final line in block.lines) {
        final corners = line.cornerPoints.length == 4
            ? [for (final p in line.cornerPoints) Point<double>(p.x.toDouble(), p.y.toDouble())]
            : [
                Point<double>(line.boundingBox.left, line.boundingBox.top),
                Point<double>(line.boundingBox.right, line.boundingBox.top),
                Point<double>(line.boundingBox.right, line.boundingBox.bottom),
                Point<double>(line.boundingBox.left, line.boundingBox.bottom),
              ];
        raw.add((line.text, corners));
      }
    }
    final tilt = estimateTilt([for (final r in raw) r.$2]);
    final lines = [for (final r in raw) OcrLine.fromCorners(r.$1, r.$2, tilt: tilt)];
    final rows = ReceiptParser.groupRows(lines);
    final receipt = ReceiptParser.parseRows(rows)..imagePath = imagePath;
    watch.stop();
    return ExtractionResult(
      receipt: receipt,
      rawText: rows.map((r) => r.text).join('\n'),
      elapsed: watch.elapsed,
    );
  }

  @override
  void dispose() {
    _recognizer.close();
  }
}
