import 'dart:convert';
import 'dart:io';
import 'dart:math';

import 'package:google_mlkit_text_recognition/google_mlkit_text_recognition.dart';

import '../models/receipt.dart';
import 'ocr_line.dart';
import 'receipt_parser.dart';

/// Model server for the demo, set at build time: `--dart-define=MODEL_SERVER=http://127.0.0.1:8000`
/// (iOS simulator; on an Android phone over USB, first `adb reverse tcp:8000 tcp:8000`). Empty: on-device only.
const String modelServer = String.fromEnvironment('MODEL_SERVER');

/// The extractor the app uses: the fine-tuned model on the Mac when MODEL_SERVER is set, else on-device OCR + rules.
ReceiptExtractor defaultExtractor() => modelServer.isEmpty ? MlKitExtractor() : ServerExtractor(modelServer);

/// What an extractor returns: the fields, the text it read (for the "raw text" view) and the time taken.
class ExtractionResult {
  const ExtractionResult({
    required this.receipt,
    required this.rawText,
    required this.elapsed,
    this.where = 'on this phone',
    this.note,
  });

  final Receipt receipt;
  final String rawText;
  final Duration elapsed;

  /// Where the reading happened, for the "Read in ... s ..." line.
  final String where;

  /// A message for the user, e.g. when the model's answer was not valid JSON.
  final String? note;
}

/// The project's fine-tuned SmolVLM-256M, run by demo/server.py on the Mac: the photo is sent there, RapidOCR reads
/// it, and the model writes the 8 fields from the OCR text and the image.
class ServerExtractor implements ReceiptExtractor {
  ServerExtractor(this.baseUrl);

  final String baseUrl;
  final HttpClient _client = HttpClient()..connectionTimeout = const Duration(seconds: 10);

  static String? _str(dynamic v) => v?.toString();

  static num? _num(dynamic v) => v is num ? v : (v == null ? null : num.tryParse(v.toString()));

  @override
  Future<ExtractionResult> extract(String imagePath) async {
    final watch = Stopwatch()..start();
    final request = await _client.postUrl(Uri.parse('$baseUrl/api/extract/upload'));
    final bytes = await File(imagePath).readAsBytes();
    request.headers.contentType = ContentType('image', 'jpeg');
    request.contentLength = bytes.length; // a plain Content-Length body, not chunked
    request.add(bytes);
    final response = await request.close().timeout(const Duration(minutes: 3));
    final body = jsonDecode(await response.transform(utf8.decoder).join()) as Map<String, dynamic>;
    if (response.statusCode != 200) {
      throw HttpException('model server: ${body['error'] ?? response.statusCode}');
    }
    final f = body['fields'] as Map<String, dynamic>?;
    final receipt = Receipt(
      company: _str(f?['company']),
      date: _str(f?['date']),
      address: _str(f?['address']),
      taxNumber: _str(f?['tax_number']),
      lineItems: [
        for (final it in (f?['line_items'] as List? ?? const []))
          LineItem(
            description: _str((it as Map)['description']) ?? '',
            quantity: _num(it['quantity']),
            unitPrice: _str(it['unit_price']),
            amount: _str(it['amount']),
          ),
      ],
      total: _str(f?['total']),
      taxAmount: _str(f?['tax_amount']),
      serviceCharge: _str(f?['service_charge']),
    )..imagePath = imagePath;
    watch.stop();
    final valid = body['valid'] == true;
    return ExtractionResult(
      receipt: receipt,
      rawText: 'OCR text (RapidOCR):\n${body['ocr_text'] ?? ''}\n\nModel output:\n${body['raw'] ?? ''}',
      elapsed: watch.elapsed,
      where: 'by SmolVLM-256M on the Mac (OCR ${body['ocr_seconds']} s, model ${body['model_seconds']} s)',
      note: valid ? null : 'The model\'s answer was not valid JSON (${body['error']}). Please fill the fields by hand.',
    );
  }

  @override
  void dispose() {
    _client.close(force: true);
  }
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
