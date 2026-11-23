import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:google_mlkit_text_recognition/google_mlkit_text_recognition.dart';
import 'package:integration_test/integration_test.dart';

/// OCR export for the OCR + SmolVLM experiments (not part of the app): runs Google ML Kit text recognition
/// (Latin, bundled model) on each photo and prints one line per photo: `OCRLINES`, the image name and a JSON
/// list of `[text, left, top, right, bottom]`, one entry per recognised text line, box in image pixels,
/// in ML Kit's own order. Meant for the iOS simulator, which can read files on the Mac:
///
/// `flutter test integration_test/ocr_lines_test.dart -d SIMULATOR_ID --dart-define=LIST=/abs/path/list.txt`
///
/// list.txt holds one absolute image path per line. src/collect_ocr.py turns the output into `ocr/ENGINE/`.
void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();
  const listPath = String.fromEnvironment('LIST');

  testWidgets('ML Kit lines with boxes', (tester) async {
    expect(listPath, isNotEmpty, reason: 'pass --dart-define=LIST=/abs/path/list.txt');
    final paths = File(listPath).readAsLinesSync().map((l) => l.trim()).where((l) => l.isNotEmpty).toList();
    final recognizer = TextRecognizer(script: TextRecognitionScript.latin);
    for (final p in paths) {
      final name = p.split('/').last.replaceAll(RegExp(r'\.[^.]+$'), '');
      try {
        final result = await recognizer.processImage(InputImage.fromFilePath(p));
        final lines = [
          for (final block in result.blocks)
            for (final line in block.lines)
              [
                line.text,
                line.boundingBox.left.round(),
                line.boundingBox.top.round(),
                line.boundingBox.right.round(),
                line.boundingBox.bottom.round(),
              ],
        ];
        // ignore: avoid_print
        print('OCRLINES\t$name\t${jsonEncode(lines)}');
      } catch (e) {
        // ignore: avoid_print
        print('OCRLINES\t$name\t${jsonEncode({'error': e.toString()})}');
      }
    }
    await recognizer.close();
  }, timeout: const Timeout(Duration(minutes: 60)));
}
