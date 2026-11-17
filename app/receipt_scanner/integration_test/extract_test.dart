import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:receipt_scanner/services/extractor.dart';

/// Runs the app's real extractor (on-device ML Kit OCR + the rule parser) on receipt photos and prints
/// one line per photo: `RESULT`, the image name and a JSON object, separated by tabs. Meant for the iOS
/// simulator, which can read files on the Mac:
///
/// `flutter test integration_test/extract_test.dart -d SIMULATOR_ID --dart-define=LIST=/abs/path/list.txt`
///
/// where list.txt holds one absolute image path per line.
void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();
  const listPath = String.fromEnvironment('LIST');

  testWidgets('extract fields from receipt photos', (tester) async {
    expect(listPath, isNotEmpty, reason: 'pass --dart-define=LIST=/abs/path/list.txt');
    final paths = File(listPath).readAsLinesSync().map((l) => l.trim()).where((l) => l.isNotEmpty).toList();
    final extractor = MlKitExtractor();
    for (final p in paths) {
      final name = p.split('/').last.replaceAll(RegExp(r'\.[^.]+$'), '');
      try {
        final r = await extractor.extract(p);
        final raw = r.rawText.length > 6000 ? r.rawText.substring(0, 6000) : r.rawText;
        // ignore: avoid_print
        print('RESULT\t$name\t${jsonEncode({
              'fields': r.receipt.toJson(),
              'checks': r.receipt.checks.toList(),
              'ms': r.elapsed.inMilliseconds,
              'raw': raw,
            })}');
      } catch (e) {
        // ignore: avoid_print
        print('RESULT\t$name\t${jsonEncode({'error': e.toString()})}');
      }
    }
    extractor.dispose();
  }, timeout: const Timeout(Duration(minutes: 30)));
}
