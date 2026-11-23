import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:receipt_scanner/services/extractor.dart';

/// Checks the app's model-server mode (demo/server.py on the Mac) from the iOS simulator:
///
/// `flutter test integration_test/server_extract_test.dart -d SIMULATOR_ID \
///     --dart-define=MODEL_SERVER=http://127.0.0.1:8000 --dart-define=IMAGE=/abs/path/receipt.jpg`
void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();
  const image = String.fromEnvironment('IMAGE');

  testWidgets('photo -> model server -> fields', (tester) async {
    expect(modelServer, isNotEmpty, reason: 'pass --dart-define=MODEL_SERVER=http://127.0.0.1:8000');
    expect(image, isNotEmpty, reason: 'pass --dart-define=IMAGE=/abs/path/receipt.jpg');
    final extractor = defaultExtractor();
    expect(extractor, isA<ServerExtractor>());
    final result = await extractor.extract(image);
    // ignore: avoid_print
    print('SERVERRESULT\t${result.where}\t${result.elapsed.inMilliseconds}\t${jsonEncode(result.receipt.toJson())}');
    expect(result.note, isNull);
    expect(result.receipt.company, isNotNull);
    extractor.dispose();
  }, timeout: const Timeout(Duration(minutes: 5)));
}
