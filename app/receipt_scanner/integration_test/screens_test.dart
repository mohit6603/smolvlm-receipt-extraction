import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:receipt_scanner/main.dart';
import 'package:receipt_scanner/screens/home_screen.dart';
import 'package:receipt_scanner/screens/review_screen.dart';
import 'package:receipt_scanner/services/extractor.dart';

/// Walks through the real screens on the simulator with one receipt photo and prints `SHOT <name>` at each
/// stop, pausing so a screenshot can be taken from the Mac (`xcrun simctl io <device> screenshot`):
///
/// `flutter test integration_test/screens_test.dart -d SIMULATOR_ID --dart-define=IMAGE=/abs/path/receipt.jpg`
void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();
  const image = String.fromEnvironment('IMAGE');

  Future<void> shot(WidgetTester tester, String name) async {
    await tester.pumpAndSettle();
    // ignore: avoid_print
    print('SHOT $name');
    await tester.runAsync(() => Future<void>.delayed(const Duration(seconds: 5)));
  }

  testWidgets('screens', (tester) async {
    runApp(const ReceiptScannerApp());
    await shot(tester, 'home');

    await tester.tap(find.text('Scan a receipt'));
    await shot(tester, 'camera');
    await tester.tap(find.bySemanticsLabel('Close'));
    await tester.pumpAndSettle();

    final result = await tester.runAsync(() => MlKitExtractor().extract(image));
    Navigator.of(tester.element(find.byType(HomeScreen))).push(
      MaterialPageRoute<bool>(builder: (_) => ReviewScreen(result: result!)),
    );
    await shot(tester, 'review_top');
    await tester.drag(find.byType(ListView).last, const Offset(0, -600));
    await shot(tester, 'review_middle');
    await tester.drag(find.byType(ListView).last, const Offset(0, -900));
    await shot(tester, 'review_bottom');

    await tester.scrollUntilVisible(find.text('Save receipt'), 300, scrollable: find.byType(Scrollable).last);
    await tester.tap(find.text('Save receipt'));
    await tester.runAsync(() => Future<void>.delayed(const Duration(seconds: 1)));
    await tester.pumpAndSettle();
    runApp(ReceiptScannerApp(key: UniqueKey()));
    await tester.runAsync(() => Future<void>.delayed(const Duration(seconds: 1)));
    await shot(tester, 'home_saved');
  }, timeout: const Timeout(Duration(minutes: 5)));
}
