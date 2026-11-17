import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:receipt_scanner/models/receipt.dart';
import 'package:receipt_scanner/screens/review_screen.dart';
import 'package:receipt_scanner/services/extractor.dart';
import 'package:receipt_scanner/theme.dart';

void main() {
  ExtractionResult result() {
    final r = Receipt(
      company: 'BHARATHI REFRESHMENT',
      date: '02/11/2026',
      address: 'ADUGODI, BENGALURU',
      taxNumber: '29AEWPG813420',
      lineItems: [LineItem(description: 'Mini Tiffin', quantity: 1, unitPrice: '85.00', amount: '85.00')],
      total: '85.00',
      checks: {'tax_number'},
    );
    return ExtractionResult(receipt: r, rawText: 'BHARATHI REFRESHMENT\nMini Tiffin 85.00', elapsed: const Duration(milliseconds: 420));
  }

  Future<void> pump(WidgetTester tester) async {
    tester.view.physicalSize = const Size(1170, 2532);
    tester.view.devicePixelRatio = 3;
    addTearDown(tester.view.reset);
    await tester.pumpWidget(MaterialApp(theme: buildTheme(), home: ReviewScreen(result: result())));
  }

  testWidgets('every extracted field is shown in an editable box', (tester) async {
    await pump(tester);
    expect(find.widgetWithText(TextField, 'BHARATHI REFRESHMENT'), findsOneWidget);
    expect(find.widgetWithText(TextField, '02/11/2026'), findsOneWidget);
    expect(find.widgetWithText(TextField, 'ADUGODI, BENGALURU'), findsOneWidget);
    expect(find.widgetWithText(TextField, '29AEWPG813420'), findsOneWidget);
    expect(find.widgetWithText(TextField, 'Mini Tiffin'), findsOneWidget);
    expect(find.widgetWithText(TextField, '85.00'), findsWidgets);
    expect(find.text('Matches total'), findsOneWidget);
  });

  testWidgets('a flagged field shows CHECK until the user edits it', (tester) async {
    await pump(tester);
    expect(find.text('CHECK'), findsOneWidget);
    expect(find.text('1 TO CHECK'), findsOneWidget);
    await tester.enterText(find.widgetWithText(TextField, '29AEWPG813420'), '29AEWPG8134K2ZQ');
    await tester.pump();
    expect(find.text('CHECK'), findsNothing);
    expect(find.text('1 TO CHECK'), findsNothing);
  });

  testWidgets('changing an amount updates the total check, and items can be added', (tester) async {
    await pump(tester);
    await tester.enterText(find.widgetWithText(TextField, '85.00').first, '90.00'); // the total
    await tester.pump();
    expect(find.text('Differs from total'), findsOneWidget);
    expect(find.text('ITEMS · 1'), findsOneWidget);
    await tester.tap(find.text('Add'));
    await tester.pump();
    expect(find.text('ITEMS · 2'), findsOneWidget);
  });
}
