import 'dart:math';

import 'package:flutter_test/flutter_test.dart';
import 'package:receipt_scanner/services/ocr_line.dart';
import 'package:receipt_scanner/services/receipt_parser.dart';

/// One printed row: its pieces from left to right (columns), and its height (a bigger font for names).
class R {
  const R(this.segments, {this.height = 20});
  final List<String> segments;
  final double height;
}

/// Lays rows out like OCR would return them: one line per piece, columns 40 px apart, rows 10 px apart.
List<OcrLine> layout(List<R> rows) {
  final out = <OcrLine>[];
  var y = 0.0;
  for (final r in rows) {
    var x = 0.0;
    for (final s in r.segments) {
      final w = s.length * 10.0;
      out.add(OcrLine(text: s, left: x, top: y, right: x + w, bottom: y + r.height));
      x += w + 40;
    }
    y += r.height + 10;
  }
  return out.reversed.toList(); // OCR engines do not return lines in reading order
}

void main() {
  group('Indian restaurant bill', () {
    final receipt = ReceiptParser.parse(layout(const [
      R(['BHARATHI REFRESHMENT'], height: 30),
      R(['ADUGODI, BENGALURU 560030']),
      R(['GSTIN: 29AEWPG8134K2ZQ']),
      R(['Bill No: 1234', 'Date: 02/11/2026']),
      R(['Item', 'Qty', 'Rate', 'Amount']),
      R(['Masala Dosa', '1', '60.00', '60.00']),
      R(['Filter Coffee', '2', '20.00', '40.00']),
      R(['Sub Total', '100.00']),
      R(['CGST @2.5%', '2.50']),
      R(['SGST @2.5%', '2.50']),
      R(['Grand Total', '105.00']),
      R(['Thank you, visit again']),
    ]));

    test('header fields', () {
      expect(receipt.company, 'BHARATHI REFRESHMENT');
      expect(receipt.address, 'ADUGODI, BENGALURU 560030');
      expect(receipt.taxNumber, '29AEWPG8134K2ZQ');
      expect(receipt.date, '02/11/2026');
    });

    test('amounts: grand total, CGST + SGST', () {
      expect(receipt.total, '105.00');
      expect(receipt.taxAmount, '5.00');
      expect(receipt.serviceCharge, isNull);
    });

    test('items with quantity, rate and amount', () {
      expect(receipt.lineItems.map((e) => e.toJson()).toList(), [
        {'description': 'Masala Dosa', 'quantity': 1, 'unit_price': '60.00', 'amount': '60.00'},
        {'description': 'Filter Coffee', 'quantity': 2, 'unit_price': '20.00', 'amount': '40.00'},
      ]);
    });

    test('nothing flagged when items + tax add up to the total', () {
      expect(receipt.checks, isEmpty);
    });
  });

  group('Indian bill with service charge and net amount', () {
    final receipt = ReceiptParser.parse(layout(const [
      R(['TAJ CAFE'], height: 30),
      R(['MG ROAD, PUNE 411001']),
      R(['GSTIN 27AAACT2727Q1ZW']),
      R(['Date: 01/11/2026', 'Time: 20:15']),
      R(['Paneer Tikka', '1', '280.00', '280.00']),
      R(['Butter Naan', '3', '40.00', '120.00']),
      R(['Sub Total', '400.00']),
      R(['Service Charge 5%', '20.00']),
      R(['CGST 2.5%', '10.50']),
      R(['SGST 2.5%', '10.50']),
      R(['Net Amount', '441.00']),
    ]));

    test('fields', () {
      expect(receipt.company, 'TAJ CAFE');
      expect(receipt.address, 'MG ROAD, PUNE 411001');
      expect(receipt.taxNumber, '27AAACT2727Q1ZW');
      expect(receipt.date, '01/11/2026');
      expect(receipt.total, '441.00');
      expect(receipt.taxAmount, '21.00');
      expect(receipt.serviceCharge, '20.00');
      expect(receipt.lineItems.length, 2);
      expect(receipt.lineItems[1].quantity, 3);
      expect(receipt.lineItems[1].unitPrice, '40.00');
      expect(receipt.checks, isEmpty);
    });
  });

  group('Malaysian receipt (SROIE style)', () {
    final receipt = ReceiptParser.parse(layout(const [
      R(['MR. D.I.Y. (M) SDN BHD (860671-D)']),
      R(['LOT 1851-A & 1851-B, JALAN KPB 6,']),
      R(['KAWASAN PERINDUSTRIAN BALAKONG,']),
      R(['43300 SERI KEMBANGAN, SELANGOR']),
      R(['(GST ID No : 000306020352)']),
      R(['TAX INVOICE']),
      R(['08-03-17', '13:45']),
      R(['BOOSTER CABLE XH-500A', '29.90', 'SR']),
      R(['MOTH BALLS 150G', '2.10', 'SR']),
      R(['Total Incl. GST:', '32.00']),
      R(['Total GST @6%:', '1.81']),
      R(['CASH', '50.00']),
      R(['CHANGE', '18.00']),
    ]));

    test('fields', () {
      expect(receipt.company, 'MR. D.I.Y. (M) SDN BHD');
      expect(receipt.address,
          'LOT 1851-A & 1851-B, JALAN KPB 6, KAWASAN PERINDUSTRIAN BALAKONG, 43300 SERI KEMBANGAN, SELANGOR');
      expect(receipt.taxNumber, '000306020352');
      expect(receipt.date, '08/03/2017');
      expect(receipt.total, '32.00');
      expect(receipt.taxAmount, '1.81');
      expect(receipt.lineItems.map((e) => e.toJson()).toList(), [
        {'description': 'BOOSTER CABLE XH-500A', 'quantity': 1, 'unit_price': '29.90', 'amount': '29.90'},
        {'description': 'MOTH BALLS 150G', 'quantity': 1, 'unit_price': '2.10', 'amount': '2.10'},
      ]);
      expect(receipt.checks, isEmpty);
    });
  });

  group('small rules', () {
    test('GSTIN: OCR confusions fixed by position, invalid ones rejected', () {
      expect(ReceiptParser.fixGstin('29AEWPG8I34K2ZQ'), '29AEWPG8134K2ZQ');
      expect(ReceiptParser.fixGstin('29AEWPG8134K22Q'), '29AEWPG8134K2ZQ');
      expect(ReceiptParser.fixGstin('29AEWPG8134K2ZQ', strict: true), '29AEWPG8134K2ZQ');
      expect(ReceiptParser.fixGstin('29AEWPG8I34K2ZQ', strict: true), isNull);
      expect(ReceiptParser.fixGstin('99AEWPG8134K2ZQ'), isNull); // no such state code
      expect(ReceiptParser.fixGstin('29AEWPG8134K2Z'), isNull); // 14 characters
    });

    test('dates, day first', () {
      expect(ReceiptParser.dateIn('DATE: 02-NOV-2026'), '02/11/2026');
      expect(ReceiptParser.dateIn('2026-11-01 10:22'), '01/11/2026');
      expect(ReceiptParser.dateIn('29/10/26 18:20'), '29/10/2026');
      expect(ReceiptParser.dateIn('3/13/2026'), '13/03/2026');
      expect(ReceiptParser.dateIn('TOTAL 60.00'), isNull);
    });

    test('money in Indian and Malaysian formats; percentages are not amounts', () {
      expect(ReceiptParser.numbersIn('Rs.1,234.50').map((n) => n.value), [1234.5]);
      expect(ReceiptParser.numbersIn('₹85/-').map((n) => n.value), [85]);
      expect(ReceiptParser.numbersIn('RM 9.00').map((n) => n.value), [9.0]);
      expect(ReceiptParser.numbersIn('CGST 2.5% 2.50').map((n) => n.value), [2.5]);
    });

    test('quantity in front of the name, integer amounts', () {
      final r = ReceiptParser.parse(layout(const [
        R(['RAMA BHAVAN'], height: 30),
        R(['2 Idly', '40']),
        R(['1 Vada', '30']),
        R(['TOTAL', '70']),
      ]));
      expect(r.company, 'RAMA BHAVAN');
      expect(r.total, '70.00');
      expect(r.lineItems.map((e) => e.toJson()).toList(), [
        {'description': 'Idly', 'quantity': 2, 'unit_price': '20.00', 'amount': '40.00'},
        {'description': 'Vada', 'quantity': 1, 'unit_price': '30.00', 'amount': '30.00'},
      ]);
    });

    test('total written on the line below its label', () {
      final r = ReceiptParser.parse(layout(const [
        R(['CORNER STORE'], height: 30),
        R(['Milk 1L', '62.00']),
        R(['GRAND TOTAL']),
        R(['62.00']),
      ]));
      expect(r.total, '62.00');
    });

    test('a wrong total is flagged for checking', () {
      final r = ReceiptParser.parse(layout(const [
        R(['CORNER STORE'], height: 30),
        R(['Milk 1L', '62.00']),
        R(['Bread', '40.00']),
        R(['TOTAL', '150.00']),
      ]));
      expect(r.checks, containsAll(['total', 'line_items']));
    });

    test('nothing read: every field flagged', () {
      final r = ReceiptParser.parse(const []);
      expect(r.checks.length, 8);
    });
  });

  group('OCR noise seen on real Indian bills', () {
    test('amounts split or written with a decimal comma are repaired', () {
      expect(ReceiptRow.normalize('MINL TIFFIN 85.00 1  85, 00'), 'MINL TIFFIN 85.00 1  85.00');
      expect(ReceiptRow.normalize('Extra Crush  1  5,00'), 'Extra Crush  1  5.00');
      expect(ReceiptRow.normalize('CGST 2. 5%  15.0'), 'CGST 2.5%  15.0');
      expect(ReceiptRow.normalize('Rs.1,234.50'), 'Rs.1,234.50');
      expect(ReceiptRow.normalize('12, 3rd Cross'), '12, 3rd Cross');
      expect(ReceiptParser.numbersIn('Grand Total  ¿650.0').map((n) => n.value), [650.0]);
    });

    test('GSTIN check character', () {
      expect(ReceiptParser.gstinChecksumOk('29AASFB1731F2ZE'), isTrue);
      expect(ReceiptParser.gstinChecksumOk('29AEWPG8134K2ZQ'), isTrue);
      expect(ReceiptParser.gstinChecksumOk('29AEMPG8134K2ZO'), isFalse); // W read as M, Q as O
    });

    test('a thermal bill: "GST:" line, "TOTA" without its L, amounts split by OCR', () {
      final r = ReceiptParser.parse(layout(const [
        R(['BHARATHI REFRESHMENT']),
        R(['ADUGODI']),
        R(['BANGALURU']),
        R(['GST:29AEWPG8134K2ZQ']),
        R(['DATE:02/11/2026 10:23N0:000033']),
        R(['NAME  DIS PRICE QTY AMOUNT']),
        R(['RAVA MASALA 60.00 1', '60, 00']),
        R(['TOTA', '60, 00']),
        R(['CASH 60, 0']),
      ]));
      expect(r.company, 'BHARATHI REFRESHMENT');
      expect(r.address, 'ADUGODI, BANGALURU');
      expect(r.taxNumber, '29AEWPG8134K2ZQ');
      expect(r.date, '02/11/2026');
      expect(r.total, '60.00');
      expect(r.lineItems.map((e) => e.toJson()).toList(), [
        {'description': 'RAVA MASALA', 'quantity': 1, 'unit_price': '60.00', 'amount': '60.00'},
      ]);
      expect(r.checks, isEmpty);
    });

    test('a misread GSTIN is kept but flagged', () {
      final r = ReceiptParser.parse(layout(const [
        R(['BHARATHI REFRESHMENT']),
        R(['GST:29AEMPG8134K2ZO']),
        R(['TOTAL', '85.00']),
      ]));
      expect(r.taxNumber, '29AEMPG8134K2ZO');
      expect(r.checks, contains('tax_number'));
    });

    test('item names that wrap onto the next line', () {
      final r = ReceiptParser.parse(layout(const [
        R(['Yuki Brew House & Kitchen']),
        R(['ITEM', 'QTY', 'AMT']),
        R(['Crispy Lotus Thai Chilly B']),
        R(['asil', '1', '395.00']),
        R(['Mixed Mushrooms & Bamboo S']),
        R(['hoot', '1', '425.00']),
        R(['Grand Total:', '820.00']),
      ]));
      expect(r.lineItems.map((e) => e.description).toList(), ['Crispy Lotus Thai Chilly Basil', 'Mixed Mushrooms & Bamboo Shoot']);
      expect(r.total, '820.00');
    });

    test('"Grand Total" with the amount on the payment line below; logo junk is not the name', () {
      final r = ReceiptParser.parse(layout(const [
        R(['inaf']),
        R(['SLAry']),
        R(['Kunafa Story']),
        R(['Koramangala 5th Block, Bangalore']),
        R(['Cold Coffee', '1', '35.00']),
        R(['Grand Total']),
        R(['Paid via Wallet (UPI)', '35.00']),
      ]));
      expect(r.company, 'Kunafa Story');
      expect(r.address, 'Koramangala 5th Block, Bangalore');
      expect(r.total, '35.00');
    });

    test('no TOTAL line: the amount paid is used, and flagged', () {
      final r = ReceiptParser.parse(layout(const [
        R(['CORNER STORE']),
        R(['Milk 1L', '62.00']),
        R(['CASH', '62.00']),
      ]));
      expect(r.total, '62.00');
      expect(r.checks, contains('total'));
    });
  });

  group('tilted photo', () {
    // the Indian bill again, photographed 6 degrees off
    const rows = [
      R(['BHARATHI REFRESHMENT'], height: 30),
      R(['ADUGODI, BENGALURU 560030']),
      R(['Masala Dosa', '1', '60.00', '60.00']),
      R(['Filter Coffee', '2', '20.00', '40.00']),
      R(['Grand Total', '100.00']),
    ];
    final angle = 6 * pi / 180;
    List<Point<double>> rotate(OcrLine l) => [
          for (final p in [
            Point(l.left, l.top),
            Point(l.right, l.top),
            Point(l.right, l.bottom),
            Point(l.left, l.bottom),
          ])
            Point(p.x * cos(angle) - p.y * sin(angle), p.x * sin(angle) + p.y * cos(angle)),
        ];
    final corners = [for (final l in layout(rows)) (l.text, rotate(l))];

    test('the tilt is measured', () {
      expect(estimateTilt([for (final c in corners) c.$2]), closeTo(angle, 1e-9));
    });

    test('rows are straightened before grouping', () {
      final tilt = estimateTilt([for (final c in corners) c.$2]);
      final straight = [for (final c in corners) OcrLine.fromCorners(c.$1, c.$2, tilt: tilt)];
      final crooked = [for (final c in corners) OcrLine.fromCorners(c.$1, c.$2)];
      expect(ReceiptParser.groupRows(straight).length, rows.length);
      expect(ReceiptParser.groupRows(crooked).length, isNot(rows.length));
      final r = ReceiptParser.parse(straight);
      expect(r.total, '100.00');
      expect(r.lineItems.length, 2);
    });
  });
}
