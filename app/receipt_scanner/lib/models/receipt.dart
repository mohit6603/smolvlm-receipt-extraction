import 'dart:convert';

/// One line item of a receipt, in the same shape as the project's label files.
class LineItem {
  LineItem({this.description = '', this.quantity, this.unitPrice, this.amount});

  String description;
  num? quantity;
  String? unitPrice;
  String? amount;

  Map<String, dynamic> toJson() => {
        'description': description,
        'quantity': quantity,
        'unit_price': unitPrice,
        'amount': amount,
      };

  factory LineItem.fromJson(Map<String, dynamic> j) => LineItem(
        description: (j['description'] ?? '') as String,
        quantity: j['quantity'] as num?,
        unitPrice: j['unit_price'] as String?,
        amount: j['amount'] as String?,
      );
}

/// The 8 fields of a receipt (same keys as the project's label JSON) plus app bookkeeping.
class Receipt {
  Receipt({
    String? id,
    this.company,
    this.date,
    this.address,
    this.taxNumber,
    List<LineItem>? lineItems,
    this.total,
    this.taxAmount,
    this.serviceCharge,
    Set<String>? checks,
    this.imagePath,
    DateTime? savedAt,
  })  : id = id ?? DateTime.now().millisecondsSinceEpoch.toString(),
        lineItems = lineItems ?? <LineItem>[],
        checks = checks ?? <String>{},
        savedAt = savedAt ?? DateTime.now();

  static const List<String> fieldNames = [
    'company',
    'date',
    'address',
    'tax_number',
    'line_items',
    'total',
    'tax_amount',
    'service_charge',
  ];

  final String id;
  String? company;
  String? date;
  String? address;
  String? taxNumber;
  List<LineItem> lineItems;
  String? total;
  String? taxAmount;
  String? serviceCharge;

  /// Field names the app should ask the user to check (low confidence).
  final Set<String> checks;
  String? imagePath;
  DateTime savedAt;

  /// The 8-key JSON, exactly like a label file.
  Map<String, dynamic> toJson() => {
        'company': company,
        'date': date,
        'address': address,
        'tax_number': taxNumber,
        'line_items': lineItems.map((e) => e.toJson()).toList(),
        'total': total,
        'tax_amount': taxAmount,
        'service_charge': serviceCharge,
      };

  Map<String, dynamic> toStoredJson() => {
        ...toJson(),
        'id': id,
        'checks': checks.toList(),
        'image_path': imagePath,
        'saved_at': savedAt.toIso8601String(),
      };

  factory Receipt.fromStoredJson(Map<String, dynamic> j) => Receipt(
        id: j['id'] as String?,
        company: j['company'] as String?,
        date: j['date'] as String?,
        address: j['address'] as String?,
        taxNumber: j['tax_number'] as String?,
        lineItems: ((j['line_items'] as List?) ?? const [])
            .map((e) => LineItem.fromJson(e as Map<String, dynamic>))
            .toList(),
        total: j['total'] as String?,
        taxAmount: j['tax_amount'] as String?,
        serviceCharge: j['service_charge'] as String?,
        checks: ((j['checks'] as List?) ?? const []).cast<String>().toSet(),
        imagePath: j['image_path'] as String?,
        savedAt: DateTime.tryParse((j['saved_at'] as String?) ?? ''),
      );

  String toPrettyJson() => const JsonEncoder.withIndent('  ').convert(toJson());
}
