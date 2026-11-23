import 'dart:io';

import 'package:material_ui/material_ui.dart';

import '../models/receipt.dart';
import '../services/extractor.dart';
import '../services/storage.dart';
import '../theme.dart';
import '../widgets/ui.dart';

/// Concept B review: summary card, details card, items card. Every value is a text field.
/// Opened with a fresh [result] after a scan, or with an [existing] saved receipt.
class ReviewScreen extends StatefulWidget {
  const ReviewScreen({super.key, this.result, this.existing}) : assert(result != null || existing != null);

  final ExtractionResult? result;
  final Receipt? existing;

  @override
  State<ReviewScreen> createState() => _ReviewScreenState();
}

class _ReviewScreenState extends State<ReviewScreen> {
  late final Receipt _receipt = widget.existing ?? widget.result!.receipt;
  late final Set<String> _checks = {..._receipt.checks};
  late final TextEditingController _company = TextEditingController(text: _receipt.company ?? '');
  late final TextEditingController _date = TextEditingController(text: _receipt.date ?? '');
  late final TextEditingController _address = TextEditingController(text: _receipt.address ?? '');
  late final TextEditingController _taxNumber = TextEditingController(text: _receipt.taxNumber ?? '');
  late final TextEditingController _total = TextEditingController(text: _receipt.total ?? '');
  late final TextEditingController _tax = TextEditingController(text: _receipt.taxAmount ?? '');
  late final TextEditingController _service = TextEditingController(text: _receipt.serviceCharge ?? '');
  late final List<_ItemFields> _items = _receipt.lineItems.map(_ItemFields.fromItem).toList();
  final ReceiptStore _store = ReceiptStore();
  bool _saving = false;

  @override
  void dispose() {
    for (final c in [_company, _date, _address, _taxNumber, _total, _tax, _service]) {
      c.dispose();
    }
    for (final it in _items) {
      it.dispose();
    }
    super.dispose();
  }

  /// Once the user edits a flagged field, its "check" chip goes away; the total check is redone on every edit.
  void _edited(String field) {
    setState(() => _checks.remove(field));
  }

  static double? _num(String s) => double.tryParse(s.replaceAll(RegExp(r'[^0-9.\-]'), ''));

  static String? _text(TextEditingController c) {
    final s = c.text.trim();
    return s.isEmpty ? null : s;
  }

  static String? _money(TextEditingController c) {
    return _num(c.text)?.toStringAsFixed(2);
  }

  double get _itemsSum => _items.fold(0, (s, it) => s + (_num(it.amount.text) ?? 0));

  bool? get _totalMatches {
    final total = _num(_total.text);
    if (total == null || _items.isEmpty) return null;
    final sum = _itemsSum;
    final tax = _num(_tax.text) ?? 0;
    final svc = _num(_service.text) ?? 0;
    return [sum, sum + tax, sum + tax + svc, sum + svc].any((x) => (x - total).abs() <= 1.0);
  }

  Future<void> _save() async {
    if (_saving) return;
    setState(() => _saving = true);
    _receipt
      ..company = _text(_company)
      ..date = _text(_date)
      ..address = _text(_address)
      ..taxNumber = _text(_taxNumber)
      ..total = _money(_total)
      ..taxAmount = _money(_tax)
      ..serviceCharge = _money(_service)
      ..lineItems = _items.map((f) => f.toItem()).where((it) => it.description.isNotEmpty || it.amount != null).toList();
    _receipt.checks
      ..clear()
      ..addAll(_checks);
    await _store.save(_receipt);
    if (!mounted) return;
    Navigator.of(context).pop(true);
  }

  Future<void> _delete() async {
    final yes = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('Delete this receipt?'),
        content: const Text('The saved fields and the photo will be removed from this phone.'),
        actions: [
          TextButton(onPressed: () => Navigator.of(ctx).pop(false), child: const Text('Cancel')),
          TextButton(onPressed: () => Navigator.of(ctx).pop(true), child: const Text('Delete')),
        ],
      ),
    );
    if (yes != true) return;
    await _store.delete(_receipt);
    if (!mounted) return;
    Navigator.of(context).pop(true);
  }

  void _showPhoto() {
    final p = _receipt.imagePath;
    if (p == null || !File(p).existsSync()) return;
    Navigator.of(context).push(
      MaterialPageRoute<void>(
        fullscreenDialog: true,
        builder: (_) => Scaffold(
          backgroundColor: Colors.black,
          appBar: AppBar(backgroundColor: Colors.black, foregroundColor: Colors.white, title: const Text('Receipt photo')),
          body: Center(child: InteractiveViewer(maxScale: 8, child: Image.file(File(p)))),
        ),
      ),
    );
  }

  void _showRawText() {
    final raw = widget.result?.rawText ?? '';
    showModalBottomSheet<void>(
      context: context,
      showDragHandle: true,
      isScrollControlled: true,
      builder: (_) => DraggableScrollableSheet(
        expand: false,
        initialChildSize: 0.6,
        builder: (_, controller) => SingleChildScrollView(
          controller: controller,
          padding: const EdgeInsets.fromLTRB(20, 0, 20, 32),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              const Text('Text read from the photo', style: TextStyle(fontSize: 16, fontWeight: FontWeight.w700)),
              const SizedBox(height: 4),
              Text(
                'Read in ${(widget.result!.elapsed.inMilliseconds / 1000).toStringAsFixed(1)} s ${widget.result!.where}.',
                style: const TextStyle(fontSize: 12, color: AppColors.muted),
              ),
              const SizedBox(height: 12),
              Text(raw.isEmpty ? '(nothing recognised)' : raw, style: const TextStyle(fontFamily: 'Menlo', fontSize: 12, height: 1.4)),
            ],
          ),
        ),
      ),
    );
  }

  void _addItem() => setState(() => _items.add(_ItemFields.empty()));

  void _removeItem(_ItemFields f) {
    setState(() {
      _items.remove(f);
      f.dispose();
    });
  }

  @override
  Widget build(BuildContext context) {
    final photo = _receipt.imagePath;
    final matches = _totalMatches;
    final isNew = widget.existing == null;
    return Scaffold(
      body: SafeArea(
        child: Column(
          children: [
            Padding(
              padding: const EdgeInsets.fromLTRB(4, 4, 16, 6),
              child: Row(
                children: [
                  IconButton(
                    tooltip: 'Back',
                    icon: const Icon(Icons.arrow_back_ios_new_rounded, size: 20),
                    onPressed: () => Navigator.of(context).pop(false),
                  ),
                  Expanded(child: Text(isNew ? 'Review' : 'Receipt', style: const TextStyle(fontSize: 18, fontWeight: FontWeight.w700))),
                  if (_checks.isNotEmpty) CheckChip(label: '${_checks.length} TO CHECK'),
                ],
              ),
            ),
            Expanded(
              child: ListView(
                padding: const EdgeInsets.fromLTRB(16, 0, 16, 24),
                children: [
                  SectionCard(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Row(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            GestureDetector(
                              onTap: _showPhoto,
                              child: ClipRRect(
                                borderRadius: BorderRadius.circular(8),
                                child: SizedBox(
                                  width: 56,
                                  height: 72,
                                  child: photo != null && File(photo).existsSync()
                                      ? Image.file(File(photo), fit: BoxFit.cover)
                                      : const ColoredBox(color: AppColors.field, child: Icon(Icons.receipt_outlined, color: AppColors.faint)),
                                ),
                              ),
                            ),
                            const SizedBox(width: 12),
                            Expanded(
                              child: Column(
                                crossAxisAlignment: CrossAxisAlignment.start,
                                children: [
                                  Row(
                                    children: [
                                      const FieldLabel('Store'),
                                      const Spacer(),
                                      if (_checks.contains('company')) const CheckChip(),
                                    ],
                                  ),
                                  TextField(
                                    controller: _company,
                                    minLines: 1,
                                    maxLines: 2,
                                    textInputAction: TextInputAction.done,
                                    onChanged: (_) => _edited('company'),
                                    style: const TextStyle(fontSize: 18, fontWeight: FontWeight.w700),
                                    decoration: const InputDecoration(hintText: 'Store name'),
                                  ),
                                  const SizedBox(height: 6),
                                  Row(
                                    children: [
                                      const FieldLabel('Date'),
                                      const SizedBox(width: 8),
                                      Expanded(
                                        child: TextField(
                                          controller: _date,
                                          onChanged: (_) => _edited('date'),
                                          style: const TextStyle(fontSize: 14),
                                          decoration: const InputDecoration(hintText: 'dd/mm/yyyy'),
                                        ),
                                      ),
                                      if (_checks.contains('date')) const CheckChip(),
                                    ],
                                  ),
                                ],
                              ),
                            ),
                            IconButton(
                              tooltip: 'View receipt photo',
                              onPressed: _showPhoto,
                              icon: const Icon(Icons.zoom_in_rounded, color: AppColors.text),
                            ),
                          ],
                        ),
                        const Padding(padding: EdgeInsets.symmetric(vertical: 10), child: Divider(height: 1, color: AppColors.border)),
                        Row(
                          crossAxisAlignment: CrossAxisAlignment.end,
                          children: [
                            Expanded(
                              child: Column(
                                crossAxisAlignment: CrossAxisAlignment.start,
                                children: [
                                  const FieldLabel('Total'),
                                  Row(
                                    crossAxisAlignment: CrossAxisAlignment.baseline,
                                    textBaseline: TextBaseline.alphabetic,
                                    children: [
                                      const Text('₹', style: TextStyle(fontSize: 20, fontWeight: FontWeight.w600, color: AppColors.muted)),
                                      const SizedBox(width: 4),
                                      Expanded(
                                        child: TextField(
                                          controller: _total,
                                          onChanged: (_) => _edited('total'),
                                          keyboardType: const TextInputType.numberWithOptions(decimal: true),
                                          style: const TextStyle(fontSize: 32, fontWeight: FontWeight.w700, letterSpacing: -0.5),
                                          decoration: const InputDecoration(hintText: '0.00'),
                                        ),
                                      ),
                                    ],
                                  ),
                                ],
                              ),
                            ),
                            if (_checks.contains('total')) const CheckChip(),
                          ],
                        ),
                      ],
                    ),
                  ),
                  const SizedBox(height: 12),
                  SectionCard(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        const SectionTitle('Details'),
                        const SizedBox(height: 14),
                        EditableField(
                          label: 'Address',
                          controller: _address,
                          maxLines: 2,
                          needsCheck: _checks.contains('address'),
                          hint: 'Street, area, city',
                          onChanged: (_) => _edited('address'),
                        ),
                        const SizedBox(height: 14),
                        EditableField(
                          label: 'GSTIN / tax number',
                          controller: _taxNumber,
                          needsCheck: _checks.contains('tax_number'),
                          hint: '15 characters on Indian bills',
                          helper: _checks.contains('tax_number') ? 'Compare with the receipt, then edit.' : null,
                          onChanged: (_) => _edited('tax_number'),
                        ),
                        const SizedBox(height: 14),
                        Row(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Expanded(
                              child: EditableField(
                                label: 'Tax',
                                controller: _tax,
                                prefix: '₹ ',
                                hint: '0.00',
                                needsCheck: _checks.contains('tax_amount'),
                                keyboardType: const TextInputType.numberWithOptions(decimal: true),
                                onChanged: (_) => _edited('tax_amount'),
                              ),
                            ),
                            const SizedBox(width: 12),
                            Expanded(
                              child: EditableField(
                                label: 'Service charge',
                                controller: _service,
                                prefix: '₹ ',
                                hint: 'None',
                                needsCheck: _checks.contains('service_charge'),
                                keyboardType: const TextInputType.numberWithOptions(decimal: true),
                                onChanged: (_) => _edited('service_charge'),
                              ),
                            ),
                          ],
                        ),
                      ],
                    ),
                  ),
                  const SizedBox(height: 12),
                  SectionCard(
                    padding: const EdgeInsets.fromLTRB(18, 14, 18, 14),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Row(
                          children: [
                            SectionTitle('Items · ${_items.length}'),
                            const SizedBox(width: 8),
                            if (_checks.contains('line_items')) const CheckChip(),
                            const Spacer(),
                            TextButton.icon(
                              onPressed: _addItem,
                              style: TextButton.styleFrom(minimumSize: const Size(0, 32), padding: const EdgeInsets.symmetric(horizontal: 10)),
                              icon: const Icon(Icons.add_rounded, size: 18),
                              label: const Text('Add'),
                            ),
                          ],
                        ),
                        if (_items.isEmpty)
                          const Padding(
                            padding: EdgeInsets.symmetric(vertical: 12),
                            child: Text('No items were read. Add them here if you need them.', style: TextStyle(fontSize: 13, color: AppColors.muted)),
                          ),
                        for (final it in _items)
                          _ItemEditor(
                            fields: it,
                            onChanged: () {
                              _edited('line_items');
                              setState(() {});
                            },
                            onRemove: () => _removeItem(it),
                          ),
                        const Divider(height: 20, color: AppColors.divider),
                        Row(
                          children: [
                            Expanded(
                              child: Text(
                                'Items ${_itemsSum.toStringAsFixed(2)}'
                                '${(_num(_tax.text) ?? 0) > 0 ? ' + tax ${_num(_tax.text)!.toStringAsFixed(2)}' : ''}'
                                '${(_num(_service.text) ?? 0) > 0 ? ' + service ${_num(_service.text)!.toStringAsFixed(2)}' : ''}',
                                style: const TextStyle(fontSize: 13, color: AppColors.muted),
                              ),
                            ),
                            if (matches != null) StatusChip(label: matches ? 'Matches total' : 'Differs from total', ok: matches),
                          ],
                        ),
                      ],
                    ),
                  ),
                  if (widget.result != null) ...[
                    const SizedBox(height: 12),
                    TextButton.icon(
                      onPressed: _showRawText,
                      icon: const Icon(Icons.text_snippet_outlined, size: 18),
                      label: const Text('See the text read from the photo'),
                    ),
                  ],
                  const SizedBox(height: 8),
                  FilledButton.icon(
                    onPressed: _saving ? null : _save,
                    icon: const Icon(Icons.check_rounded),
                    label: Text(isNew ? 'Save receipt' : 'Save changes'),
                  ),
                  const SizedBox(height: 4),
                  if (isNew)
                    TextButton(onPressed: () => Navigator.of(context).pop(false), child: const Text('Retake photo'))
                  else
                    TextButton(
                      onPressed: _delete,
                      style: TextButton.styleFrom(foregroundColor: const Color(0xFFB91C1C)),
                      child: const Text('Delete receipt'),
                    ),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }
}

/// Text controllers for one line item.
class _ItemFields {
  _ItemFields(this.description, this.quantity, this.unitPrice, this.amount);

  factory _ItemFields.fromItem(LineItem it) => _ItemFields(
        TextEditingController(text: it.description),
        TextEditingController(text: it.quantity?.toString() ?? '1'),
        TextEditingController(text: it.unitPrice ?? ''),
        TextEditingController(text: it.amount ?? ''),
      );

  factory _ItemFields.empty() => _ItemFields(
        TextEditingController(),
        TextEditingController(text: '1'),
        TextEditingController(),
        TextEditingController(),
      );

  final TextEditingController description;
  final TextEditingController quantity;
  final TextEditingController unitPrice;
  final TextEditingController amount;

  LineItem toItem() {
    final q = double.tryParse(quantity.text.trim());
    final u = _ReviewScreenState._num(unitPrice.text);
    final a = _ReviewScreenState._num(amount.text);
    return LineItem(
      description: description.text.trim(),
      quantity: q == null ? null : (q == q.roundToDouble() ? q.toInt() : q),
      unitPrice: u?.toStringAsFixed(2),
      amount: a?.toStringAsFixed(2),
    );
  }

  void dispose() {
    for (final c in [description, quantity, unitPrice, amount]) {
      c.dispose();
    }
  }
}

class _ItemEditor extends StatelessWidget {
  const _ItemEditor({required this.fields, required this.onChanged, required this.onRemove});

  final _ItemFields fields;
  final VoidCallback onChanged;
  final VoidCallback onRemove;

  @override
  Widget build(BuildContext context) {
    const small = TextStyle(fontSize: 13, color: AppColors.text);
    const dashed = InputDecoration(contentPadding: EdgeInsets.symmetric(vertical: 6));
    return Container(
      padding: const EdgeInsets.symmetric(vertical: 8),
      decoration: const BoxDecoration(border: Border(top: BorderSide(color: AppColors.divider))),
      child: Column(
        children: [
          Row(
            children: [
              Expanded(
                child: TextField(
                  controller: fields.description,
                  minLines: 1,
                  maxLines: 2,
                  textInputAction: TextInputAction.done,
                  onChanged: (_) => onChanged(),
                  style: const TextStyle(fontSize: 15, fontWeight: FontWeight.w500),
                  decoration: dashed.copyWith(hintText: 'Item name'),
                ),
              ),
              const SizedBox(width: 12),
              SizedBox(
                width: 92,
                child: TextField(
                  controller: fields.amount,
                  onChanged: (_) => onChanged(),
                  textAlign: TextAlign.right,
                  keyboardType: const TextInputType.numberWithOptions(decimal: true),
                  style: const TextStyle(fontSize: 15, fontWeight: FontWeight.w600),
                  decoration: dashed.copyWith(hintText: '0.00'),
                ),
              ),
            ],
          ),
          Row(
            children: [
              SizedBox(
                width: 76,
                child: TextField(
                  controller: fields.quantity,
                  onChanged: (_) => onChanged(),
                  keyboardType: const TextInputType.numberWithOptions(decimal: true),
                  style: small,
                  decoration: dashed.copyWith(prefixText: 'Qty ', prefixStyle: const TextStyle(fontSize: 13, color: AppColors.muted)),
                ),
              ),
              const Padding(padding: EdgeInsets.symmetric(horizontal: 6), child: Text('×', style: TextStyle(color: AppColors.muted))),
              SizedBox(
                width: 100,
                child: TextField(
                  controller: fields.unitPrice,
                  onChanged: (_) => onChanged(),
                  keyboardType: const TextInputType.numberWithOptions(decimal: true),
                  style: small,
                  decoration: dashed.copyWith(hintText: 'unit price'),
                ),
              ),
              const Spacer(),
              IconButton(
                tooltip: 'Remove item',
                visualDensity: VisualDensity.compact,
                onPressed: onRemove,
                icon: const Icon(Icons.delete_outline_rounded, size: 20, color: AppColors.faint),
              ),
            ],
          ),
        ],
      ),
    );
  }
}
