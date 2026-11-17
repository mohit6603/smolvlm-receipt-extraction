import 'dart:io';

import 'package:material_ui/material_ui.dart';

import '../models/receipt.dart';
import '../services/storage.dart';
import '../theme.dart';
import '../widgets/ui.dart';
import 'camera_screen.dart';
import 'review_screen.dart';

/// Saved receipts and the "Scan a receipt" button.
class HomeScreen extends StatefulWidget {
  const HomeScreen({super.key});

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  final ReceiptStore _store = ReceiptStore();
  List<Receipt> _receipts = const [];
  bool _loading = true;

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    final list = await _store.loadAll();
    if (!mounted) return;
    setState(() {
      _receipts = list;
      _loading = false;
    });
  }

  Future<void> _scan() async {
    final saved = await Navigator.of(context).push<bool>(
      MaterialPageRoute(builder: (_) => const CameraScreen()),
    );
    if (saved == true) await _load();
  }

  Future<void> _open(Receipt r) async {
    final changed = await Navigator.of(context).push<bool>(
      MaterialPageRoute(builder: (_) => ReviewScreen(existing: r)),
    );
    if (changed == true) await _load();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: SafeArea(
        child: Column(
          children: [
            Padding(
              padding: const EdgeInsets.fromLTRB(20, 12, 20, 8),
              child: Row(
                children: [
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        const Text('Receipts', style: TextStyle(fontSize: 28, fontWeight: FontWeight.w700, letterSpacing: -0.3)),
                        Text(
                          _loading ? 'Loading…' : '${_receipts.length} saved · read on this phone',
                          style: const TextStyle(fontSize: 13, color: AppColors.muted),
                        ),
                      ],
                    ),
                  ),
                  const Icon(Icons.receipt_long_outlined, color: AppColors.accent, size: 28),
                ],
              ),
            ),
            Expanded(
              child: _loading
                  ? const Center(child: CircularProgressIndicator())
                  : _receipts.isEmpty
                      ? const _EmptyState()
                      : ListView.separated(
                          padding: const EdgeInsets.fromLTRB(16, 8, 16, 16),
                          itemCount: _receipts.length,
                          separatorBuilder: (_, _) => const SizedBox(height: 10),
                          itemBuilder: (_, i) => _ReceiptTile(receipt: _receipts[i], onTap: () => _open(_receipts[i])),
                        ),
            ),
            Padding(
              padding: const EdgeInsets.fromLTRB(16, 8, 16, 12),
              child: FilledButton.icon(
                onPressed: _scan,
                icon: const Icon(Icons.camera_alt_rounded),
                label: const Text('Scan a receipt'),
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _EmptyState extends StatelessWidget {
  const _EmptyState();

  @override
  Widget build(BuildContext context) {
    return Center(
      child: Padding(
        padding: const EdgeInsets.all(32),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Container(
              width: 72,
              height: 72,
              decoration: const BoxDecoration(color: AppColors.accentSoft, shape: BoxShape.circle),
              child: const Icon(Icons.document_scanner_outlined, color: AppColors.accent, size: 34),
            ),
            const SizedBox(height: 16),
            const Text('No receipts yet', style: TextStyle(fontSize: 18, fontWeight: FontWeight.w700)),
            const SizedBox(height: 6),
            const Text(
              'Scan a receipt. The fields are read on the phone and you can correct any of them before saving.',
              textAlign: TextAlign.center,
              style: TextStyle(fontSize: 14, color: AppColors.muted, height: 1.4),
            ),
          ],
        ),
      ),
    );
  }
}

class _ReceiptTile extends StatelessWidget {
  const _ReceiptTile({required this.receipt, required this.onTap});

  final Receipt receipt;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final photo = receipt.imagePath;
    final items = receipt.lineItems.length;
    return InkWell(
      borderRadius: BorderRadius.circular(16),
      onTap: onTap,
      child: SectionCard(
        padding: const EdgeInsets.all(14),
        child: Row(
          children: [
            ClipRRect(
              borderRadius: BorderRadius.circular(8),
              child: SizedBox(
                width: 48,
                height: 60,
                child: photo != null && File(photo).existsSync()
                    ? Image.file(File(photo), fit: BoxFit.cover)
                    : const ColoredBox(color: AppColors.field, child: Icon(Icons.receipt_outlined, color: AppColors.faint)),
              ),
            ),
            const SizedBox(width: 12),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    (receipt.company ?? '').isEmpty ? 'Unknown store' : receipt.company!,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: const TextStyle(fontSize: 16, fontWeight: FontWeight.w700),
                  ),
                  const SizedBox(height: 2),
                  Text(
                    '${receipt.date ?? 'No date'} · $items item${items == 1 ? '' : 's'}',
                    style: const TextStyle(fontSize: 13, color: AppColors.muted),
                  ),
                ],
              ),
            ),
            const SizedBox(width: 8),
            Column(
              crossAxisAlignment: CrossAxisAlignment.end,
              children: [
                Text(
                  receipt.total == null ? '—' : '₹${receipt.total}',
                  style: const TextStyle(fontSize: 16, fontWeight: FontWeight.w700),
                ),
                if (receipt.checks.isNotEmpty) ...[
                  const SizedBox(height: 4),
                  CheckChip(label: '${receipt.checks.length} TO CHECK'),
                ],
              ],
            ),
          ],
        ),
      ),
    );
  }
}
