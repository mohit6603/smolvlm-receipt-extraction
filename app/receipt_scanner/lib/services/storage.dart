import 'dart:convert';
import 'dart:io';

import 'package:path_provider/path_provider.dart';

import '../models/receipt.dart';

/// Saved receipts: one JSON file (the 8 fields) and one photo per receipt, in the app's documents folder.
class ReceiptStore {
  Future<Directory> _dir() async {
    final docs = await getApplicationDocumentsDirectory();
    final d = Directory('${docs.path}/receipts');
    if (!await d.exists()) await d.create(recursive: true);
    return d;
  }

  Future<List<Receipt>> loadAll() async {
    final d = await _dir();
    final out = <Receipt>[];
    await for (final f in d.list()) {
      if (f is! File || !f.path.endsWith('.json')) continue;
      try {
        out.add(Receipt.fromStoredJson(jsonDecode(await f.readAsString()) as Map<String, dynamic>));
      } on FormatException {
        // a damaged file is skipped, not shown
      } on TypeError {
        // same for a file with the wrong shape
      }
    }
    out.sort((a, b) => b.savedAt.compareTo(a.savedAt));
    return out;
  }

  Future<void> save(Receipt r) async {
    final d = await _dir();
    final photo = r.imagePath;
    if (photo != null && !photo.startsWith(d.path) && await File(photo).exists()) {
      final copy = await File(photo).copy('${d.path}/${r.id}.jpg');
      r.imagePath = copy.path;
    }
    r.savedAt = DateTime.now();
    await File('${d.path}/${r.id}.json').writeAsString(jsonEncode(r.toStoredJson()));
  }

  Future<void> delete(Receipt r) async {
    final d = await _dir();
    for (final p in ['${d.path}/${r.id}.json', '${d.path}/${r.id}.jpg']) {
      final f = File(p);
      if (await f.exists()) await f.delete();
    }
  }
}
