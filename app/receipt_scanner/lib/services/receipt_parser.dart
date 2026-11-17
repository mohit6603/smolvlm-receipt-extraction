import 'dart:math';

import '../models/receipt.dart';
import 'ocr_line.dart';

/// One physical row of the receipt: the OCR lines that share a baseline, left to right.
class ReceiptRow {
  ReceiptRow(List<OcrLine> lines)
      : lines = List.unmodifiable(lines),
        text = normalize(lines.map((l) => l.text.trim()).where((t) => t.isNotEmpty).join('  ')),
        top = lines.map((l) => l.top).reduce(min),
        bottom = lines.map((l) => l.bottom).reduce(max);

  /// Repairs how OCR splits amounts: "85, 00" → "85.00", "2. 5%" → "2.5%", "5,00" (decimal comma) → "5.00".
  /// Thousands separators ("1,234.50") are left alone.
  static String normalize(String s) => s
      .replaceAllMapped(RegExp(r'(\d)\s*[.,]\s+(\d{2})(?!\w)'), (m) => '${m[1]}.${m[2]}')
      .replaceAllMapped(RegExp(r'(\d)\.\s+(\d)%'), (m) => '${m[1]}.${m[2]}%')
      .replaceAllMapped(RegExp(r'(?<![\d,.])(\d{1,3}),(\d{2})(?![\w,])'), (m) => '${m[1]}.${m[2]}');

  final List<OcrLine> lines;
  final String text;
  final double top;
  final double bottom;

  double get height => bottom - top;
  late final String upper = text.toUpperCase();
}

/// A number found in a row and the whitespace-token it came from.
class ParsedNumber {
  const ParsedNumber(this.value, this.tokenIndex, this.raw);

  final double value;
  final int tokenIndex;
  final String raw;

  bool get isIntegerLike => value == value.roundToDouble() && !raw.contains('.');
}

/// Turns OCR lines into the 8 receipt fields with rules (keywords, patterns, layout).
///
/// Every rule is deliberately simple and written down here; when the parser is wrong, the user
/// corrects the field in the app. Fields the rules are unsure about are listed in `Receipt.checks`.
class ReceiptParser {
  ReceiptParser._();

  // ---------------------------------------------------------------- rows

  /// Groups lines into rows: lines whose vertical centres are within half a line height.
  static List<ReceiptRow> groupRows(List<OcrLine> lines) {
    final sorted = [...lines]..sort((a, b) => a.centerY.compareTo(b.centerY));
    final groups = <List<OcrLine>>[];
    for (final line in sorted) {
      if (groups.isNotEmpty) {
        final g = groups.last;
        final cy = g.map((e) => e.centerY).reduce((a, b) => a + b) / g.length;
        final h = g.map((e) => e.height).reduce(max);
        if ((line.centerY - cy).abs() < 0.5 * max(h, line.height)) {
          g.add(line);
          continue;
        }
      }
      groups.add([line]);
    }
    return groups
        .map((g) => ReceiptRow(g..sort((a, b) => a.left.compareTo(b.left))))
        .where((r) => r.text.isNotEmpty)
        .toList();
  }

  // ---------------------------------------------------------------- numbers

  static final RegExp _numRe = RegExp(
    r'^(?:RS\.?|INR|₹|RM|\$)?(-?\d[\d,]*(?:\.\d+)?)(?:/-)?$',
    caseSensitive: false,
  );

  static List<String> tokens(String text) => text.trim().split(RegExp(r'\s+')).where((t) => t.isNotEmpty).toList();

  /// Strips brackets, colons and stray symbols around a token ("(85.00)", "¿650.0", "3660.00|").
  static String _clean(String token) =>
      token.replaceAll(RegExp(r'^[^\w\-₹$]+'), '').replaceAll(RegExp(r'[\)\],:;|]+$'), '');

  /// All money-like numbers in a row ("Rs.1,234.50", "₹85/-", "60"); percentages such as "5%" are not numbers.
  static List<ParsedNumber> numbersIn(String text) {
    final toks = tokens(text);
    final out = <ParsedNumber>[];
    for (var i = 0; i < toks.length; i++) {
      final t = _clean(toks[i]);
      if (t.isEmpty) continue;
      final m = _numRe.firstMatch(t);
      if (m == null) continue;
      final v = double.tryParse(m.group(1)!.replaceAll(',', ''));
      if (v == null) continue;
      out.add(ParsedNumber(v, i, t));
    }
    return out;
  }

  static bool _hasDecimalAmount(String text) => numbersIn(text).any((n) => n.raw.contains('.'));

  static String money(double v) => v.toStringAsFixed(2);

  // ---------------------------------------------------------------- row kinds

  static final RegExp _metaRe = RegExp(
    r'(TAX\s*INVOICE|INVOICE|BILL\s*(NO|#|:)|RECEIPT\s*(NO|#|:)|CASH\s*MEMO|CASH\s*BILL|'
    r'\bDATE\b|\bTIME\b|\bTABLE\b|CASHIER|ORDER\s*(NO|#|:|ID)|TOKEN|\bKOT\b|GSTI\w*|GST\s*(NO|ID|IN|REG|#|:|-)|\bGS[I1T]\s*N[O0]|'
    r'\bTEL\b|\bPH\b|PHONE|\bMOB|CONTACT|E-?MAIL|[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}|WWW\.|HTTP|\.COM\b|THANK|WELCOME|'
    r'CUSTOMER|SERVED\s*BY|WAITER|STAFF|TERMINAL|\bPOS\b|COUNTER|STEWARD|CAPT|\bPAX\b|COVERS|'
    r'DINE\s*IN|TAKE\s*AWAY|TAKEAWAY|DELIVERY|FSSAI|LIC\s*NO|\bCIN\b|\bPAN\b|TIN\s*NO|VAT\s*(NO|REG))',
  );

  static final RegExp _addressRe = RegExp(
    r'(\bROAD\b|\bRD\b|STREET|\bST\b|NAGAR|LAYOUT|\bBLOCK\b|FLOOR|\bFLR\b|\bLOT\b|JALAN|\bJLN\b|TAMAN|'
    r'SECTOR|PHASE|COLONY|CROSS|\bMAIN\b|\bLANE\b|\bMARG\b|CHOWK|BAZAR|MARKET|PLAZA|\bMALL\b|'
    r'COMPLEX|TOWER|BUILDING|\bBLDG\b|\bOPP\b|\bNEAR\b|BEHIND|PINCODE|\bPIN\b|\bNO\.?\s*\d|#\s*\d|'
    r'(?<!\d)\d{5,6}(?!\d)|BENGALURU|BANGALORE|MUMBAI|DELHI|PUNE|CHENNAI|HYDERABAD|KOLKATA|'
    r'KUALA LUMPUR|SELANGOR|JOHOR|PENANG)',
  );

  static final RegExp _totalsRe = RegExp(
    r'(\bTOTAL\b|\bTOTA\b|SUB\s*-?\s*TOTAL|\bNET\b|\bGRAND\b|\bGST\b|\bCGST\b|\bSGST\b|\bIGST\b|\bUTGST\b|'
    r'\bVAT\b|\bSST\b|\bTAX\b|DISCOUNT|\bDISC\b|ROUND|\bCASH\b|CHANGE|TENDER|\bPAID\b|BALANCE|'
    r'PAYMENT|\bCARD\b|\bUPI\b|PAYABLE|AMOUNT\s*DUE|ITEMS\s*:|QTY\s*:|NO\.?\s*OF\s*ITEMS|'
    r'SERVICE\s*CH|SVC|\bTIPS?\b|RECEIVED|SAVINGS|ITEM\(S\)|QTY\(S\))',
  );

  static final RegExp _headerWordRe = RegExp(
    r'(\bITEMS?\b|DESCRIPTION|\bDESC\b|PARTICULARS|\bQTY\b|QUANTITY|\bRATE\b|\bPRICE\b|'
    r'\bAMOUNT\b|\bAMT\b|\bUNIT\b|\bMRP\b|\bHSN\b|\bSR\.?\s*NO|\bS\.?\s*NO\b|\bNAME\b|\bVALUE\b)',
  );

  /// Words that mark the name of a business ("SDN BHD", "PVT LTD", "RESTAURANT", ...).
  static final RegExp _companyWordRe = RegExp(
    r'(SDN\.?\s*BHD|\bBHD\b|\bS/B\b|PVT\.?\s*LTD|PRIVATE\s*LIMITED|\bLTD\b|\bLLP\b|\bINC\b|ENTERPRISES?|'
    r'TRADING|TRADERS|RESTAURANTS?|\bCAFE\b|CAFÉ|HOTEL|STORES?\b|\bMART\b|SUPERMARKET|BAKERY|BAKERS|SWEETS|'
    r'KITCHEN|BISTRO|DHABA|BHAVAN|REFRESHMENTS?|PHARMACY|MEDICALS?|HARDWARE|STATIONERY)',
  );

  /// A company registration number on its own row: "(860671-D)", "CO. REG NO: 12345-X".
  static final RegExp _regNoRe = RegExp(
    r'(^\(?\s*\d{4,}[\-\s]?[A-Z]?\s*\)?$|C[O0]\.?\s*-?\s*REG|COMPANY\s*(REG|NO)|ROC\s*NO|REG\.?\s*NO)',
  );

  static bool _hasPhone(String u) => tokens(u).any((t) =>
      RegExp(r'\d').allMatches(t.replaceAll(RegExp(r'[\-()+]'), '')).length >= 10 && !RegExp(r'[A-Z]').hasMatch(t));

  static bool isMetaRow(String u) => _metaRe.hasMatch(u) || _hasPhone(u);
  static bool looksLikeAddress(String u) => _addressRe.hasMatch(u);
  static bool isTotalsRow(String u) => _totalsRe.hasMatch(u) && !isMetaRow(u);

  static bool isHeaderRow(String u) =>
      _headerWordRe.allMatches(u).length >= 2 && numbersIn(u).where((n) => n.value >= 10).isEmpty;

  /// Rows that come before the items: shop details, bill number, date, column headers.
  static bool isPreambleRow(String u) =>
      isMetaRow(u) || dateIn(u) != null || isHeaderRow(u) || _regNoRe.hasMatch(u) ||
      (looksLikeAddress(u) && !_hasDecimalAmount(u));

  // ---------------------------------------------------------------- date

  static final RegExp _dmy = RegExp(r'(?<!\d)(\d{1,2})[\/\-.](\d{1,2})[\/\-.](\d{4}|\d{2})(?!\d)');
  static final RegExp _ymd = RegExp(r'(?<!\d)(\d{4})[\/\-.](\d{1,2})[\/\-.](\d{1,2})(?!\d)');
  static final RegExp _dMonY = RegExp(
    r'(?<![A-Z\d])(\d{1,2})[\s\-\/.]*(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*[\s\-\/.,]*(\d{4}|\d{2})(?!\d)',
  );
  static const List<String> _months = ['JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN', 'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC'];

  static String? _fmtDate(int d, int m, int y) {
    if (y < 100) y += 2000;
    if (d < 1 || d > 31 || m < 1 || m > 12 || y < 2000 || y > 2100) return null;
    return '${d.toString().padLeft(2, '0')}/${m.toString().padLeft(2, '0')}/$y';
  }

  /// The date written on the row, as dd/mm/yyyy (day first), or null.
  static String? dateIn(String u) {
    final b = _ymd.firstMatch(u);
    if (b != null) {
      final s = _fmtDate(int.parse(b.group(3)!), int.parse(b.group(2)!), int.parse(b.group(1)!));
      if (s != null) return s;
    }
    final a = _dmy.firstMatch(u);
    if (a != null) {
      var d = int.parse(a.group(1)!);
      var m = int.parse(a.group(2)!);
      if (d <= 12 && m > 12) {
        final t = d;
        d = m;
        m = t;
      }
      final s = _fmtDate(d, m, int.parse(a.group(3)!));
      if (s != null) return s;
    }
    final c = _dMonY.firstMatch(u);
    if (c != null) {
      final s = _fmtDate(int.parse(c.group(1)!), _months.indexOf(c.group(2)!) + 1, int.parse(c.group(3)!));
      if (s != null) return s;
    }
    return null;
  }

  static String? findDate(List<ReceiptRow> rows) {
    for (final r in rows) {
      if (r.upper.contains('DATE')) {
        final d = dateIn(r.upper);
        if (d != null) return d;
      }
    }
    for (final r in rows) {
      final d = dateIn(r.upper);
      if (d != null) return d;
    }
    return null;
  }

  // ---------------------------------------------------------------- tax number

  static final RegExp _gstinRe = RegExp(r'^\d{2}[A-Z]{5}\d{4}[A-Z][0-9A-Z]Z[0-9A-Z]$');
  static const Map<String, String> _toDigit = {'O': '0', 'Q': '0', 'D': '0', 'I': '1', 'L': '1', 'Z': '2', 'S': '5', 'G': '6', 'B': '8'};
  static const Map<String, String> _toLetter = {'0': 'O', '1': 'I', '2': 'Z', '5': 'S', '6': 'G', '8': 'B'};

  static bool _validGstin(String s) {
    if (!_gstinRe.hasMatch(s)) return false;
    final state = int.parse(s.substring(0, 2));
    return state >= 1 && state <= 38;
  }

  static const String _base36 = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ';

  /// True when the 15th character of a GSTIN is the check character of the first 14 (GSTN's mod-36 rule),
  /// so a GSTIN that passes was most likely read without a mistake.
  static bool gstinChecksumOk(String g) {
    if (g.length != 15) return false;
    var sum = 0;
    for (var i = 0; i < 14; i++) {
      final v = _base36.indexOf(g[i]);
      if (v < 0) return false;
      final p = v * (i.isEven ? 1 : 2);
      sum += p ~/ 36 + p % 36;
    }
    return g[14] == _base36[(36 - sum % 36) % 36];
  }

  /// A valid 15-character Indian GSTIN from [raw], or null. Unless [strict], the usual OCR confusions
  /// are fixed by position first (digit places: O→0, I→1, S→5, B→8, ...; letter places: 0→O, 1→I, ...).
  static String? fixGstin(String raw, {bool strict = false}) {
    final s = raw.toUpperCase().replaceAll(RegExp(r'[^A-Z0-9]'), '');
    if (s.length != 15) return null;
    if (strict) return _validGstin(s) ? s : null;
    final c = s.split('');
    for (final p in const [0, 1, 7, 8, 9, 10]) {
      c[p] = _toDigit[c[p]] ?? c[p];
    }
    for (final p in const [2, 3, 4, 5, 6, 11]) {
      c[p] = _toLetter[c[p]] ?? c[p];
    }
    if (c[13] == '2') c[13] = 'Z';
    final out = c.join();
    return _validGstin(out) ? out : null;
  }

  static final RegExp _taxKeyRe =
      RegExp(r'(GSTI\w*|GST\s*(NO|ID|IN|REG|#|:|-)|\bGS[I1T]\s*N[O0]|TIN\b|TAX\s*ID|TAX\s*NO|VAT\s*(NO|REG)|REG\s*NO)');

  /// The first GSTIN-shaped run of 15 characters; one whose check character is right wins over one whose is not.
  /// [strict]: no OCR fixes, and only GSTINs with a right check character.
  static String? _scanGstin(Iterable<ReceiptRow> rows, {required bool strict}) {
    String? firstShaped;
    for (final r in rows) {
      final compact = r.upper.replaceAll(RegExp(r'[^A-Z0-9]'), '');
      for (var i = 0; i + 15 <= compact.length; i++) {
        final g = fixGstin(compact.substring(i, i + 15), strict: strict);
        if (g == null) continue;
        if (gstinChecksumOk(g)) return g;
        firstShaped ??= g;
      }
    }
    return strict ? null : firstShaped;
  }

  /// GSTIN first (OCR fixes only on rows that say GSTIN/GST NO), else the number after a tax-id keyword.
  static String? findTaxNumber(List<ReceiptRow> rows) {
    final keyed = rows.where((r) => _taxKeyRe.hasMatch(r.upper)).toList();
    final g = _scanGstin(keyed, strict: false) ?? _scanGstin(rows, strict: true);
    if (g != null) return g;
    for (final r in keyed) {
      final after = r.upper.replaceFirst(RegExp(r'^.*?' + _taxKeyRe.pattern), '');
      final m = RegExp(r'[A-Z0-9][A-Z0-9\-]{6,}').firstMatch(after);
      if (m != null && RegExp(r'\d{6,}').hasMatch(m.group(0)!)) return m.group(0)!.replaceAll('-', '');
    }
    return null;
  }

  // ---------------------------------------------------------------- company and address

  static String cleanCompany(String s) {
    var t = s.replaceAll(RegExp(r'\s*\(\s*\d{4,}[\-\s]?[A-Z0-9]*\s*\)\s*$', caseSensitive: false), '');
    t = t.replaceFirst(RegExp(r'^\s*M/S\.?\s*', caseSensitive: false), '');
    t = t.replaceAll(RegExp(r'^[\s\*\-:.]+|[\s\*\-:]+$'), '');
    return t.replaceAll(RegExp(r'\s{2,}'), ' ').trim();
  }

  /// The row with the business name: among the first 8 rows that are not details, an address or amounts,
  /// the first one with a business word ("SDN BHD", "RESTAURANT", ...), else the first row unless one of
  /// the next two is clearly taller (a bigger font).
  static int? companyIndex(List<ReceiptRow> rows) {
    final candidates = <int>[];
    for (var i = 0; i < min(rows.length, 8); i++) {
      final u = rows[i].upper;
      final cleaned = cleanCompany(rows[i].text).toUpperCase();
      if (isMetaRow(u) || dateIn(u) != null || isTotalsRow(u) || isHeaderRow(u) || _regNoRe.hasMatch(cleaned)) continue;
      if (looksLikeAddress(cleaned) && !_companyWordRe.hasMatch(cleaned)) continue;
      if (_hasDecimalAmount(u)) continue;
      final letters = RegExp(r'[A-Z]').allMatches(cleaned).length;
      final digits = RegExp(r'\d').allMatches(cleaned).length;
      if (letters < 3 || digits > letters) continue;
      candidates.add(i);
    }
    if (candidates.isEmpty) return null;
    for (final i in candidates) {
      if (_companyWordRe.hasMatch(cleanCompany(rows[i].text).toUpperCase())) return i;
    }
    // logo text often comes out as short junk ("inaf", "SLAry"): prefer a name of 2+ words that is not all lower case
    for (final i in candidates.take(4)) {
      final t = cleanCompany(rows[i].text);
      final words = t.split(RegExp(r'\s+')).where((w) => RegExp(r'[A-Za-z]{2,}').hasMatch(w)).length;
      if (words >= 2 && RegExp(r'[A-Za-z]').allMatches(t).length >= 6 && t != t.toLowerCase()) return i;
    }
    final top = candidates.take(3).toList();
    var tallest = top.first;
    for (final i in top) {
      if (rows[i].height > rows[tallest].height) tallest = i;
    }
    return rows[tallest].height >= 1.15 * rows[top.first].height ? tallest : top.first;
  }

  /// Up to 4 rows after the company row, until the first detail row (GSTIN, phone, date, bill no.).
  static String? findAddress(List<ReceiptRow> rows, int? companyIdx) {
    final start = (companyIdx ?? -1) + 1;
    final parts = <String>[];
    for (var i = start; i < min(rows.length, start + 7) && parts.length < 4; i++) {
      final u = rows[i].upper;
      if (_regNoRe.hasMatch(u) || RegExp(r'^\(.*\)$').hasMatch(u.trim())) continue; // "(A unit of ...)", "(860671-D)"
      if (dateIn(u) != null || isTotalsRow(u) || isHeaderRow(u)) break;
      if (isMetaRow(u)) {
        if (looksLikeAddress(u) && !_hasPhone(u) && !_taxKeyRe.hasMatch(u)) {
          parts.add(rows[i].text.replaceAll(RegExp(r'(TEL|PH|PHONE|MOB|CONTACT)[\s\S]*$', caseSensitive: false), ''));
        }
        break;
      }
      if (_hasDecimalAmount(u)) break;
      parts.add(rows[i].text);
    }
    final joined = parts
        .map((p) => p.replaceAll(RegExp(r'^[\s,.\-]+|[\s,\-]+$'), '').replaceAll(RegExp(r'\s{2,}'), ' '))
        .where((p) => p.isNotEmpty)
        .join(', ');
    return joined.isEmpty ? null : joined;
  }

  // ---------------------------------------------------------------- totals

  static const List<String> _totalSkip = ['SUB', 'ITEM', 'QTY', 'NOS', 'PCS', 'SAV', 'DISC', 'BEFORE', 'EXCL', 'POINTS', 'QUANTITY', 'TAXABLE'];

  /// 0 = not a total row; higher is a better "final total" row.
  static int totalPriority(String u) {
    final hasTotal = u.contains('TOTAL') || RegExp(r'\bTOTA\b').hasMatch(u);
    final hasNet = RegExp(r'\b(NET|GRAND|PAYABLE|AMOUNT\s*DUE|BILL\s*AMOUNT|AMOUNT\s*PAID)\b').hasMatch(u);
    if (!hasTotal && !hasNet) return 0;
    if (_totalSkip.any(u.contains)) return 0;
    if (RegExp(r'\b(TAX|GST|VAT)\b').hasMatch(u) && !u.contains('INCL')) return 0;
    if (u.contains('GRAND')) return 4;
    if (hasNet || u.contains('INCL') || u.contains('ROUNDED') || u.contains('TOTAL AMOUNT')) return 3;
    return 2;
  }

  static final RegExp _paymentRe = RegExp(r'\b(PAID|CASH|CSH|CARD|UPI|WALLET|GPAY|PAYTM|PHONEPE|NET\s*AMOUNT)\b');

  /// The amount of row [i]: its last number, or the number on the next row when that row is the amount alone
  /// ("GRAND TOTAL" / "105.00") or a payment line ("Paid via Wallet 85.00").
  static double? rowAmount(List<ReceiptRow> rows, int i) {
    final nums = numbersIn(rows[i].text);
    if (nums.isNotEmpty) return nums.last.value;
    if (i + 1 < rows.length) {
      final next = rows[i + 1];
      final n = numbersIn(next.text);
      if (n.isNotEmpty && (tokens(next.text).length <= 2 || _paymentRe.hasMatch(next.upper))) return n.last.value;
    }
    return null;
  }

  /// When no row says TOTAL: the amount paid ("CASH 60.00", "UPI 12.00"), if any.
  static double? paidAmount(List<ReceiptRow> rows) {
    for (final r in rows.reversed) {
      if (!_paymentRe.hasMatch(r.upper)) continue;
      final n = numbersIn(r.text).where((x) => x.raw.contains('.')).toList();
      if (n.isNotEmpty && n.last.value > 0) return n.last.value;
    }
    return null;
  }

  static int? totalRowIndex(List<ReceiptRow> rows) {
    int? best;
    var bestP = 0;
    for (var i = 0; i < rows.length; i++) {
      final p = totalPriority(rows[i].upper);
      if (p == 0 || rowAmount(rows, i) == null) continue;
      if (p >= bestP) {
        best = i;
        bestP = p;
      }
    }
    return best;
  }

  static final RegExp _taxDirectRe = RegExp(r'\b(TOTAL\s*(GST|TAX)|GST\s*AMOUNT|TAX\s*AMOUNT|TAX\s*TOTAL|TOTAL\s*TAXES)\b');
  static final RegExp _taxCompRe = RegExp(r'\b(CGST|SGST|IGST|UTGST|VAT|SST|SERVICE\s*TAX|GST|TAX)\b');
  static final RegExp _taxExcludeRe = RegExp(r'(GSTIN|GST\s*(NO|ID|IN|REG|#)|SUMMARY|INCL|EXCL|TAXABLE|TAX\s*INVOICE|BEFORE)');

  /// "Total GST" style rows directly, else the sum of the CGST/SGST/IGST/VAT rows.
  static String? findTax(List<ReceiptRow> rows, Set<int> totalRows) {
    var sum = 0.0;
    var seen = false;
    for (var i = 0; i < rows.length; i++) {
      final u = rows[i].upper;
      if (totalRows.contains(i) || _taxExcludeRe.hasMatch(u)) continue;
      final nums = numbersIn(rows[i].text);
      if (nums.isEmpty) continue;
      if (_taxDirectRe.hasMatch(u)) return money(nums.last.value);
      if (_taxCompRe.hasMatch(u)) {
        sum += nums.last.value;
        seen = true;
      }
    }
    return seen && sum > 0 ? money(sum) : null;
  }

  static final RegExp _serviceRe = RegExp(r'(SERVICE\s*(CHARGE|CHG|CHRG|CH\b)|SVC\s*(CHARGE|CHG)|\bS\.?\s*CHARGE|SER\.?\s*(CHARGE|CHG))');

  static String? findServiceCharge(List<ReceiptRow> rows) {
    for (final r in rows) {
      if (!_serviceRe.hasMatch(r.upper)) continue;
      final nums = numbersIn(r.text);
      if (nums.isNotEmpty) return money(nums.last.value);
    }
    return null;
  }

  // ---------------------------------------------------------------- items

  static final RegExp _connectorRe = RegExp(r'^(X|×|@|=|\*|-|RS\.?|INR|₹|RM)$', caseSensitive: false);
  static final RegExp _taxCodeRe = RegExp(r'^[A-Z]{1,2}$');

  /// Item rows: between the last preamble row (details, date, column headers) and the first totals row.
  /// Each row's trailing numbers are read as [qty] [unit price] amount; a row with only a name waits for
  /// the numbers on the next row.
  static List<LineItem> findItems(List<ReceiptRow> rows, int? companyIdx, int? totalIdx) {
    final from = (companyIdx ?? -1) + 1;
    var end = rows.length;
    for (var i = from; i < rows.length; i++) {
      final u = rows[i].upper;
      if (isTotalsRow(u) && !isHeaderRow(u)) {
        end = i;
        break;
      }
    }
    if (totalIdx != null && totalIdx < end) end = totalIdx;
    var start = from;
    for (var i = from; i < end; i++) {
      if (isPreambleRow(rows[i].upper)) start = i + 1;
    }

    final items = <LineItem>[];
    String? pending;
    for (var i = start; i < end; i++) {
      final row = rows[i];
      final u = row.upper;
      if (isPreambleRow(u) || isTotalsRow(u)) {
        pending = null;
        continue;
      }
      final toks = tokens(row.text);
      final nums = numbersIn(row.text);
      if (nums.isEmpty) {
        pending = RegExp(r'[A-Za-z]{2,}').hasMatch(row.text) ? row.text : null;
        continue;
      }
      var runStart = toks.length;
      var sawNumber = false;
      final numIdx = nums.map((n) => n.tokenIndex).toSet();
      for (var t = toks.length - 1; t >= 0; t--) {
        final tok = _clean(toks[t]);
        if (numIdx.contains(t)) {
          sawNumber = true;
          runStart = t;
        } else if (!sawNumber && _taxCodeRe.hasMatch(tok.toUpperCase())) {
          continue;
        } else if (sawNumber && _connectorRe.hasMatch(tok)) {
          runStart = t;
        } else {
          break;
        }
      }
      final runNums = nums.where((n) => n.tokenIndex >= runStart).toList();
      var descTokens = toks.sublist(0, runStart);
      num? qty;
      // "2 Idly 40": a leading count is the quantity only when there is no quantity column
      if (descTokens.length > 1 && runNums.length <= 2) {
        final first = _clean(descTokens.first);
        final q = RegExp(r'^(\d{1,3})\s*[xX×]?$').firstMatch(first) ?? RegExp(r'^[xX×](\d{1,3})$').firstMatch(first);
        if (q != null) {
          qty = int.parse(q.group(1)!);
          descTokens = descTokens.sublist(1);
        }
      }
      var desc = descTokens.join(' ').replaceAll(RegExp(r'[\s\-:.,@]+$'), '').trim();
      if (pending != null) {
        if (desc.isEmpty) {
          desc = pending;
        } else if (desc.length <= 4 || RegExp(r'^[a-z0-9]').hasMatch(desc)) {
          // a name that wrapped: "Mixed Mushrooms & Bamboo S" / "hoot 1 425.00" → "... Bamboo Shoot"
          final p = pending.trimRight();
          desc = RegExp(r'(^|\s)\S$').hasMatch(p) ? '$p$desc' : '$p $desc';
        }
      }
      pending = null;
      if (desc.isEmpty || !RegExp(r'[A-Za-z]{2,}').hasMatch(desc) || runNums.isEmpty) continue;

      final v = runNums.map((n) => n.value).toList();
      final amount = v.last;
      double? unit;
      if (v.length >= 3) {
        final a = runNums[v.length - 3];
        final b = runNums[v.length - 2];
        if (a.isIntegerLike && a.value <= 999 && !(b.isIntegerLike && b.value < a.value)) {
          qty ??= a.value.round();
          unit = b.value;
        } else if (b.isIntegerLike && b.value <= 999) {
          qty ??= b.value.round();
          unit = a.value;
        } else {
          unit = b.value;
        }
      } else if (v.length == 2) {
        final a = runNums[0];
        if (a.isIntegerLike && a.value >= 1 && a.value <= 999 && a.value <= amount) {
          qty ??= a.value.round();
        } else {
          unit = a.value;
          final k = unit == 0 ? 0.0 : amount / unit;
          qty ??= (k - k.roundToDouble()).abs() < 0.01 && k >= 1 && k <= 999 ? k.round() : 1;
        }
      }
      if (amount < 0) continue;
      qty ??= 1;
      if (unit == null && qty != 0) unit = amount / qty;
      items.add(LineItem(
        description: desc,
        quantity: qty,
        unitPrice: unit == null ? null : money(unit),
        amount: money(amount),
      ));
    }
    return items;
  }

  // ---------------------------------------------------------------- all together

  static Receipt parse(List<OcrLine> lines) => parseRows(groupRows(lines));

  static Receipt parseRows(List<ReceiptRow> rows) {
    final r = Receipt();
    if (rows.isEmpty) {
      r.checks.addAll(Receipt.fieldNames);
      return r;
    }
    final companyIdx = companyIndex(rows);
    r.company = companyIdx == null ? null : cleanCompany(rows[companyIdx].text);
    r.address = findAddress(rows, companyIdx);
    r.date = findDate(rows);
    r.taxNumber = findTaxNumber(rows);

    final totalIdx = totalRowIndex(rows);
    final totalRows = <int>{};
    for (var i = 0; i < rows.length; i++) {
      if (totalPriority(rows[i].upper) > 0) totalRows.add(i);
    }
    var totalFromPayment = false;
    if (totalIdx != null) {
      r.total = money(rowAmount(rows, totalIdx)!);
    } else {
      final paid = paidAmount(rows);
      if (paid != null) {
        r.total = money(paid);
        totalFromPayment = true;
      }
    }
    r.taxAmount = findTax(rows, totalRows);
    r.serviceCharge = findServiceCharge(rows);
    r.lineItems = findItems(rows, companyIdx, totalIdx);

    if ((r.company ?? '').isEmpty) r.checks.add('company');
    if (r.date == null) r.checks.add('date');
    if ((r.address ?? '').isEmpty) r.checks.add('address');
    final tn = r.taxNumber;
    final tnLooksRight = tn != null && (tn.length == 15 ? gstinChecksumOk(tn) : RegExp(r'^\d{12}$').hasMatch(tn));
    if (!tnLooksRight) r.checks.add('tax_number');
    if (r.lineItems.isEmpty) r.checks.add('line_items');
    if (r.total == null || totalFromPayment) {
      r.checks.add('total');
    } else if (r.lineItems.isNotEmpty) {
      final sum = r.lineItems.fold<double>(0, (s, it) => s + (double.tryParse(it.amount ?? '') ?? 0));
      final tax = double.tryParse(r.taxAmount ?? '') ?? 0;
      final svc = double.tryParse(r.serviceCharge ?? '') ?? 0;
      final total = double.parse(r.total!);
      final ok = [sum, sum + tax, sum + tax + svc, sum + svc].any((x) => (x - total).abs() <= 1.0);
      if (!ok) {
        r.checks.add('total');
        r.checks.add('line_items');
      }
    }
    return r;
  }
}
