import 'package:material_ui/material_ui.dart';

/// Concept B "Card Summary": soft gray ground, white cards, one indigo accent, amber for "check this".
class AppColors {
  static const Color bg = Color(0xFFF3F4F6);
  static const Color card = Colors.white;
  static const Color border = Color(0xFFE2E8F0);
  static const Color divider = Color(0xFFF1F5F9);
  static const Color field = Color(0xFFF8FAFC);
  static const Color text = Color(0xFF0F172A);
  static const Color muted = Color(0xFF475569);
  static const Color faint = Color(0xFF64748B);
  static const Color accent = Color(0xFF4338CA);
  static const Color accentSoft = Color(0xFFEEF2FF);
  static const Color warnText = Color(0xFF92400E);
  static const Color warnBg = Color(0xFFFEF3C7);
  static const Color warnBorder = Color(0xFFD97706);
  static const Color warnField = Color(0xFFFFFBEB);
  static const Color okText = Color(0xFF15803D);
  static const Color okBg = Color(0xFFDCFCE7);
  static const Color viewfinder = Color(0xFF1E2430);
}

ThemeData buildTheme() {
  final base = ThemeData(
    useMaterial3: true,
    colorSchemeSeed: AppColors.accent,
    scaffoldBackgroundColor: AppColors.bg,
  );
  return base.copyWith(
    colorScheme: base.colorScheme.copyWith(primary: AppColors.accent, surface: AppColors.card),
    textTheme: base.textTheme.apply(bodyColor: AppColors.text, displayColor: AppColors.text),
    inputDecorationTheme: const InputDecorationTheme(
      isDense: true,
      border: InputBorder.none,
      contentPadding: EdgeInsets.zero,
      hintStyle: TextStyle(color: AppColors.faint),
    ),
    filledButtonTheme: FilledButtonThemeData(
      style: FilledButton.styleFrom(
        backgroundColor: AppColors.accent,
        foregroundColor: Colors.white,
        minimumSize: const Size.fromHeight(54),
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
        textStyle: const TextStyle(fontSize: 16, fontWeight: FontWeight.w700),
      ),
    ),
    textButtonTheme: TextButtonThemeData(
      style: TextButton.styleFrom(
        foregroundColor: AppColors.accent,
        minimumSize: const Size.fromHeight(44),
        textStyle: const TextStyle(fontSize: 14, fontWeight: FontWeight.w600),
      ),
    ),
    snackBarTheme: const SnackBarThemeData(behavior: SnackBarBehavior.floating),
  );
}
