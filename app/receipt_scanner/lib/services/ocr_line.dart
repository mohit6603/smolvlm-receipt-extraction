import 'dart:math';

/// One line of recognised text with its box in image pixels.
///
/// The parser works on these, so the OCR engine (ML Kit today) can be swapped.
class OcrLine {
  const OcrLine({
    required this.text,
    required this.left,
    required this.top,
    required this.right,
    required this.bottom,
  });

  /// The box of a line given by its corner points, after rotating them by -[tilt] radians, so that the
  /// lines of a photo taken at a slight angle become horizontal before they are grouped into rows.
  factory OcrLine.fromCorners(String text, List<Point<double>> corners, {double tilt = 0}) {
    final c = cos(-tilt);
    final s = sin(-tilt);
    final xs = [for (final p in corners) p.x * c - p.y * s];
    final ys = [for (final p in corners) p.x * s + p.y * c];
    return OcrLine(text: text, left: xs.reduce(min), top: ys.reduce(min), right: xs.reduce(max), bottom: ys.reduce(max));
  }

  final String text;
  final double left;
  final double top;
  final double right;
  final double bottom;

  double get height => bottom - top;
  double get centerY => (top + bottom) / 2;
}

/// The photo's tilt in radians: the median direction of the lines' top edges (corner 0 to corner 1,
/// ML Kit gives the corners clockwise from top-left). Only lines at least 3 times wider than tall count.
/// Returns 0 when fewer than 3 lines qualify or the tilt is above 20 degrees.
double estimateTilt(List<List<Point<double>>> lineCorners) {
  final angles = <double>[];
  for (final c in lineCorners) {
    if (c.length < 4) continue;
    final w = c[0].distanceTo(c[1]);
    final h = c[0].distanceTo(c[3]);
    if (w == 0 || w < 3 * h) continue;
    angles.add(atan2(c[1].y - c[0].y, c[1].x - c[0].x));
  }
  if (angles.length < 3) return 0;
  angles.sort();
  final median = angles[angles.length ~/ 2];
  return median.abs() > 20 * pi / 180 ? 0 : median;
}
