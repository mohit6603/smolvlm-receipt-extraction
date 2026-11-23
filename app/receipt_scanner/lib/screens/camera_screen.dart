import 'package:camera/camera.dart';
import 'package:material_ui/material_ui.dart';
import 'package:image_picker/image_picker.dart';

import '../services/extractor.dart';
import '../theme.dart';
import '../widgets/ui.dart';
import 'review_screen.dart';

/// Camera with a guide frame; the photo is read on the phone and opened in the review screen.
class CameraScreen extends StatefulWidget {
  const CameraScreen({super.key});

  @override
  State<CameraScreen> createState() => _CameraScreenState();
}

class _CameraScreenState extends State<CameraScreen> with WidgetsBindingObserver {
  CameraController? _controller;
  final ImagePicker _picker = ImagePicker();
  final ReceiptExtractor _extractor = defaultExtractor();
  bool _busy = false;
  bool _torch = false;
  String? _cameraMessage;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _initCamera();
  }

  Future<void> _initCamera() async {
    try {
      final cameras = await availableCameras();
      if (cameras.isEmpty) {
        if (mounted) setState(() => _cameraMessage = 'No camera on this device.\nUse the gallery button to pick a photo.');
        return;
      }
      final back = cameras.firstWhere(
        (c) => c.lensDirection == CameraLensDirection.back,
        orElse: () => cameras.first,
      );
      final controller = CameraController(
        back,
        ResolutionPreset.max, // small receipt print needs every pixel
        enableAudio: false,
        imageFormatGroup: ImageFormatGroup.jpeg,
      );
      await controller.initialize();
      await controller.setFlashMode(FlashMode.off);
      if (!mounted) {
        await controller.dispose();
        return;
      }
      setState(() => _controller = controller);
    } on CameraException catch (e) {
      if (mounted) setState(() => _cameraMessage = 'Camera not available: ${e.description ?? e.code}');
    }
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    final c = _controller;
    if (c == null || !c.value.isInitialized) return;
    if (state == AppLifecycleState.inactive || state == AppLifecycleState.paused) {
      c.dispose();
      _controller = null;
    } else if (state == AppLifecycleState.resumed) {
      _initCamera();
    }
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _controller?.dispose();
    _extractor.dispose();
    super.dispose();
  }

  Future<void> _toggleTorch() async {
    final c = _controller;
    if (c == null) return;
    _torch = !_torch;
    try {
      await c.setFlashMode(_torch ? FlashMode.torch : FlashMode.off);
    } on CameraException {
      _torch = false;
    }
    if (mounted) setState(() {});
  }

  Future<void> _capture() async {
    final c = _controller;
    if (c == null || _busy || c.value.isTakingPicture) return;
    try {
      final file = await c.takePicture();
      await _process(file.path);
    } on CameraException catch (e) {
      _toast('Could not take the photo: ${e.description ?? e.code}');
    }
  }

  Future<void> _pickFromGallery() async {
    if (_busy) return;
    final x = await _picker.pickImage(source: ImageSource.gallery);
    if (x != null) await _process(x.path);
  }

  Future<void> _process(String path) async {
    setState(() => _busy = true);
    try {
      final result = await _extractor.extract(path);
      if (!mounted) return;
      if (result.note != null) _toast(result.note!);
      final saved = await Navigator.of(context).push<bool>(
        MaterialPageRoute(builder: (_) => ReviewScreen(result: result)),
      );
      if (saved == true && mounted) Navigator.of(context).pop(true);
    } catch (e) {
      _toast('Could not read the receipt: $e');
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  void _toast(String message) {
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(message)));
  }

  Widget _preview() {
    final c = _controller;
    if (c == null || !c.value.isInitialized) {
      return Center(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: Text(
            _cameraMessage ?? 'Starting the camera…',
            textAlign: TextAlign.center,
            style: const TextStyle(color: Colors.white70, fontSize: 14, height: 1.4),
          ),
        ),
      );
    }
    final size = c.value.previewSize ?? const Size(1920, 1080);
    return SizedBox.expand(
      child: FittedBox(
        fit: BoxFit.cover,
        clipBehavior: Clip.hardEdge,
        child: SizedBox(width: size.height, height: size.width, child: CameraPreview(c)),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: Stack(
        children: [
          Column(
            children: [
              SafeArea(
                bottom: false,
                child: Padding(
                  padding: const EdgeInsets.fromLTRB(20, 8, 20, 0),
                  child: Row(
                    children: [
                      const Expanded(
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Text('Scan a receipt', style: TextStyle(fontSize: 22, fontWeight: FontWeight.w700, letterSpacing: -0.2)),
                            SizedBox(height: 2),
                            Text('Hold the phone flat, fill the frame', style: TextStyle(fontSize: 14, color: AppColors.muted)),
                          ],
                        ),
                      ),
                      RoundButton(icon: Icons.close_rounded, label: 'Close', size: 44, onTap: () => Navigator.of(context).pop(false)),
                    ],
                  ),
                ),
              ),
              Expanded(
                child: Padding(
                  padding: const EdgeInsets.fromLTRB(20, 18, 20, 0),
                  child: ClipRRect(
                    borderRadius: BorderRadius.circular(22),
                    child: ColoredBox(
                      color: AppColors.viewfinder,
                      child: Stack(
                        fit: StackFit.expand,
                        children: [
                          _preview(),
                          const Positioned.fill(
                            child: Padding(
                              padding: EdgeInsets.all(26),
                              child: CustomPaint(painter: _DashedFramePainter()),
                            ),
                          ),
                          Positioned(
                            top: 40,
                            left: 0,
                            right: 0,
                            child: Center(
                              child: Container(
                                padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 7),
                                decoration: BoxDecoration(color: Colors.white, borderRadius: BorderRadius.circular(999)),
                                child: const Text(
                                  'Fit the whole receipt in the frame',
                                  style: TextStyle(fontSize: 12, fontWeight: FontWeight.w600, color: AppColors.text),
                                ),
                              ),
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
              ),
              Padding(
                padding: const EdgeInsets.fromLTRB(20, 14, 20, 0),
                child: Wrap(
                  spacing: 8,
                  runSpacing: 8,
                  alignment: WrapAlignment.center,
                  children: const [_Tip('Flat surface'), _Tip('Good light'), _Tip('Whole receipt')],
                ),
              ),
              const SizedBox(height: 14),
              Container(
                decoration: const BoxDecoration(
                  color: AppColors.card,
                  borderRadius: BorderRadius.vertical(top: Radius.circular(28)),
                ),
                child: SafeArea(
                  top: false,
                  child: Padding(
                    padding: const EdgeInsets.fromLTRB(40, 22, 40, 18),
                    child: Row(
                      mainAxisAlignment: MainAxisAlignment.spaceBetween,
                      children: [
                        RoundButton(icon: Icons.photo_library_outlined, label: 'Choose from gallery', onTap: _busy ? null : _pickFromGallery),
                        Semantics(
                          button: true,
                          label: 'Take photo',
                          child: Material(
                            color: _controller == null ? AppColors.faint : AppColors.accent,
                            shape: const CircleBorder(),
                            child: InkWell(
                              customBorder: const CircleBorder(),
                              onTap: _controller == null || _busy ? null : _capture,
                              child: const SizedBox(
                                width: 84,
                                height: 84,
                                child: Icon(Icons.camera_alt_rounded, color: Colors.white, size: 34),
                              ),
                            ),
                          ),
                        ),
                        RoundButton(
                          icon: _torch ? Icons.flash_on_rounded : Icons.flash_off_rounded,
                          label: _torch ? 'Flash on' : 'Flash off',
                          active: _torch,
                          onTap: _controller == null ? null : _toggleTorch,
                        ),
                      ],
                    ),
                  ),
                ),
              ),
            ],
          ),
          if (_busy)
            Positioned.fill(
              child: ColoredBox(
                color: Colors.black54,
                child: Center(
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    children: const [
                      CircularProgressIndicator(color: Colors.white),
                      SizedBox(height: 14),
                      Text('Reading the receipt…', style: TextStyle(color: Colors.white, fontSize: 15, fontWeight: FontWeight.w600)),
                    ],
                  ),
                ),
              ),
            ),
        ],
      ),
    );
  }
}

class _Tip extends StatelessWidget {
  const _Tip(this.text);

  final String text;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
      decoration: BoxDecoration(
        color: AppColors.card,
        borderRadius: BorderRadius.circular(999),
        border: Border.all(color: AppColors.border),
      ),
      child: Text(text, style: const TextStyle(fontSize: 12, fontWeight: FontWeight.w600, color: AppColors.muted)),
    );
  }
}

/// The dashed, rounded guide drawn over the camera preview.
class _DashedFramePainter extends CustomPainter {
  const _DashedFramePainter();

  @override
  void paint(Canvas canvas, Size size) {
    final paint = Paint()
      ..color = Colors.white.withValues(alpha: 0.75)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 2;
    final rrect = RRect.fromRectAndRadius(
      Rect.fromLTWH(1, 1, size.width - 2, size.height - 2),
      const Radius.circular(16),
    );
    final path = Path()..addRRect(rrect);
    for (final metric in path.computeMetrics()) {
      var d = 0.0;
      while (d < metric.length) {
        final end = (d + 10).clamp(0.0, metric.length);
        canvas.drawPath(metric.extractPath(d, end), paint);
        d += 16;
      }
    }
  }

  @override
  bool shouldRepaint(covariant CustomPainter oldDelegate) => false;
}
