"""Write the 1024 px master icon into every iOS AppIcon and Android launcher icon file, at each file's own size.

Usage: python3 tool/apply_icon.py MASTER.png   (run from app/receipt_scanner)
"""
import sys
from pathlib import Path
from PIL import Image

master = Image.open(sys.argv[1]).convert("RGB")
targets = list(Path("ios/Runner/Assets.xcassets/AppIcon.appiconset").glob("*.png"))
targets += list(Path("android/app/src/main/res").glob("mipmap-*/ic_launcher*.png"))
for p in targets:
    size = Image.open(p).size
    master.resize(size, Image.LANCZOS).save(p)
    print(p, size)
