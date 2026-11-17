"""App icon in the Concept B colours: a white receipt with a zigzag edge on indigo, one indigo 'total' bar.

Usage: python3 tool/make_icon.py OUT.png   (1024 x 1024; tool/apply_icon.py writes all platform sizes)
"""
import sys
from PIL import Image, ImageDraw

S = 1024
SS = 4  # draw 4x bigger, then shrink, for smooth edges
W = S * SS
img = Image.new("RGB", (W, W), (67, 56, 202))  # #4338CA, full bleed (iOS adds the rounded mask)
d = ImageDraw.Draw(img)
left, right, top, bottom = int(W * 0.29), int(W * 0.71), int(W * 0.19), int(W * 0.76)
r = int(W * 0.045)
d.rounded_rectangle([left, top, right, bottom], radius=r, fill=(255, 255, 255))
teeth = 7  # zigzag bottom edge
tw = (right - left) / teeth
zig = [(left, bottom)]
for i in range(teeth):
    zig += [(left + tw * (i + 0.5), bottom + tw * 0.55), (left + tw * (i + 1), bottom)]
d.polygon(zig + [(right, bottom - r), (left, bottom - r)], fill=(255, 255, 255))
gray, ink = (203, 213, 225), (67, 56, 202)
lh, gap = int(W * 0.028), int(W * 0.062)
y = top + int(W * 0.085)
for frac in (0.72, 0.85, 0.6, 0.85):  # item lines
    x0 = left + int(W * 0.05)
    d.rounded_rectangle([x0, y, x0 + int((right - left - W * 0.1) * frac), y + lh], radius=lh // 2, fill=gray)
    y += gap
y += int(W * 0.03)
d.rounded_rectangle([right - int(W * 0.05) - int((right - left) * 0.45), y, right - int(W * 0.05), y + int(lh * 1.6)],
                    radius=lh, fill=ink)
img.resize((S, S), Image.LANCZOS).save(sys.argv[1])
print("saved", sys.argv[1])
