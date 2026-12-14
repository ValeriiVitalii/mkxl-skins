import sys
from PIL import Image, ImageDraw, ImageEnhance
src, dst = sys.argv[1], sys.argv[2]
step = int(sys.argv[3]) if len(sys.argv) > 3 else 100
box = tuple(map(int, sys.argv[4].split(','))) if len(sys.argv) > 4 else None
gain = float(sys.argv[5]) if len(sys.argv) > 5 else 1.6
im = Image.open(src).convert('RGB')
im = ImageEnhance.Brightness(im).enhance(gain)
d = ImageDraw.Draw(im)
W, H = im.size
for x in range(0, W, step):
    d.line([(x, 0), (x, H)], fill=(0, 255, 0), width=1)
    for y in range(0, H, step * 2):
        d.text((x + 2, y + 2), str(x), fill=(0, 255, 0))
for y in range(0, H, step):
    d.line([(0, y), (W, y)], fill=(255, 0, 255), width=1)
    for x in range(0, W, step * 2):
        d.text((x + 2, y + 12), str(y), fill=(255, 0, 255))
if box:
    im = im.crop(box)
im.save(dst)
print(im.size)
