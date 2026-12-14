import sys
from PIL import Image, ImageDraw, ImageFont
src, out, x0, y0, x1, y1, step = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:8])
im = Image.open(src).convert('RGB').crop((x0, y0, x1, y1))
# brighten for inspection
im = im.point(lambda v: min(255, int(v*1.6+10)))
d = ImageDraw.Draw(im)
f = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf', 18)
for x in range((x0//step+1)*step, x1, step):
    d.line([(x-x0, 0), (x-x0, y1-y0)], fill=(0, 255, 255), width=1)
    d.text((x-x0+2, 2), str(x), fill=(255, 255, 0), font=f)
for y in range((y0//step+1)*step, y1, step):
    d.line([(0, y-y0), (x1-x0, y-y0)], fill=(0, 255, 255), width=1)
    d.text((2, y-y0+2), str(y), fill=(255, 255, 0), font=f)
im.save(out)
print(im.size)
