import math
import os
import random
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageChops

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
REV = ROOT + '/refs/liu_revenant_prizrak.png'
DE = ROOT + '/refs/liu_dark_emperor.png'
OUT = ROOT + '/clothes'
FB = '/System/Library/Fonts/Supplemental/Arial Bold.ttf'
FR = '/System/Library/Fonts/Supplemental/Arial.ttf'

RED = (255, 80, 70)
YEL = (255, 205, 60)
GRN = (90, 230, 120)
BG = (7, 8, 12)


def font(size, bold=False):
    return ImageFont.truetype(FB if bold else FR, size)


def load(path):
    return Image.open(path).convert('RGB')


def brighten(im, gamma=0.6):
    lut = [min(255, int(255 * (v / 255) ** gamma)) for v in range(256)]
    return im.point(lut * 3)


def poly_mask(size, poly, blur=0):
    m = Image.new('L', size, 0)
    ImageDraw.Draw(m).polygon(poly, fill=255)
    if blur:
        m = m.filter(ImageFilter.GaussianBlur(blur))
    return m


def bbox(poly, pad=0):
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return (int(min(xs)) - pad, int(min(ys)) - pad, int(max(xs)) + pad, int(max(ys)) + pad)


def gradient(size, box, top, bottom, horizontal=False):
    """Layer filled with a linear gradient across box (top->bottom or left->right)."""
    x0, y0, x1, y1 = box
    layer = Image.new('RGB', size, top)
    d = ImageDraw.Draw(layer)
    n = (x1 - x0) if horizontal else (y1 - y0)
    for i in range(max(n, 1)):
        t = i / max(n - 1, 1)
        c = tuple(int(top[k] + (bottom[k] - top[k]) * t) for k in range(3))
        if horizontal:
            d.line([(x0 + i, y0), (x0 + i, y1)], fill=c)
        else:
            d.line([(x0, y0 + i), (x1, y0 + i)], fill=c)
    return layer


def soft_fill(im, poly, top, bottom, blur=6, alpha=1.0, horizontal=False):
    m = poly_mask(im.size, poly, blur)
    if alpha < 1:
        m = m.point(lambda v: int(v * alpha))
    im.paste(gradient(im.size, bbox(poly), top, bottom, horizontal), (0, 0), m)


def fill_bg(im, poly, blur=8, color=BG, seed=1):
    """Hide a part: replace with dark background plus a few faint snow streaks."""
    m = poly_mask(im.size, poly, blur)
    layer = Image.new('RGB', im.size, color)
    d = ImageDraw.Draw(layer)
    rnd = random.Random(seed)
    x0, y0, x1, y1 = bbox(poly)
    for _ in range(max(2, (x1 - x0) * (y1 - y0) // 9000)):
        x, y = rnd.randint(x0, x1), rnd.randint(y0, y1)
        ln = rnd.randint(25, 60)
        d.line([(x, y), (x + ln, y - ln // 3)], fill=(60, 62, 75), width=3)
    layer = layer.filter(ImageFilter.GaussianBlur(2.5))
    im.paste(layer, (0, 0), m)


def blur_region(im, poly, radius=6, feather=4):
    m = poly_mask(im.size, poly, feather)
    im.paste(im.filter(ImageFilter.GaussianBlur(radius)), (0, 0), m)


def median_region(im, poly, size=15, feather=3):
    x0, y0, x1, y1 = bbox(poly, 20)
    x0, y0 = max(x0, 0), max(y0, 0)
    crop = im.crop((x0, y0, x1, y1)).filter(ImageFilter.MedianFilter(size))
    full = im.copy()
    full.paste(crop, (x0, y0))
    im.paste(full, (0, 0), poly_mask(im.size, poly, feather))


def tint(im, poly, color, strength=0.5, feather=4):
    """Shift a region toward color while keeping its light/dark structure."""
    m = poly_mask(im.size, poly, feather).point(lambda v: int(v * strength))
    gray = im.convert('L')
    col = Image.merge('RGB', [gray.point(lambda v, c=c: min(255, int(v * c / 128))) for c in color])
    im.paste(col, (0, 0), m)


def lighten(im, poly, amount=40, feather=6):
    m = poly_mask(im.size, poly, feather)
    im.paste(im.point(lambda v: min(255, v + amount)), (0, 0), m)


def stroke(im, pts, color, width=4, blur=1.0):
    layer = Image.new('RGBA', im.size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).line(pts, fill=color + (255,), width=width, joint='curve')
    if blur:
        layer = layer.filter(ImageFilter.GaussianBlur(blur))
    im.paste(layer, (0, 0), layer)


def disc(im, c, r, top, bottom, blur=1.5):
    poly = [(c[0] + r * math.cos(a / 24 * math.tau), c[1] + r * math.sin(a / 24 * math.tau)) for a in range(24)]
    soft_fill(im, poly, top, bottom, blur)


def swirl(im, c, r, color, width=3, turns=1.6, flip=1):
    pts = []
    for i in range(60):
        t = i / 59
        a = t * turns * math.tau
        rr = r * (1 - 0.85 * t)
        pts.append((c[0] + flip * rr * math.cos(a), c[1] + rr * 0.6 * math.sin(a)))
    stroke(im, pts, color, width)


def paste_part(dst, src, poly, offset, scale=1.0, feather=5):
    x0, y0, x1, y1 = bbox(poly, feather * 3)
    crop = src.crop((x0, y0, x1, y1))
    m = poly_mask(src.size, poly, feather).crop((x0, y0, x1, y1))
    if scale != 1.0:
        sz = (int(crop.width * scale), int(crop.height * scale))
        crop, m = crop.resize(sz, Image.LANCZOS), m.resize(sz, Image.LANCZOS)
    dst.paste(crop, (int(x0 + offset[0]), int(y0 + offset[1])), m)


# ---------- annotation ----------

def hatch(im, poly, color, alpha=70, gap=14):
    x0, y0, x1, y1 = bbox(poly)
    layer = Image.new('RGBA', im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.polygon(poly, fill=color + (alpha,))
    h = y1 - y0
    for x in range(x0 - h, x1, gap):
        d.line([(x, y1), (x + h, y0)], fill=color + (190,), width=2)
    m = poly_mask(im.size, poly)
    layer.putalpha(ImageChops.multiply(layer.getchannel('A'), m))
    im.paste(layer, (0, 0), layer)
    ImageDraw.Draw(im).line(list(poly) + [poly[0]], fill=color, width=4)


def outline(im, poly, color, alpha=45):
    layer = Image.new('RGBA', im.size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).polygon(poly, fill=color + (alpha,))
    im.paste(layer, (0, 0), layer)
    ImageDraw.Draw(im).line(list(poly) + [poly[0]], fill=color, width=4)


def marker(d, xy, n, color, r=20):
    x, y = xy
    d.ellipse([x - r, y - r, x + r, y + r], fill=color, outline=(0, 0, 0), width=3)
    f = font(int(r * 1.25), True)
    w = d.textlength(str(n), font=f)
    d.text((x - w / 2, y - r * 0.72), str(n), fill=(0, 0, 0), font=f)


def wrap(d, text, f, width):
    lines, cur = [], ''
    for word in text.split():
        t = (cur + ' ' + word).strip()
        if d.textlength(t, font=f) <= width:
            cur = t
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def compose(title, subtitle, left, right, crop, notes, feas, out, scale=0.6,
            left_cap='Сейчас + разметка', right_cap='Эскиз результата'):
    """notes: [(n, color, text)], feas: (label, color, text)."""
    L = left.crop(crop)
    R = right.crop(crop)
    pw, ph = int(L.width * scale), int(L.height * scale)
    L, R = L.resize((pw, ph), Image.LANCZOS), R.resize((pw, ph), Image.LANCZOS)
    pad, gap, head = 28, 20, 112
    W = pad * 2 + pw * 2 + gap
    probe = ImageDraw.Draw(Image.new('RGB', (10, 10)))
    fn = font(23)
    col_w = (W - pad * 2 - 40) // 2
    wrapped = [(n, c, wrap(probe, t, fn, col_w - 56)) for n, c, t in notes]
    half = (len(wrapped) + 1) // 2
    cols = [wrapped[:half], wrapped[half:]]
    col_h = [sum(len(w) * 30 + 14 for _, _, w in col) for col in cols]
    feas_x = pad + 36 + int(probe.textlength(feas[0], font=font(23, True)))
    feas_lines = wrap(probe, feas[2], fn, W - pad - 16 - feas_x)
    notes_h = max(col_h) + 26
    feas_h = max(64, len(feas_lines) * 30 + 26)
    H = head + ph + 54 + notes_h + feas_h + pad
    cv = Image.new('RGB', (W, H), (16, 18, 24))
    d = ImageDraw.Draw(cv)
    d.text((pad, 20), title, fill=(255, 255, 255), font=font(40, True))
    d.text((pad, 70), subtitle, fill=(170, 180, 200), font=font(24))
    cv.paste(L, (pad, head))
    cv.paste(R, (pad + pw + gap, head))
    for i, cap in enumerate([left_cap, right_cap]):
        x = pad + i * (pw + gap)
        d.rectangle([x, head, x + pw - 1, head + ph - 1], outline=(70, 78, 96), width=2)
        tw = d.textlength(cap, font=font(22, True))
        d.rectangle([x, head, x + tw + 24, head + 36], fill=(0, 0, 0))
        d.text((x + 12, head + 6), cap, fill=(255, 255, 255), font=font(22, True))
    y0 = head + ph + 14
    lx = pad
    for lab, c in [('убрать / скрыть', RED), ('перерисовать текстурой', YEL), ('добавить / пересадить', GRN)]:
        d.rectangle([lx, y0 + 4, lx + 22, y0 + 26], fill=c)
        d.text((lx + 30, y0 + 2), lab, fill=(200, 205, 220), font=font(21))
        lx += 30 + d.textlength(lab, font=font(21)) + 36
    y0 += 44
    for ci, col in enumerate(cols):
        x = pad + ci * (col_w + 40)
        y = y0
        for n, c, lines in col:
            marker(d, (x + 18, y + 16), n, c, r=16)
            for li, line in enumerate(lines):
                d.text((x + 50, y + li * 30), line, fill=(232, 235, 245), font=fn)
            y += len(lines) * 30 + 14
    y = y0 + notes_h
    d.rectangle([pad, y, W - pad, y + feas_h - 8], fill=(26, 30, 40), outline=feas[1], width=2)
    d.text((pad + 16, y + 14), feas[0], fill=feas[1], font=font(23, True))
    for li, line in enumerate(feas_lines):
        d.text((feas_x, y + 12 + li * 30), line, fill=(232, 235, 245), font=fn)
    cv.save(out)
    return cv.size
