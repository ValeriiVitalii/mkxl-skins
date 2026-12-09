"""Те же палитры на скриншотах в полный рост (тренировочная арена)."""
import os
import sys
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

sys.path.insert(0, 'colors/work')
import zones_full  # noqa: E402
from zones import smooth  # noqa: E402
from recolor import PALETTES, ORIGINAL, O_ARMOR, O_SKIN, O_CLOTH, LUM, hx, soft_clip, font, BG, PAD  # noqa: E402

O_TRIM = '#C8922A'
# кайма набедренной повязки и манжет: в крупных планах её не было, поэтому цвета заданы здесь
TRIM = dict(orig=O_TRIM, guardian='#D8B24A', cosmic='#7FB2E8', ice='#E8F2FA', teal='#B5793A', duo='#FF8A2A',
            midnight='#3F6BD8', glowonly=O_TRIM)
LO_CLOTH = 0.27
LO_TRIM = 0.58
TW, TH, BAR = 540, 810, 132
CHIPS = [('band', 'повязка'), ('wraps', 'обмотки'), ('belt', 'пояс'), ('trim', 'кайма'), ('armor', 'броня'),
         ('skin', 'кожа'), ('cracks', 'трещины'), ('eyes', 'глаза'), ('fire', 'огонь')]


def recolor(z, pal):
    out = z['rgb'].copy()
    for zone, orig in (('armor', O_ARMOR), ('skin', O_SKIN)):
        if pal[zone] == orig:
            continue
        m = z[zone][..., None]
        out = out * (1 - m) + soft_clip(z['rgb'] * (hx(pal[zone]) / hx(orig))) * m
    L = (z['rgb'] * LUM).sum(-1)
    for zone, orig, lo in (('band', O_CLOTH, LO_CLOTH), ('wraps', O_CLOTH, LO_CLOTH), ('belt', O_CLOTH, LO_CLOTH),
                           ('trim', O_TRIM, LO_TRIM)):
        if pal[zone] == orig:
            continue
        t = hx(pal[zone])
        lt = (t * LUM).sum()
        new = soft_clip((t / lt) * (L * (lt / lo) ** 0.9)[..., None])
        m = z[zone][..., None]
        out = out * (1 - m) + new * m
    for zone in ('cracks', 'eyes'):
        m = z[zone]
        if m.max() <= 0 or pal[zone] == ORIGINAL[zone]:
            continue
        g = hx(pal[zone])
        lum = (g * LUM).sum()
        i = np.clip(z['v'] * (1.5 + 0.9 * (1 - lum)), 0, 1)
        core = smooth(0.55, 1.0, i)[..., None] * 0.55
        new = (g * i[..., None]) * (1 - core) + core
        out = out * (1 - m[..., None]) + new * m[..., None]
        bloom = gaussian_filter(m * i, 4) * 1.0 + gaussian_filter(m * i, 10) * 0.7
        out = 1 - (1 - out) * (1 - np.clip(bloom, 0, 1)[..., None] * g)
    return np.clip(out, 0, 1)


def tile(arr, cfg, pal):
    im = Image.fromarray((arr * 255).astype(np.uint8)).crop(cfg['crop']).resize((TW, TH), Image.LANCZOS)
    t = Image.new('RGB', (TW, TH + BAR), BG)
    t.paste(im, (0, 0))
    d = ImageDraw.Draw(t)
    d.text((10, TH + 8), pal['name'], font=font(25, True), fill=(240, 244, 250))
    d.text((10, TH + 42), pal['note'], font=font(16), fill=(160, 170, 185))
    cw = (TW - 20) // len(CHIPS)
    for i, (k, label) in enumerate(CHIPS):
        cx = 10 + i * cw
        d.rectangle([cx, TH + 70, cx + cw - 6, TH + 96], fill=tuple(int(c * 255) for c in hx(pal[k])),
                    outline=(70, 76, 88))
        d.text((cx, TH + 99), label, font=font(11), fill=(150, 158, 172))
        d.text((cx, TH + 113), pal[k].upper(), font=font(11), fill=(200, 206, 216))
    return t


def sheet(cfg, title, out):
    z = zones_full.build(cfg)
    pals = [dict(p, trim=TRIM[p['key']]) for p in [ORIGINAL] + PALETTES]
    tiles = []
    for pal in pals:
        arr = z['rgb'] if pal['key'] == 'orig' else recolor(z, pal)
        if pal['key'] != 'orig':
            Image.fromarray((arr * 255).astype(np.uint8)).save(f"colors/variants/{out}_{pal['key']}.png")
        tiles.append(tile(arr, cfg, pal))
    cols, head = 4, 70
    rows = (len(tiles) + cols - 1) // cols
    s = Image.new('RGB', (cols * TW + (cols + 1) * PAD, head + rows * (TH + BAR) + (rows + 1) * PAD), (6, 7, 10))
    ImageDraw.Draw(s).text((PAD, 18), title, font=font(34, True), fill=(235, 240, 248))
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        s.paste(t, (PAD + c * (TW + PAD), head + PAD + r * (TH + BAR + PAD)))
    s.save(f'colors/{out}.png')
    print(out, s.size)


if __name__ == '__main__':
    os.makedirs('colors/variants', exist_ok=True)
    sheet(zones_full.REV, 'Костюм «Призрак» в полный рост — оригинал и 7 вариантов', 'sheet_full_prizrak')
    sheet(zones_full.EMP, 'Костюм «Тёмный император» в полный рост — оригинал и 7 вариантов', 'sheet_full_emperor')
