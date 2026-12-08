"""Мокапы: фиолетовые разломы на зелёном кристалле (скриншот из игры) и фиолетовые шипы шара."""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SP = os.path.dirname(os.path.abspath(__file__)) + '/'
FONT = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf', 30)
SMALL = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 22)


def smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def to_img(a):
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))


def blur(a, r):
    return np.asarray(to_img(a).filter(ImageFilter.GaussianBlur(r)), np.float32) / 255.0


def morph(a, first, second, size):
    return np.asarray(to_img(a).filter(first(size)).filter(second(size)), np.float32) / 255.0


def hsv(rgb):
    x = rgb / 255.0
    mx, mn = x.max(-1), x.min(-1)
    s = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-4), 0)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    hue = (np.degrees(np.arctan2(np.sqrt(3) * (g - b), 2 * r - g - b)) + 360) % 360
    return hue, s, mx


def ramp(t, stops):
    stops = np.array(stops, np.float32)
    lo = stops[0] + (stops[1] - stops[0]) * np.clip(t * 2, 0, 1)[..., None]
    hi = stops[1] + (stops[2] - stops[1]) * np.clip(t * 2 - 1, 0, 1)[..., None]
    return np.where((t < 0.5)[..., None], lo, hi)


def put(out, m, col):
    return out * (1 - m[..., None]) + np.clip(col, 0, 255) * m[..., None]


def tile(rgb, title, note):
    img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    t = Image.new('RGB', (img.width, img.height + 86), (0, 0, 0))
    t.paste(img, (0, 86))
    d = ImageDraw.Draw(t)
    d.text((16, 8), title, font=FONT, fill=(255, 255, 255))
    d.text((16, 50), note, font=SMALL, fill=(200, 200, 200))
    return t


def sheet(tiles, cols, name):
    w, h = tiles[0].size
    gap = 12
    rows = (len(tiles) + cols - 1) // cols
    s = Image.new('RGB', (cols * w + (cols - 1) * gap, rows * h + (rows - 1) * gap), (24, 24, 24))
    for i, t in enumerate(tiles):
        s.paste(t, ((i % cols) * (w + gap), (i // cols) * (h + gap)))
    s.save(SP + name, quality=90)
    print(name, s.size)


# --- Разломы на кристалле -------------------------------------------------------------------------------------

def cracks(src):
    rgb = np.asarray(Image.open(src).convert('RGB').crop((470, 250, 1350, 900))).astype(np.float32)
    hue, s, v = hsv(rgb)
    green = ((hue > 70) & (hue < 170) & (s > 0.3) & (v > 0.06)).astype(np.float32)
    crystal = smooth(0.25, 0.5, blur(green, 6)) * smooth(0.02, 0.06, v)
    # Разломы — тёмные узкие линии на зелёном: closing их стирает, разница с кадром — они.
    closed = morph(v, ImageFilter.MaxFilter, ImageFilter.MinFilter, 7)
    line = smooth(0.04, 0.14, closed - v) * crystal
    line = np.clip(blur(line, 0.6) * 1.3, 0, 1)
    out = []
    out.append(tile(rgb, 'Сейчас в игре', 'зелёный кристалл, тёмные разломы'))
    # A: разломы светятся фиолетовым, с ореолом.
    a = put(rgb, line, np.array([190, 90, 255], np.float32) * (0.75 + 0.5 * closed[..., None]))
    halo = np.clip(blur(line, 3) * 1.4 - line, 0, 1) * crystal
    a = np.clip(a + halo[..., None] * np.array([120, 40, 190], np.float32) * 0.6, 0, 255)
    out.append(tile(a, 'A. Светящиеся фиолетовые', 'разломы горят аметистом, с ореолом'))
    # B: тёмно-фиолетовые, без свечения — как прожилки в камне.
    b = put(rgb, line, np.array([95, 30, 150], np.float32) * (0.6 + 0.6 * closed[..., None]))
    out.append(tile(b, 'B. Тёмно-фиолетовые', 'прожилки без свечения'))
    # C: A плюс кристалл чуть глубже и темнее, чтобы фиолетовый читался сильнее.
    c = rgb * (1 - crystal[..., None] * 0.25)
    c = put(c, line, np.array([210, 110, 255], np.float32) * (0.8 + 0.5 * closed[..., None]))
    c = np.clip(c + halo[..., None] * np.array([140, 50, 210], np.float32) * 0.8, 0, 255)
    out.append(tile(c, 'C. Яркие разломы, кристалл темнее', 'фиолетовый контрастнее'))
    sheet(out, 2, 'mock_cracks_purple.jpg')


# --- Шипы шара ------------------------------------------------------------------------------------------------

BALL = (325, 270, 275)
# Шипы на кадре светлые (мятные), поэтому тёмным вариантам нужна кривая: степень > 1 уводит средние тона в тень,
# светлыми остаются только блики. Свечение: None — без него, иначе его цвет на самых светлых гранях. Фиолетовое
# свечение прибавляется, а зелёное заменяет цвет на рёбрах: зелёный плюс фиолетовый дают серо-бирюзовый.
SPIKES = [
    ('B. Тёмный аметист со свечением', 'из прошлого листа, для сравнения',
     [(12, 3, 24), (70, 22, 120), (175, 115, 235)], (150, 60, 255), 1.0),
    ('D. Глубокий аметист', 'темнее B, слабое фиолетовое свечение',
     [(8, 2, 16), (45, 12, 80), (140, 85, 205)], (90, 30, 160), 1.6),
    ('E. Тёмный аметист, зелёные грани', 'по рёбрам тлеет зелёный',
     [(6, 2, 12), (36, 9, 66), (95, 45, 150)], (60, 230, 40), 1.8),
    ('F. Ночной фиолет', 'сине-фиолетовый, без свечения',
     [(5, 2, 14), (32, 13, 70), (120, 90, 195)], None, 2.0),
    ('G. Чёрный аметист', 'почти чёрные, фиолетовый отлив',
     [(4, 1, 8), (22, 6, 40), (110, 70, 165)], None, 2.6),
    ('H. Обсидиан с фиолетовым бликом', 'чёрное стекло, блики лиловые',
     [(3, 2, 5), (14, 10, 22), (170, 130, 225)], None, 3.4),
]


def spikes(src):
    rgb = np.asarray(Image.open(src).convert('RGB').crop((640, 250, 1290, 830))).astype(np.float32)
    hue, s, v = hsv(rgb)
    ys, xs = np.mgrid[0:rgb.shape[0], 0:rgb.shape[1]]
    near = np.hypot(xs - BALL[0], ys - BALL[1]) < BALL[2]
    sp = (np.clip(1 - np.abs(hue - 168) / 32, 0, 1) * np.clip((s - 0.05) / 0.08, 0, 1)
          * np.clip((0.8 - s) / 0.15, 0, 1) * np.clip((v - 0.16) / 0.08, 0, 1) * near)
    sp = np.maximum(sp, morph(sp, ImageFilter.MaxFilter, ImageFilter.MinFilter, 3) * near)
    # Блики на гранях почти белые и не проходят по оттенку: берём их рядом с уже найденными шипами.
    around = morph(sp, ImageFilter.MaxFilter, ImageFilter.MaxFilter, 5)
    loose = ((s < 0.25) & (v > 0.45)).astype(np.float32)
    sp = np.maximum(sp, around * loose * near)
    sp = blur(sp, 0.7)
    # Кристалл тела и шара в этом скине зелёный: красный кадра переводится в зелёный той же яркости.
    red = (((hue < 25) | (hue > 330)) & (s > 0.35) & (v > 0.03)).astype(np.float32)
    red = np.clip(blur(red, 1.0) * 1.3, 0, 1) * (1 - sp)
    t = np.clip(v * 1.1, 0, 1)
    green = ramp(t, [(5, 14, 6), (40, 140, 35), (170, 240, 140)])
    # Тёмные впадины кристалла уходят в аметист, как фиолетовые края на скриншоте.
    green = green * smooth(0.05, 0.25, t)[..., None] + np.array([40, 8, 70], np.float32) * (1 - smooth(0.05, 0.25, t))[..., None]
    base = put(rgb, red, green)
    sv = np.clip((v - 0.2) / 0.7, 0, 1)
    out = []
    # Свечение по граням: None — без него, иначе цвет свечения на самых светлых гранях.
    for title, note, stops, glow, gamma in SPIKES:
        st = sv ** gamma
        col = ramp(st, stops)
        if glow is not None and glow[1] > glow[2]:
            edge = smooth(0.7, 0.95, sv)[..., None] * 0.85
            col = col * (1 - edge) + np.array(glow, np.float32) * edge
        elif glow is not None:
            col = col + smooth(0.55, 0.95, sv)[..., None] * np.array(glow, np.float32) * 0.6
        out.append(tile(put(base, sp, col), title, note))
    sheet(out, 3, 'mock_spikes_dark.jpg')


if __name__ == '__main__':
    cracks(sys.argv[1])
    spikes(sys.argv[2])
