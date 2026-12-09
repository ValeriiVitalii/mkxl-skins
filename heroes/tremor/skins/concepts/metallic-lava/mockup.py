"""Макет «Металлического» стиля в цветах «Порчи Шиннока»: перекраска снимка пользователя, игра не нужна.

Оранжевая сетка лавовой кожи становится фиолетовой, лиловые щели между осколками — зелёными.
Запуск из корня репозитория: .venv/bin/python heroes/tremor/skins/concepts/metallic-lava/mockup.py
"""
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(HERE, 'source_metallic.webp')
FONT = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf', 34)
SMALL = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 24)

# Тело на снимке. Вне этих многоугольников — фон с оранжевыми огнями и меню выбора стиля.
BODY = [
    [(650, 370), (1070, 370), (1060, 640), (1000, 820), (900, 945), (800, 945), (720, 800), (660, 640)],
    [(160, 450), (565, 430), (585, 720), (520, 1015), (170, 1015), (160, 700)],
    [(1120, 440), (1450, 440), (1480, 800), (1470, 1425), (1240, 1425), (1215, 1080), (1215, 900),
     (1130, 700)],
]
MENU = (30, 1012, 1070, 1425)  # под надписью «Выбрать стиль» рука видна, круги и золотая черта ниже

# Оттенки в градусах: (сетка, щели). Сетка — бывшее оранжевое свечение, щели — бывший лиловый.
VARIANTS = [
    ('A', 'Аметист и яд', 'те же цвета, что у «Порчи»', 276, 101),
    ('B', 'Лиловый и изумруд', 'сетка пурпурнее, щели холоднее', 292, 145),
    ('C', 'Индиго и кислота', 'сетка синее, щели желтее', 262, 80),
]
CHOSEN = ('Выбор пользователя', 'сетка индиго из C, щели зелёные из A', 262, 101)
GAP_SATURATION = 1.7  # в игре щели — текстура, умноженная на оттенок, поэтому зелёный выйдет насыщеннее
GLOW_LUMA = 0.9  # фиолетовый той же силы глаз видит темнее оранжевого, свечение держим по яркости, а не по каналу
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def hsv(rgb):
    mx = rgb.max(-1)
    d = mx - rgb.min(-1)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    safe = np.where(d > 1e-6, d, 1)
    h = np.where(mx == r, ((g - b) / safe) % 6, np.where(mx == g, (b - r) / safe + 2, (r - g) / safe + 4))
    h = np.where(d > 1e-6, h * 60, 0)
    s = np.where(mx > 1e-6, d / np.maximum(mx, 1e-6), 0)
    return h, s, mx


def from_hsv(h, s, v):
    h6 = (h % 360) / 60
    k = lambda n: (n + h6) % 6
    f = lambda n: v - v * s * np.clip(np.minimum(np.minimum(k(n), 4 - k(n)), 1), 0, 1)
    return np.stack([f(5), f(3), f(1)], -1)


def ramp(x, a, b):
    return np.clip((x - a) / (b - a), 0, 1)


def body_mask(size):
    m = Image.new('L', size, 0)
    dr = ImageDraw.Draw(m)
    for poly in BODY:
        dr.polygon(poly, fill=255)
    dr.rectangle(MENU, fill=0)
    return np.asarray(m, dtype=np.float32) / 255


def weights(rgb, body):
    h, s, v = hsv(rgb)
    lit = ramp(v, 0.04, 0.1) * ramp(s, 0.08, 0.16)
    # Золото сетки: 18–65°. Лиловое и розовое щелей: от 255° до 10°. Синее 210–250° — блики на осколках и
    # жилы друзы на плечах, их не трогаем.
    glow = ramp(h, 12, 20) * (1 - ramp(h, 60, 70))
    gap = np.maximum(ramp(h, 248, 258), 1 - ramp(h, 8, 16))
    return h, s, v, glow * lit * body, gap * lit * body


def with_luma(color, luma):
    """Масштабирует цвет до нужной яркости; что не влезает в 1.0, уходит в белый, как пересвет у свечения."""
    out = color * (luma / np.maximum((color * LUMA).sum(-1), 1e-6))[..., None]
    peak = out.max(-1, keepdims=True)
    out = out / np.maximum(peak, 1)
    rest = np.clip(luma - (out * LUMA).sum(-1), 0, None) / np.maximum(1 - (out * LUMA).sum(-1), 1e-6)
    return out + rest[..., None] * (1 - out)


def recolor(rgb, body, glow_hue, gap_hue):
    h, s, v, wg, wp = weights(rgb, body)
    glow = with_luma(from_hsv(np.full_like(h, glow_hue), s, np.ones_like(v)), (rgb * LUMA).sum(-1) * GLOW_LUMA)
    gap = from_hsv(np.full_like(h, gap_hue), np.clip(s * GAP_SATURATION, 0, 0.85), v)
    out = rgb * (1 - wg - wp)[..., None] + glow * wg[..., None] + gap * wp[..., None]
    return np.clip(out, 0, 1)


def label(img, title, note):
    canvas = Image.new('RGB', (img.width, img.height + 92), (18, 16, 22))
    canvas.paste(img, (0, 92))
    dr = ImageDraw.Draw(canvas)
    dr.text((18, 10), title, font=FONT, fill=(240, 236, 245))
    dr.text((18, 54), note, font=SMALL, fill=(180, 174, 190))
    return canvas


def grid(tiles, cols):
    w, h = tiles[0].size
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new('RGB', (w * cols + 12 * (cols - 1), h * rows + 12 * (rows - 1)), (8, 8, 10))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * (w + 12), (i // cols) * (h + 12)))
    return sheet


def main():
    src = Image.open(SOURCE).convert('RGB')
    rgb = np.asarray(src, dtype=np.float32) / 255
    body = body_mask(src.size)
    frames = [('Сейчас', 'оранжевая сетка, лиловые щели', src)]
    for key, name, note, glow_hue, gap_hue in VARIANTS:
        out = Image.fromarray((recolor(rgb, body, glow_hue, gap_hue) * 255 + 0.5).astype(np.uint8))
        out.save(os.path.join(HERE, f'variant_{key}.png'))
        frames.append((f'{key}. {name}', note, out))

    full = (140, 300, 1500, 1440)
    chest = (620, 380, 1100, 960)
    wide = [label(f.crop(full).resize((680, 570), Image.LANCZOS), t, n) for t, n, f in frames]
    close = [label(f.crop(chest).resize((480, 580), Image.LANCZOS), t, n) for t, n, f in frames]
    grid(wide, 2).save(os.path.join(HERE, 'mockup_full.jpg'), quality=92)
    grid(close, 4).save(os.path.join(HERE, 'mockup_chest.jpg'), quality=92)

    title, note, glow_hue, gap_hue = CHOSEN
    out = Image.fromarray((recolor(rgb, body, glow_hue, gap_hue) * 255 + 0.5).astype(np.uint8))
    pair = [frames[0], (title, note, out)]
    tiles = [label(f.crop(full).resize((680, 570), Image.LANCZOS), t, n) for t, n, f in pair]
    tiles += [label(f.crop(chest).resize((680, 822), Image.LANCZOS), t, n) for t, n, f in pair]
    grid(tiles, 2).save(os.path.join(HERE, 'mockup_chosen.jpg'), quality=92)


if __name__ == '__main__':
    main()
