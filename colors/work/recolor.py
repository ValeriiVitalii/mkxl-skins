"""Концепт-перекраска скриншотов Лю Кана по зонам и сборка сводных листов.

Ткань, броня и кожа красятся умножением на отношение «новое альбедо / исходное альбедо»:
так сохраняются складки, блики и холодный свет сцены, а hex в палитре остаётся цветом
самой текстуры, а не цветом на экране. Свечение — эмиссия, поэтому оно не умножается,
а строится заново из яркости исходного свечения.
"""
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, grey_closing

sys.path.insert(0, 'colors/work')
import zones  # noqa: E402

# предполагаемые исходные альбедо (оценка по скриншоту с поправкой на синий свет)
O_CLOTH = '#7A3B40'
O_ARMOR = '#6B6E75'
O_SKIN = '#8F8F99'
LUM = np.array([0.2126, 0.7152, 0.0722])
LO_CLOTH = 0.27  # яркость ткани-оригинала после поправки на свет
LIGHT_TINT = np.array([0.93, 0.97, 1.10])
LIFT = 0.88  # одинаковая гамма для всех плиток, включая оригинал: в чате кадр слишком тёмный

PALETTES = [
    dict(key='guardian', name='1. Хранитель времени', note='голубой + золото (скин Timeline Guardian из MK1)',
         band='#5FB3F0', wraps='#5FB3F0', belt='#C9A040', armor='#B08A45', skin='#8F8F99',
         cracks='#FFC94A', eyes='#FFE7A0', fire='#6FC8FF'),
    dict(key='cosmic', name='2. Космическое пламя', note='тёмно-синий + голубой огонь',
         band='#2146B8', wraps='#2146B8', belt='#1A3690', armor='#555B6B', skin='#7C86A6',
         cracks='#38C6FF', eyes='#9BE8FF', fire='#2FA8FF'),
    dict(key='ice', name='3. Ледяной дракон', note='бело-голубой, светлое серебро',
         band='#CFE6FA', wraps='#CFE6FA', belt='#8DBEE8', armor='#9AA3B0', skin='#B4BCCB',
         cracks='#A5E1FF', eyes='#E6F7FF', fire='#BFEAFF'),
    dict(key='teal', name='4. Бирюза и бронза', note='бирюзовая ткань, бронзовая броня',
         band='#159E9B', wraps='#159E9B', belt='#0F7C7A', armor='#8A6238', skin='#7F9499',
         cracks='#45FFD2', eyes='#B4FFEC', fire='#2FE0C0'),
    dict(key='duo', name='5. Лёд и пламя', note='кобальт + оранжевый огонь, красная повязка',
         band='#B5242C', wraps='#2458D6', belt='#2458D6', armor='#3A3D45', skin='#8F8F99',
         cracks='#FF6A14', eyes='#FFA63A', fire='#FF7A1A'),
    dict(key='midnight', name='6. Полночь', note='чёрно-синий, бледная кожа, электрик',
         band='#18233F', wraps='#18233F', belt='#18233F', armor='#2E3138', skin='#C4CAD8',
         cracks='#2F6BFF', eyes='#7FA6FF', fire='#3B6CFF'),
    # запасной вариант на случай, если текстуры костюма окажутся в .tfc и останутся недоступны:
    # меняются только параметры материала (свечение) и частицы огня
    dict(key='glowonly', name='7. Только огонь и свечение', note='ткань и броня как в игре, синее свечение',
         band=O_CLOTH, wraps=O_CLOTH, belt=O_CLOTH, armor=O_ARMOR, skin=O_SKIN,
         cracks='#38C6FF', eyes='#9BE8FF', fire='#2FA8FF'),
]
ORIGINAL = dict(key='orig', name='Оригинал', note='как в игре сейчас', band=O_CLOTH, wraps=O_CLOTH, belt=O_CLOTH,
                armor=O_ARMOR, skin=O_SKIN, cracks='#FFB52E', eyes='#FFB52E', fire='#FF8A1E')


def hx(s):
    s = s.lstrip('#')
    return np.array([int(s[i:i + 2], 16) for i in (0, 2, 4)]) / 255.0


def soft_clip(x):
    return np.where(x > 0.8, 0.8 + 0.2 * np.tanh((x - 0.8) / 0.2), x)


def close(m, size=7):
    return np.clip(gaussian_filter(grey_closing(m, size=(size, size)), 1.0), 0, 1)


def prepare(cfg):
    z = zones.build(cfg)
    for k in ('band', 'wraps', 'belt'):
        z[k] = close(z[k]) * z['char']
    cloth = np.clip(z['band'] + z['wraps'] + z['belt'], 0, 1)
    z['armor'] = z['armor'] * (1 - cloth) * zones.smooth(0.03, 0.10, z['v'])
    z['skin'] = z['skin'] * (1 - cloth)
    return z


def recolor(z, pal):
    out = z['rgb'].copy()
    for zone, orig in (('armor', O_ARMOR), ('skin', O_SKIN)):
        ratio = hx(pal[zone]) / hx(orig)
        new = soft_clip(z['rgb'] * ratio)
        m = z[zone][..., None]
        out = out * (1 - m) + new * m
    # ткань: оттенок берём точно из палитры, а складки и тени — из яркости исходника.
    # Отношение альбедо тут не годится: исходная ткань под синим светом уже лилово-серая,
    # и тёплые цвета (золото) после умножения уезжают в зелёный.
    L = (z['rgb'] * LUM).sum(-1)
    for zone in ('band', 'wraps', 'belt'):
        if pal[zone] == O_CLOTH:
            continue
        t = hx(pal[zone])
        lt = (t * LUM).sum()
        gain = (lt / LO_CLOTH) ** 0.9
        new = soft_clip((t / lt) * (L * gain)[..., None] * LIGHT_TINT)
        m = z[zone][..., None]
        out = out * (1 - m) + new * m
    for zone in ('cracks', 'eyes'):
        m = z[zone]
        if m.max() <= 0:
            continue
        g = hx(pal[zone])
        # синий на экране темнее жёлтого при той же яркости канала, поэтому поднимаем
        lum = 0.2126 * g[0] + 0.7152 * g[1] + 0.0722 * g[2]
        gain = 1.5 + 0.9 * (1 - lum)
        i = np.clip(z['v'] * gain, 0, 1)
        core = zones.smooth(0.55, 1.0, i)[..., None] * 0.55
        new = g * i[..., None]
        new = new * (1 - core) + core
        out = out * (1 - m[..., None]) + new * m[..., None]
        bloom = gaussian_filter(m * i, 7) * 1.1 + gaussian_filter(m * i, 18) * 0.9
        out = 1 - (1 - out) * (1 - np.clip(bloom, 0, 1)[..., None] * g)
    return np.clip(out, 0, 1)


def font(size, bold=False):
    for p in (['/System/Library/Fonts/Supplemental/Arial Bold.ttf'] if bold else []) + [
            '/System/Library/Fonts/Supplemental/Arial.ttf', '/Library/Fonts/Arial.ttf']:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            pass
    return ImageFont.load_default()


TILE = 640
BAR = 132
PAD = 14
BG = (14, 16, 22)
CHIPS = [('band', 'повязка'), ('wraps', 'обмотки'), ('belt', 'пояс'), ('armor', 'броня'), ('skin', 'кожа'),
         ('cracks', 'трещины'), ('eyes', 'глаза'), ('fire', 'огонь')]


def tile(img_arr, cfg, pal):
    x0, y0, x1, y1 = cfg['crop']
    im = Image.fromarray((img_arr ** LIFT * 255).astype(np.uint8)).crop((x0, y0, x1, y1)).resize((TILE, TILE), Image.LANCZOS)
    t = Image.new('RGB', (TILE, TILE + BAR), BG)
    t.paste(im, (0, 0))
    d = ImageDraw.Draw(t)
    d.text((10, TILE + 8), pal['name'], font=font(26, True), fill=(240, 244, 250))
    d.text((10, TILE + 42), pal['note'], font=font(17), fill=(160, 170, 185))
    cw = (TILE - 20) // len(CHIPS)
    for i, (k, label) in enumerate(CHIPS):
        cx = 10 + i * cw
        d.rectangle([cx, TILE + 70, cx + cw - 8, TILE + 96], fill=tuple(int(c * 255) for c in hx(pal[k])),
                    outline=(70, 76, 88))
        d.text((cx, TILE + 99), label, font=font(12), fill=(150, 158, 172))
        d.text((cx, TILE + 113), pal[k].upper(), font=font(12), fill=(200, 206, 216))
    return t


def sheet(cfg, title, out, variants):
    z = prepare(cfg)
    tiles = [tile(z['rgb'], cfg, ORIGINAL)]
    for pal in variants:
        arr = recolor(z, pal)
        Image.fromarray((arr * 255).astype(np.uint8)).save(f"colors/variants/{out}_{pal['key']}.png")
        tiles.append(tile(arr, cfg, pal))
    cols = 4
    rows = (len(tiles) + cols - 1) // cols
    head = 70
    W = cols * TILE + (cols + 1) * PAD
    H = head + rows * (TILE + BAR) + (rows + 1) * PAD
    s = Image.new('RGB', (W, H), (6, 7, 10))
    d = ImageDraw.Draw(s)
    d.text((PAD, 18), title, font=font(34, True), fill=(235, 240, 248))
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        s.paste(t, (PAD + c * (TILE + PAD), head + PAD + r * (TILE + BAR + PAD)))
    if len(tiles) < rows * cols:
        r, c = divmod(len(tiles), cols)
        x, y = PAD + c * (TILE + PAD), head + PAD + r * (TILE + BAR + PAD)
        d.rectangle([x, y, x + TILE, y + TILE + BAR], fill=BG)
        lines = ['Как читать лист', '',
                 'Под каждым вариантом — цвета текстур (hex):',
                 'повязка, обмотки рук, пояс, броня, кожа,',
                 'свечение трещин, глаза.', '',
                 'Hex — цвет самой текстуры. На экране он',
                 'темнее и холоднее из-за синего света сцены.', '',
                 'Это концепт-перекраска скриншота, не игра:',
                 'фон и снег не тронуты, геометрия та же.',
                 'Яркость всех плиток чуть поднята одинаково.', '',
                 'У «Призрака» глаза на скриншоте не светятся,',
                 'поэтому цвет глаз виден только на «Императоре».']
        yy = y + 30
        for i, ln in enumerate(lines):
            d.text((x + 24, yy), ln, font=font(26 if i == 0 else 21, i == 0), fill=(225, 230, 240) if i == 0 else (165, 174, 190))
            yy += 40 if i == 0 else 31
    s.save(f'colors/{out}.png')
    print(out, s.size)


if __name__ == '__main__':
    import os
    os.makedirs('colors/variants', exist_ok=True)
    sheet(zones.REV, 'Костюм «Призрак» — оригинал и 7 вариантов', 'sheet_prizrak', PALETTES)
    sheet(zones.EMP, 'Костюм «Тёмный император» — оригинал и 7 вариантов', 'sheet_emperor', PALETTES)


def closeups(out):
    """Крупные планы лица и рук: свечение на общих листах слишком мелкое."""
    boxes = {'rev': (zones.REV, (690, 190, 1070, 870), '«Призрак»'), 'emp': (zones.EMP, (740, 160, 1100, 905), '«Тёмный император»')}
    tw, th, bar, head = 360, 680, 44, 70
    pals = [ORIGINAL] + PALETTES
    W = len(pals) * tw + (len(pals) + 1) * PAD
    H = head + 2 * (th + bar + 34) + PAD
    s = Image.new('RGB', (W, H), (6, 7, 10))
    d = ImageDraw.Draw(s)
    d.text((PAD, 18), 'Крупный план: лицо и руки — цвет трещин, глаз, повязки и кожи', font=font(32, True), fill=(235, 240, 248))
    y = head
    for key in ('rev', 'emp'):
        cfg, box, label = boxes[key]
        z = prepare(cfg)
        d.text((PAD, y), label, font=font(22, True), fill=(170, 180, 196))
        y += 34
        for i, pal in enumerate(pals):
            arr = z['rgb'] if pal['key'] == 'orig' else recolor(z, pal)
            im = Image.fromarray((arr ** LIFT * 255).astype(np.uint8)).crop(box).resize((tw, th), Image.LANCZOS)
            x = PAD + i * (tw + PAD)
            s.paste(im, (x, y))
            d.rectangle([x, y + th, x + tw, y + th + bar], fill=BG)
            d.text((x + 8, y + th + 9), pal['name'], font=font(21, True), fill=(235, 240, 248))
        y += th + bar
    s.save(f'colors/{out}.png')
    print(out, s.size)


if __name__ == '__main__':
    closeups('sheet_closeups')
