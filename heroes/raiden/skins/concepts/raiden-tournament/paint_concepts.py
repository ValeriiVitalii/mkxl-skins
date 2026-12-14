"""Концепты расцветок турнирного Рейдена (CHAR_Raiden_B): перекраска кадра из игры по зонам материалов.

Кадр — ingame_training_B.png: слева основная окраска, справа Option. В игре у Option свои копии только
Cloth1 (кимоно) и Cloth2 (обмотки), поэтому шляпа, капюшон, ворот с поясом, окантовка, глаза и молнии на
обеих фигурах всегда одного цвета. Цвет зоны задаётся тем, как освещённая часть зоны выглядит на экране;
яркость пикселя (складки, тени) берётся из кадра.

Запуск из корня репозитория:
    .venv/bin/python heroes/raiden/skins/concepts/raiden-tournament/paint_concepts.py            # все картинки
    .venv/bin/python heroes/raiden/skins/concepts/raiden-tournament/paint_concepts.py debug OUT  # карта зон
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'ingame_training_B.png')
CROP = (130, 170, 1960, 1286)
FONT = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf', 40)
SMALL = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 27)
TINY = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 22)
HEAD = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 30)
LUMA = (0.2126, 0.7152, 0.0722)

# Координаты кадра целиком (2000×1286), сняты по увеличенным сеткам.
FIG = {'L': (135, 175, 910, 1286), 'R': (1190, 190, 1960, 1286)}
HAT = {'L': (345, 172, 632, 300), 'R': (1385, 200, 1660, 338)}
FACE = {'L': [(492, 266), (566, 266), (572, 300), (562, 335), (540, 352), (505, 348), (496, 310)],
        'R': [(1446, 288), (1505, 288), (1510, 330), (1498, 362), (1458, 366), (1446, 340)]}
HOOD = {'L': [(425, 270), (495, 262), (496, 310), (505, 348), (540, 352), (566, 342), (578, 358), (560, 376),
              (530, 398), (453, 492), (421, 482), (418, 400), (402, 392), (410, 362), (424, 350)],
        'R': [(1412, 292), (1500, 288), (1600, 295), (1645, 330), (1640, 360), (1605, 362), (1600, 355),
              (1580, 352), (1580, 520), (1560, 522), (1495, 405), (1470, 385), (1440, 370), (1412, 355)]}
VOUT = {'L': [(401, 360), (410, 360), (403, 397), (398, 500), (463, 522), (565, 372), (580, 360), (560, 350)],
        'R': [(1468, 390), (1475, 410), (1547, 547), (1608, 540), (1608, 358), (1578, 352)]}
OBI = {'L': [(368, 583), (470, 578), (530, 580), (562, 590), (565, 630), (545, 645), (500, 648), (490, 700),
             (470, 700), (468, 648), (420, 642), (368, 642)],
       'R': [(1515, 598), (1600, 593), (1700, 589), (1712, 598), (1765, 700), (1752, 712), (1710, 648),
             (1600, 652), (1515, 656)]}
# Обмотки: предплечья и голени. У правой фигуры обмотки красные, их выделяет цвет, поэтому хватает рамок.
WRAPS = {'L': [[(150, 440), (185, 422), (240, 432), (262, 450), (262, 495), (225, 507), (185, 507), (150, 482)],
               [(705, 500), (760, 492), (805, 488), (830, 492), (832, 535), (800, 552), (750, 566), (705, 572)]],
         'R': [(1220, 470, 1350, 580), (1745, 455, 1850, 555), (1345, 960, 1460, 1110), (1760, 1000, 1875, 1160)]}
# Голени левой фигуры в тени, тёмно-синий там не отличить от пола: берём весь контур, кроме светлой ткани.
SHINS = {'L': [[(244, 1002), (300, 998), (342, 1000), (335, 1040), (320, 1065), (310, 1110), (307, 1158),
                (250, 1160), (245, 1100)],
               [(625, 975), (690, 968), (718, 975), (735, 1020), (748, 1075), (745, 1092), (700, 1098), (672, 1095),
                (660, 1060), (640, 1020), (628, 995)]],
         'R': []}
EYES = {'L': (527, 276), 'R': (1475, 296)}
# Точки внутри кимоно: силуэт — связные светлые области, до которых можно дойти от этих точек.
SEEDS = {'L': [(350, 520), (350, 700), (230, 900), (650, 880), (200, 420), (650, 450), (255, 1215), (760, 1150),
               (300, 760), (560, 760)],
         'R': [(1640, 450), (1600, 720), (1380, 900), (1780, 900), (1300, 470), (1700, 450), (1385, 1150),
               (1850, 1235), (1480, 760), (1700, 820), (1380, 500), (1330, 470), (1420, 480)]}


def smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def to_img(a):
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))


def blur(a, r):
    return np.asarray(to_img(a).filter(ImageFilter.GaussianBlur(r)), np.float32) / 255.0


def dilate(a, r):
    return np.asarray(to_img(a).filter(ImageFilter.MaxFilter(2 * r + 1)), np.float32) / 255.0


def erode(a, r):
    return np.asarray(to_img(a).filter(ImageFilter.MinFilter(2 * r + 1)), np.float32) / 255.0


def poly(size, polys):
    m = Image.new('L', size, 0)
    d = ImageDraw.Draw(m)
    for pts in polys:
        d.polygon([(x - CROP[0], y - CROP[1]) for x, y in pts], fill=255)
    return np.asarray(m, np.float32) / 255.0


def boxes(size, bs):
    return poly(size, [b if isinstance(b, list) else [(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])]
                       for b in bs])


def hsv(x):
    mx, mn = x.max(-1), x.min(-1)
    s = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-4), 0)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    hue = (np.degrees(np.arctan2(np.sqrt(3) * (g - b), 2 * r - g - b)) + 360) % 360
    return hue, s, mx


def luma(c):
    c = np.asarray(c, np.float32)
    return c[..., 0] * LUMA[0] + c[..., 1] * LUMA[1] + c[..., 2] * LUMA[2]


def fill_holes(m):
    """Заливка дыр: всё, до чего нельзя дойти от края кадра по пустым пикселям."""
    img = to_img(1 - m).copy()  # Pillow 13 не заливает картинку, которая смотрит в память numpy
    w, h = img.size
    ImageDraw.floodfill(img, (0, 0), 128)
    ImageDraw.floodfill(img, (w - 1, h - 1), 128)
    a = np.asarray(img)
    return np.where(a == 128, 0.0, 1.0).astype(np.float32)


def flood(m, seeds):
    img = to_img(m).copy()
    for x, y in seeds:
        px, py = x - CROP[0], y - CROP[1]
        if img.getpixel((px, py)) == 255:
            ImageDraw.floodfill(img, (px, py), 128)
    return (np.asarray(img) == 128).astype(np.float32)


def zones(rgb):
    h, w = rgb.shape[:2]
    size = (w, h)
    x = rgb / 255.0
    hue, s, v = hsv(x)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]

    # Молнии: синий заметно выше красного и зелёного, а зелёный почти не выше красного (у голубого фона выше).
    # Это непрозрачность молнии: на белом кимоно сиреневый налёт слабее, чем у ядра на тёмном фоне.
    violet = b - np.maximum(r, g)
    light = smooth(0.05, 0.22, violet) * (1 - smooth(0.1, 0.18, g - r)) * smooth(0.42, 0.6, v)
    # Ореол дуги на тёмном фоне тусклый; без него вокруг перекрашенных молний остаётся синяя кайма.
    halo = smooth(0.06, 0.2, violet) * (1 - smooth(0.1, 0.18, g - r)) * smooth(0.15, 0.35, v)
    # На светлой ткани синеватые блики похожи на налёт молнии; там берём только тонкие штрихи заметно синее соседей.
    on_cloth = smooth(0.04, 0.1, violet - blur(violet, 5)) * smooth(0.1, 0.2, violet) \
        * (1 - smooth(0.1, 0.18, g - r)) * smooth(0.42, 0.6, v)
    core = smooth(0.84, 0.95, v) * (1 - smooth(0.2, 0.3, s)) * dilate((light > 0.5).astype(np.float32), 2)
    light = np.clip(np.maximum(blur(light, 0.7), core), 0, 1)
    skin = ((hue < 45) | (hue > 345)) * smooth(0.18, 0.3, s) * (v > 0.12)
    straw = ((hue > 28) & (hue < 80)) * smooth(0.18, 0.3, s) * smooth(0.12, 0.25, v)
    navy = ((hue > 212) & (hue < 250)) * smooth(0.1, 0.2, s) * (1 - smooth(0.62, 0.72, s)) * (v > 0.06) \
        * (1 - smooth(0.55, 0.7, v))
    # Красные обмотки насыщеннее и холоднее кожи кистей (у кожи оттенок 8–25°, насыщенность 0.42–0.5).
    red = ((hue < 9) | (hue > 335)) * smooth(0.46, 0.56, s) * (v > 0.04)
    cyan = ((hue > 165) & (hue < 215)) * smooth(0.4, 0.55, s)
    blue = b - (r + g) / 2

    z = {'light': np.zeros((h, w), np.float32), 'eyes': np.zeros((h, w), np.float32)}
    ys, xs = np.mgrid[0:h, 0:w]
    for f in ('L', 'R'):
        box = boxes(size, [FIG[f]])
        # Силуэт растёт только по освещённой ткани (фон темнее), потом в него входят тени складок.
        lit = (v > (0.3 if f == 'L' else 0.26)) & (s < 0.3)
        seed = lit.astype(np.float32) * box  # без молний: дуги рядом с фигурой притягивают к силуэту куски фона
        body = flood(erode(dilate(seed, 3), 3), SEEDS[f])
        body = dilate(fill_holes(erode(dilate(body, 12), 12)), 3) * box
        # Синеватые тени складок у края силуэта насыщенны, и рост по освещённой ткани их пропускает.
        # Наружу растём на несколько пикселей (за краем серая стена), внутрь — по всем дырам между складками.
        grow = np.maximum(dilate(body, 6), fill_holes(erode(dilate(body, 20), 20)))
        body = np.maximum(body, grow * box * (v > 0.2) * (s < 0.5) * (1 - cyan * (v > 0.5)))
        lf = np.maximum(light, halo) * (1 - erode(body, 2)) + on_cloth * erode(body, 2)
        z['light'] = np.maximum(z['light'], lf * box)
        nl = 1 - (lf > 0.6)  # под ядром молнии ткани не видно: такие пиксели в зоны не берём
        hat = straw * boxes(size, [HAT[f]]) * nl
        face = poly(size, [FACE[f]])
        hood = poly(size, [HOOD[f]]) * (1 - face) * (1 - hat) * (1 - skin) * nl
        dark_hi = 0.5 if f == 'L' else 0.36
        band = np.clip(poly(size, [VOUT[f], OBI[f]]) - poly(size, [HOOD[f]]), 0, 1)
        band = band * (1 - smooth(dark_hi - 0.12, dark_hi, v)) * nl * (1 - skin)
        # Тёмные щели между витками цвет не держат; без закрытия на светлых обмотках остаётся чёрная крошка.
        wbox = boxes(size, WRAPS[f])
        wr = erode(dilate(((navy if f == 'L' else red) * nl * wbox > 0.3).astype(np.float32), 3), 3)
        wr = np.clip(blur(wr, 1.0), 0, 1) * wbox * (1 - (skin * (red < 0.5) if f == 'R' else 0))
        if SHINS[f]:
            cloth = (v > 0.3) * (s < 0.15)  # белый край штанин и носки сандалий
            sh = blur(poly(size, SHINS[f]), 1.5) * (1 - cloth) * (1 - cyan * (v > 0.45)) * nl
            wr = np.maximum(wr, sh)
        taken = np.clip(hat + hood + band + wr + skin * (1 - hat), 0, 1)
        # Окантовка — тонкая синяя линия: заметно синее соседей (синеватые тени складок широкие и плавные).
        pip = ((hue > 200) & (hue < 250)) * smooth(0.14, 0.22, s) * smooth(0.18, 0.3, v) \
            * (1 - smooth(0.68, 0.8, v)) * (g >= r - 0.02) * (violet < 0.08) * smooth(0.03, 0.07, blue - blur(blue, 4)) \
            * body * (1 - wbox) * (1 - poly(size, SHINS[f])) * nl
        pip = pip * (1 - poly(size, [HOOD[f]])) * (1 - cyan)
        # Тени складок внутри силуэта — тоже кимоно: если их не красить, на тёмном кимоно остаются серые пятна.
        kimono = body * (1 - taken) * (1 - pip) * nl * (1 - cyan * (v > 0.5))
        # Под молнией цвет ткани не виден; зону там берём у соседей, иначе на тёмном кимоно остаются светлые пятна.
        under = dilate((lf > 0.05).astype(np.float32), 2) * body
        filled = {}
        for k, m in (('hat', hat), ('hood', hood), ('band', band), ('wraps', wr), ('piping', pip), ('kimono', kimono)):
            share = blur(m, 4) / np.maximum(blur(body, 4), 1e-3)
            filled[k] = np.maximum(m, under * smooth(0.25, 0.45, share))
        free = np.ones_like(v)
        for k in ('hat', 'hood', 'band', 'wraps', 'piping', 'kimono'):
            filled[k] = np.minimum(filled[k], free)
            free = free - filled[k]
        hat, hood, band, wr, pip, kimono = (filled[k] for k in ('hat', 'hood', 'band', 'wraps', 'piping', 'kimono'))
        ex, ey = EYES[f][0] - CROP[0], EYES[f][1] - CROP[1]
        near = ((xs - ex) ** 2 + (ys - ey) ** 2 < 7 ** 2).astype(np.float32)
        z['eyes'] = np.maximum(z['eyes'], near * smooth(0.25, 0.4, s) * smooth(0.25, 0.45, v))
        for k, m in (('hat', hat), ('hood', hood), ('band', band), ('wraps', wr), ('kimono', kimono),
                     ('piping', pip)):
            z[f + '_' + k] = np.clip(m, 0, 1).astype(np.float32)
    z['v'] = v
    return z


DEBUG_COL = {'hat': (255, 220, 0), 'hood': (0, 160, 255), 'band': (255, 0, 0), 'wraps': (0, 255, 0),
             'kimono': (255, 255, 255), 'piping': (255, 0, 255)}


def debug(rgb, z, path):
    out = rgb * 0.35
    for f in ('L', 'R'):
        for k, c in DEBUG_COL.items():
            m = z[f + '_' + k][..., None]
            out = out * (1 - 0.6 * m) + np.array(c, np.float32) * 0.6 * m
    m = z['light'][..., None]
    out = out * (1 - m) + np.array((255, 128, 0), np.float32) * m
    m = z['eyes'][..., None]
    out = out * (1 - m) + np.array((0, 255, 255), np.float32) * m
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(path)


def lin(c):
    return (np.asarray(c, np.float32) / 255.0) ** 2.2


def hex2rgb(h):
    h = h.lstrip('#')
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def lit_lum(lin_img, mask):
    """Яркость освещённой части зоны: среднее между 70-м и 97-м процентилями, без бликов и теней."""
    w = mask > 0.6
    L = luma(lin_img[w])
    if len(L) < 30:
        return 0.2
    lo, hi = np.percentile(L, 70), np.percentile(L, 97)
    return float(L[(L >= lo) & (L <= hi)].mean())


# Насколько цвет зоны берётся из заданного цвета, а не из кадра (остаток держит отсветы комнаты).
CHROMA = {'kimono': 0.85, 'wraps': 0.95, 'hood': 0.9, 'band': 0.95, 'piping': 0.95, 'hat': 0.85}


def paint(rgb, z, var):
    src = (rgb / 255.0) ** 2.2
    out = src.copy()
    for f, pal in (('L', var['main']), ('R', var['option'])):
        cols = dict(var['shared'], **pal)
        for part in ('kimono', 'wraps', 'hood', 'band', 'piping', 'hat'):
            m = z[f + '_' + part]
            t = lin(hex2rgb(cols[part]))
            lit = lit_lum(src, m)
            # Светлый цвет поверх тёмной ткани (белые обмотки из синих) в разы усиливает перепады яркости:
            # тёмные щели остаются чёрными, а витки выгорают. Сжимаем перепады тем сильнее, чем больше усиление.
            gamma = 1 / (1 + 0.25 * np.log2(max(luma(t) / lit, 1.0)))
            L = luma(src)[..., None]
            newL = luma(t) * (L / lit) ** gamma
            c = CHROMA[part]
            col = c * newL * t / max(luma(t), 1e-4) + (1 - c) * src * newL / np.maximum(L, 1e-4)
            out = out * (1 - m[..., None]) + col * m[..., None]
    srgb = np.clip(out, 0, 1) ** (1 / 2.2)
    # Молнии и глаза: оттенок меняется, белая сердцевина остаётся белой.
    hue, s, v = hsv(rgb / 255.0)
    t = np.array(hex2rgb(var['lightning']), np.float32) / 255.0
    t = t / t.max()
    for key, boost in (('light', var.get('boost', 1.7)), ('eyes', 1.4)):
        se = (np.clip(s * boost, 0, 1) ** 0.6)[..., None]
        vb = np.where(z[key] > 0.6, np.maximum(v, 0.55), v)  # тонкий штрих на светлой ткани не должен темнеть
        col = vb[..., None] * ((1 - se) + se * t)
        m = z[key][..., None]
        srgb = srgb * (1 - m) + col * m
    return srgb * 255


def swatch(rgb, mask):
    w = mask > 0.7
    px = rgb[w].astype(np.float64)
    if len(px) < 30:
        return (0, 0, 0)
    L = luma(px)
    lo, hi = np.percentile(L, 70), np.percentile(L, 97)
    return tuple(int(c) for c in px[(L >= lo) & (L <= hi)].mean(0))


def hexc(c):
    return '#%02x%02x%02x' % tuple(int(max(0, min(255, x))) for x in c)


# ---------------------------------------------------------------------------------------------------------------
# Варианты. Цвет — как освещённая часть зоны выглядит на экране. shared — общие для основной окраски и Option.

RED = [
    {'key': 'red_1_blood', 'title': '1. Кровавый гром',
     'note': 'чёрное кимоно, алые обмотки и пояс; Option — костяное кимоно, чёрные обмотки',
     'lightning': '#ff1a0a',
     'shared': {'hood': '#2a2a2c', 'band': '#8c1010', 'piping': '#c01818', 'hat': '#5a4a36'},
     'main': {'kimono': '#2c2c2e', 'wraps': '#a01212'},
     'option': {'kimono': '#cfc6b4', 'wraps': '#262628'}},
    {'key': 'red_2_white', 'title': '2. Белое и алое',
     'note': 'белое кимоно, алый пояс и ворот, чёрный капюшон; Option — алое кимоно, белые обмотки',
     'lightning': '#ff2010',
     'shared': {'hood': '#202022', 'band': '#9a1212', 'piping': '#1c1c1e', 'hat': '#b49a64'},
     'main': {'kimono': '#e2e0dc', 'wraps': '#9c1414'},
     'option': {'kimono': '#8e1212', 'wraps': '#d8d6d0'}},
    {'key': 'red_3_ash', 'title': '3. Пепел и кровь',
     'note': 'пепельное кимоно, чёрный пояс, тёмно-красные обмотки; Option — графит и кость',
     'lightning': '#ff2a12',
     'shared': {'hood': '#1e1e20', 'band': '#1a1a1c', 'piping': '#8a1010', 'hat': '#4a3e30'},
     'main': {'kimono': '#7c7c7a', 'wraps': '#6e0c0c'},
     'option': {'kimono': '#38383a', 'wraps': '#c8bea8'}},
    {'key': 'red_4_crimson', 'title': '4. Багровый монах',
     'note': 'бордовое кимоно, чёрные пояс и обмотки, тёмная шляпа; Option — чёрное кимоно, бордовые обмотки',
     'lightning': '#ff1408',
     'shared': {'hood': '#1c1a1a', 'band': '#161616', 'piping': '#b08a3c', 'hat': '#2e2620'},
     'main': {'kimono': '#6a1418', 'wraps': '#1e1e20'},
     'option': {'kimono': '#262628', 'wraps': '#6a1418'}},
]
OTHER = [
    {'key': 'other_1_gold', 'title': '1. Золотой гром',
     'note': 'молнии золотые; индиго и золото; Option — белое кимоно, индиговые обмотки',
     'lightning': '#ffc21a',
     'shared': {'hood': '#1c1e26', 'band': '#16182a', 'piping': '#c8a040', 'hat': '#b49a64'},
     'main': {'kimono': '#222a4a', 'wraps': '#b88c2a'},
     'option': {'kimono': '#e0ddd4', 'wraps': '#222a4a'}},
    {'key': 'other_2_jade', 'title': '2. Нефритовый шторм',
     'note': 'молнии изумрудные; тёмно-зелёное кимоно, нефритовые обмотки; Option — кость и зелень',
     'lightning': '#20ff70',
     'shared': {'hood': '#1a1e1c', 'band': '#141816', 'piping': '#2e8a58', 'hat': '#8a8458'},
     'main': {'kimono': '#24382e', 'wraps': '#2e8a5a'},
     'option': {'kimono': '#d0cab8', 'wraps': '#24382e'}},
    {'key': 'other_3_violet', 'title': '3. Лиловая буря',
     'note': 'молнии пурпурные; чёрное кимоно, фиолетовые пояс и обмотки; Option — серое и фиолетовое',
     'lightning': '#c020ff',
     'shared': {'hood': '#1c1a20', 'band': '#3c1458', 'piping': '#8a40c0', 'hat': '#3a3040'},
     'main': {'kimono': '#2a2830', 'wraps': '#5a1e88'},
     'option': {'kimono': '#8a8890', 'wraps': '#3c1458'}},
    {'key': 'other_4_white', 'title': '4. Белая гроза',
     'note': 'молнии белые с голубым отливом; грозовое серое кимоно, белые обмотки; Option — чёрное',
     'lightning': '#e8f0ff', 'boost': 0.5,
     'shared': {'hood': '#1e2024', 'band': '#16181c', 'piping': '#c8ccd4', 'hat': '#8c8c88'},
     'main': {'kimono': '#4c5260', 'wraps': '#dcdcdc'},
     'option': {'kimono': '#222326', 'wraps': '#dcdcdc'}},
]

# Выбор пользователя 2026-12-09. Скин 1: основная окраска «Багрового монаха», Option — тёмная из «Пепла и крови»;
# общие зоны (шляпа, капюшон, пояс) — «Багрового монаха». Скин 2: «Лиловая буря» целиком.
FINAL = [
    dict(RED[3], key='final_1_red', title='Скин 1: Багровый монах, Option из «Пепла и крови»',
         note='молнии красные; Option — графитовое кимоно, обмотки цвета кости',
         option=RED[2]['option']),
    dict(OTHER[2], key='final_2_violet', title='Скин 2: Лиловая буря',
         note='молнии пурпурные; чёрное кимоно, фиолетовые пояс и обмотки; Option — серое и фиолетовое'),
]


def tile(rgb, z, var):
    img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    w, h = img.size
    top, bottom = 104, 84
    t = Image.new('RGB', (w, h + top + bottom), (0, 0, 0))
    t.paste(img, (0, top))
    d = ImageDraw.Draw(t)
    d.text((20, 10), var['title'], font=FONT, fill=(255, 255, 255))
    d.text((20, 62), var['note'], font=SMALL, fill=(200, 200, 200))
    d.text((20, top + 10), 'основная', font=SMALL, fill=(230, 230, 230))
    d.text((w - 150, top + 10), 'Option', font=SMALL, fill=(230, 230, 230))
    chips = [('кимоно', swatch(rgb, z['L_kimono'])), ('обмотки', swatch(rgb, z['L_wraps'])),
             ('Option кимоно', swatch(rgb, z['R_kimono'])), ('Option обмотки', swatch(rgb, z['R_wraps'])),
             ('пояс, ворот', hex2rgb(var['shared']['band'])), ('капюшон', hex2rgb(var['shared']['hood'])),
             ('шляпа', swatch(rgb, z['L_hat'])), ('молнии', hex2rgb(var['lightning']))]
    cw = (w - 40) // len(chips)
    for i, (label, col) in enumerate(chips):
        x = 20 + i * cw
        d.rectangle((x, h + top + 14, x + 40, h + top + 54), fill=tuple(int(c) for c in col), outline=(90, 90, 90))
        d.text((x + 48, h + top + 10), label, font=TINY, fill=(220, 220, 220))
        d.text((x + 48, h + top + 38), hexc(col), font=TINY, fill=(150, 150, 150))
    return t


def sheet(tiles, head, name, scale=0.5, cols=2):
    tiles = [t.resize((int(t.width * scale), int(t.height * scale)), Image.LANCZOS) for t in tiles]
    tw, th = tiles[0].size
    gap, top = 14, 60
    rows = (len(tiles) + cols - 1) // cols
    s = Image.new('RGB', (cols * tw + (cols - 1) * gap, top + rows * (th + gap)), (24, 24, 24))
    d = ImageDraw.Draw(s)
    d.text((14, 14), head, font=HEAD, fill=(240, 240, 240))
    for i, t in enumerate(tiles):
        s.paste(t, ((i % cols) * (tw + gap), top + (i // cols) * (th + gap)))
    s.save(os.path.join(HERE, name), quality=90)


def render():
    raw = np.asarray(Image.open(SRC).convert('RGB').crop(CROP)).astype(np.float32)
    z = zones(raw)
    palette = {}
    for group, variants, head, name in (
            ('red', RED, 'Скин 1 — красные молнии. Слева основная окраска, справа Option', 'sheet_red.jpg'),
            ('other', OTHER, 'Скин 2 — свой цвет молний. Слева основная окраска, справа Option', 'sheet_other.jpg')):
        tiles = []
        for var in variants:
            out = paint(raw, z, var)
            t = tile(out, z, var)
            t.save(os.path.join(HERE, var['key'] + '.jpg'), quality=90)
            tiles.append(t)
            palette[var['key']] = {k: var[k] for k in ('title', 'lightning', 'shared', 'main', 'option')}
        sheet(tiles, head, name)
    tiles = []
    for var in FINAL:
        out = paint(raw, z, var)
        tiles.append(tile(out, z, var))
        palette[var['key']] = {k: var[k] for k in ('title', 'lightning', 'shared', 'main', 'option')}
    sheet(tiles, 'Выбранные расцветки. Слева основная окраска, справа Option', 'sheet_final.jpg', cols=1)
    with open(os.path.join(HERE, 'palette.json'), 'w') as f:
        json.dump(palette, f, indent=2, ensure_ascii=False)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'debug':
        img = np.asarray(Image.open(SRC).convert('RGB').crop(CROP)).astype(np.float32)
        debug(img, zones(img), sys.argv[2])
    else:
        render()
