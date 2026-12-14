"""Концепты «Порча Шиннока»: перекраска кадра из игры по зонам костюма и тела.

Кадр — skins/saved/v2-.../ingame_training.jpg, основная окраска «Обсидиан и бронза». Костюм в игре красится
оттенками материалов (множитель альбедо в линейном пространстве), поэтому ткань, кожа и металл здесь
перекрашены тем же способом: новый оттенок делится на установленный. Кристаллы и каменная кожа общие для
основной окраски и Option, их цвет задают текстура и TR_A1_Skin_T1_Crystal_MIC, поэтому они рисуются напрямую.

Запуск из корня репозитория:
    .venv/bin/python heroes/tremor/skins/concepts/shinnok-corruption/paint_concepts.py            # все картинки
    .venv/bin/python heroes/tremor/skins/concepts/shinnok-corruption/paint_concepts.py debug OUT  # карта зон
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
MOD = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
SRC = os.path.join(MOD, 'skins', 'saved', 'v2-obsidian-bronze-main_option-bordo-graphite', 'ingame_training.jpg')
CROP = (430, 150, 1420, 1656)
FONT = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf', 34)
SMALL = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 23)
TINY = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 19)

# Оттенки, которые стоят в игре на кадре (основная окраска v2).
NOW = {'cloth': (0.6, 0.62, 0.68), 'leather': (0.7, 0.72, 0.78), 'trim': (1.11, 0.49, 0.2)}
# Доля пикселя костюма, которую даёт альбедо; остальное — блики и свет неба, на них оттенок не действует.
# У металла блик тоже окрашен альбедо, поэтому доля больше.
SHARE = {'cloth': 0.7, 'leather': 0.7, 'trim': 0.85}

# Координаты кадра целиком, сняты по увеличенной сетке. Контуры чуть шире силуэта: край уточняет refine().
FACE = (888, 358, 40, 66)
HOOD = [(713, 330), (720, 290), (742, 255), (775, 230), (805, 220), (840, 230), (870, 250), (900, 268), (915, 295),
        (925, 340), (925, 400), (905, 440), (860, 455), (800, 468), (745, 462), (718, 440), (710, 390)]
UPPER = [(559, 457), (597, 415), (642, 402), (700, 405), (720, 430), (760, 460), (860, 455), (905, 440), (938, 444),
         (996, 454), (1028, 476), (1045, 530), (990, 560), (978, 640), (968, 700), (958, 760), (995, 795),
         (1018, 840), (1018, 872), (720, 875), (702, 800), (700, 720), (705, 640), (700, 590), (660, 560), (600, 520),
         (560, 500)]
STONE = [[(552, 462), (600, 440), (660, 470), (710, 520), (720, 560), (700, 600), (650, 620), (560, 640),
          (500, 630), (512, 560), (535, 500)],
         [(985, 530), (1030, 520), (1070, 560), (1120, 610), (1160, 660), (1165, 700), (1120, 710), (1070, 700),
          (1020, 690), (990, 640), (980, 580)]]
BELT = [(715, 830), (800, 812), (900, 806), (1000, 818), (1018, 860), (1004, 890), (900, 886), (808, 890), (720, 880)]
# Металл брони — целыми деталями, а не по цвету пикселей: иначе заклёпки и ремни выходят пятнами.
BUCKLE = [(830, 830), (900, 826), (952, 818), (957, 852), (900, 864), (832, 867)]
BANDS = [[(1110, 1294), (1150, 1291), (1200, 1282), (1240, 1271), (1260, 1266), (1263, 1290), (1240, 1299),
          (1200, 1306), (1150, 1313), (1110, 1312)],
         [(1158, 1397), (1200, 1394), (1230, 1384), (1262, 1369), (1265, 1392), (1240, 1403), (1200, 1414),
          (1160, 1417)],
         [(520, 1374), (560, 1384), (600, 1389), (640, 1384), (670, 1371), (671, 1386), (640, 1398), (600, 1403),
          (560, 1401), (520, 1392)]]
FLAP = [(808, 888), (975, 885), (982, 960), (975, 1070), (957, 1126), (868, 1136), (842, 1052), (818, 960)]
BOOTS = [[(528, 1498), (560, 1490), (645, 1500), (655, 1575), (652, 1656), (498, 1656), (500, 1600), (510, 1550)],
         [(1168, 1418), (1220, 1405), (1278, 1418), (1330, 1458), (1372, 1478), (1404, 1508), (1406, 1546),
          (1382, 1568), (1300, 1574), (1228, 1572), (1188, 1552), (1168, 1500)]]
PANTS = [[(645, 868), (705, 866), (812, 884), (815, 1010), (808, 1086), (792, 1122), (782, 1162), (772, 1212),
          (754, 1262), (730, 1252), (707, 1282), (695, 1318), (688, 1345), (510, 1345), (502, 1262), (498, 1200),
          (520, 1140), (532, 1095), (536, 1050), (550, 985), (575, 935), (610, 895)],
         [(977, 878), (1045, 886), (1110, 926), (1172, 976), (1224, 1032), (1258, 1083), (1276, 1140),
          (1270, 1182), (1250, 1214), (1105, 1214), (1052, 1184), (1006, 1124), (980, 1076), (974, 1010),
          (974, 910)]]
THIGH = [(560, 935), (640, 895), (730, 880), (760, 895), (700, 935), (620, 985), (560, 1060), (535, 1050), (540, 990)]
SHINS = [[(510, 1342), (690, 1342), (687, 1352), (672, 1400), (662, 1460), (645, 1500), (535, 1500), (538, 1460),
          (520, 1400), (514, 1350)],
         [(1112, 1210), (1255, 1210), (1272, 1300), (1278, 1350), (1273, 1420), (1168, 1420), (1128, 1376),
          (1122, 1300)]]


def smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def to_img(a):
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))


def blur(a, r):
    return np.asarray(to_img(a).filter(ImageFilter.GaussianBlur(r)), np.float32) / 255.0


def fblur(a, r):
    """Гаусс без округления до 8 бит: тонкие перепады яркости кристалла в 8 битах теряются."""
    k = int(np.ceil(r * 3))
    x = np.arange(-k, k + 1, dtype=np.float32)
    g = np.exp(-x * x / (2 * r * r))
    g /= g.sum()
    p = np.pad(a.astype(np.float32), k, mode='edge')
    p = sum(g[i] * p[:, i:i + p.shape[1] - 2 * k] for i in range(2 * k + 1))
    return sum(g[i] * p[i:i + p.shape[0] - 2 * k, :] for i in range(2 * k + 1))


def erode(a, r):
    return np.asarray(to_img(a).filter(ImageFilter.MinFilter(2 * r + 1)), np.float32) / 255.0


def dilate(a, r):
    return np.asarray(to_img(a).filter(ImageFilter.MaxFilter(2 * r + 1)), np.float32) / 255.0


def poly(size, polys):
    m = Image.new('L', size, 0)
    d = ImageDraw.Draw(m)
    for pts in polys:
        d.polygon([(x - CROP[0], y - CROP[1]) for x, y in pts], fill=255)
    return np.asarray(m, np.float32) / 255.0


def hsv(rgb):
    x = rgb / 255.0
    mx, mn = x.max(-1), x.min(-1)
    s = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-4), 0)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    hue = (np.degrees(np.arctan2(np.sqrt(3) * (g - b), 2 * r - g - b)) + 360) % 360
    return hue, s, mx


def refine(rgb, rough, r=12):
    """Край силуэта по цвету: в полосе ±r у контура пиксель идёт туда, на чьё среднее (костюм или фон) похож."""
    inner, outer = erode(rough, r), 1 - dilate(rough, r)
    x = rgb / 255.0

    def local_mean(m):
        w = blur(m, 18)[..., None]
        return np.stack([blur(x[..., c] * m, 18) for c in range(3)], -1) / np.maximum(w, 1e-3)

    d_fg = np.linalg.norm(x - local_mean(inner), axis=-1)
    d_bg = np.linalg.norm(x - local_mean(outer), axis=-1)
    p = smooth(0.4, 0.6, d_bg / (d_fg + d_bg + 1e-4))
    band = (1 - inner) * (1 - outer)
    return np.clip(inner + band * p, 0, 1)


def zones(rgb):
    h, w = rgb.shape[:2]
    size = (w, h)
    hue, s, v = hsv(rgb)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    xs += CROP[0]
    ys += CROP[1]
    face = (((xs - FACE[0]) / FACE[2]) ** 2 + ((ys - FACE[1]) / FACE[3]) ** 2 < 1).astype(np.float32)
    # Кристалл — насыщенный красный; фон кадра серый и голубой, красного в нём нет.
    red = (((hue < 25) | (hue > 330)) & (s > 0.4) & (v > 0.04) & (ys < 1000)).astype(np.float32)
    patch = smooth(0.3, 0.55, blur(red, 7))
    # Тёмные впадины кристалла тусклее и темнее, но всё ещё красноватые: внутри пятна берём и их.
    # Блики на кристалле почти бесцветные, поэтому красного в окрестности мало: окрестность берём шире.
    reddish = (((hue < 40) | (hue > 300)) & (s > 0.07)) | (v < 0.06)
    crystal = np.clip(np.maximum(red * patch * 1.15, reddish * smooth(0.18, 0.35, blur(red, 10))), 0, 1)
    # Брызги крови — мелкие красные точки вне крупных пятен кристалла.
    splatter = np.clip(red - crystal, 0, 1)
    bands = poly(size, BANDS)
    # Красные камни на ремнях голеней: в «Порче» они светятся цветом свечения кристаллов. Сам ремень бронзовый,
    # тоже тёплый, но заметно тусклее камня.
    gem = bands * (((hue < 15) | (hue > 335)) & (s > 0.38) & (v > 0.3)).astype(np.float32)
    gem = np.clip(blur(gem, 1.0) * 1.8, 0, 1) * bands
    union = np.clip(sum(poly(size, p) for p in ([HOOD], [UPPER], STONE, [BELT], [FLAP], BOOTS, PANTS, [THIGH], SHINS)),
                    0, 1)
    # Уточнение только срезает лишнее внутри контура: за контуром ничего не перекрашивается.
    sil = union * refine(rgb, union)
    # Порог по яркости — после closing: тёмные вмятины и брызги внутри камня тоже камень, их закрасит clean_frame.
    v_closed = erode(dilate(v, 3), 3)
    stone = poly(size, STONE) * sil * smooth(0.13, 0.22, v_closed) * (1 - crystal)
    hood = poly(size, [HOOD]) * (1 - face)
    pants = poly(size, PANTS) * (1 - poly(size, [THIGH]))
    cloth = np.clip(hood + pants, 0, 1) * sil
    trim_area = np.clip(poly(size, [BUCKLE]) + poly(size, [FLAP]) + poly(size, BOOTS) + bands, 0, 1) * (1 - cloth)
    leather_area = np.clip(poly(size, [UPPER]) + poly(size, [BELT]) + poly(size, [THIGH]) + poly(size, SHINS)
                           + poly(size, STONE), 0, 1)
    leather = leather_area * sil * (1 - trim_area) * (1 - cloth) * (1 - face)
    trim = trim_area * sil * (1 - face)
    keep = (1 - crystal) * (1 - gem)
    # Кровь «Кровавого кристалла» на броне, костюме и камне: брызги, тёмно-красные точки и потёки. В новом скине
    # текстура будет без неё, поэтому здесь она закрашивается по соседним пикселям (clean_frame).
    # Бронза брони тоже тёплая (оттенок 8–20°, насыщенность 0.2–0.35); кровь краснее и насыщеннее.
    blood = (((hue < 15) | (hue > 335)) & (s > 0.45) & (v < 0.4)).astype(np.float32) * sil * (1 - crystal) * (1 - gem)
    stone_area = poly(size, STONE) * sil * (1 - crystal)
    return {
        'crystal': blur(crystal, 0.8),
        'blood': np.clip(blur(dilate(np.clip(blood + splatter, 0, 1), 1), 1.0) * 1.5, 0, 1),
        'stone_area': blur(stone_area, 1.0),
        'gem': gem,
        'stone': blur(stone, 1.0),
        'cloth': blur(cloth * keep, 0.8),
        'trim': blur(trim * keep, 0.8),
        'leather': blur(leather * (1 - stone) * keep, 0.8),
        'v': v, 'ys': ys, 'xs': xs,
    }


def morph(rgb, first, second, size):
    """Морфология по каналам: closing (max, потом min) убирает тёмные пятна, opening (min, потом max) — светлые."""
    img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    return np.asarray(img.filter(first(size)).filter(second(size)), np.float32)


def inpaint(img, m, r):
    """Залить пятно средним по соседям вне пятна (нормированная свёртка): closing оставлял на месте крупных
    капель серые дыры."""
    keep = 1 - m
    den = np.maximum(fblur(keep, r), 1e-3)
    fill = np.stack([fblur(img[..., c] * keep, r) / den for c in range(3)], -1)
    return img * keep[..., None] + fill * m[..., None]


def clean_frame(raw, z):
    """Убрать с кадра следы «Кровавого кристалла» на броне и камне: кровь, тёмные вмятины, царапины."""
    img = raw.copy()
    lum = lambda a: a[..., 0] * 0.2126 + a[..., 1] * 0.7152 + a[..., 2] * 0.0722
    # На броне кровь закрывается closing: заливка замыливала заклёпки и швы наплечников.
    closed = morph(img, ImageFilter.MaxFilter, ImageFilter.MinFilter, 5)
    m = (z['blood'] * (1 - z['stone']))[..., None]
    img = img * (1 - m) + closed * m
    # Камень однородный, его можно заливать: кровь, порезы и вмятины — тёмные точки темнее камня вокруг.
    closed7 = morph(img, ImageFilter.MaxFilter, ImageFilter.MinFilter, 7)
    dark = smooth(0.85, 0.6, lum(img) / np.maximum(lum(closed7), 1.0))
    spots = np.clip(np.maximum(z['blood'], dilate(dark, 1)) * 1.3, 0, 1) * z['stone']
    img = inpaint(img, blur(spots, 0.8), 4.0)
    # Царапины на коже и металле — светлые линии в 1–2 пикселя; настоящие блики шире и остаются.
    opened = morph(img, ImageFilter.MinFilter, ImageFilter.MaxFilter, 3)
    armor = np.clip(z['leather'] + z['trim'], 0, 1)
    scratch = (smooth(6, 20, lum(img) - lum(opened)) * armor * 0.8)[..., None]
    return img * (1 - scratch) + opened * scratch


def debug(rgb, z, path):
    dbg = rgb * 0.3
    for part, c in (('crystal', (255, 40, 40)), ('blood', (255, 220, 0)), ('stone', (0, 255, 0)),
                    ('cloth', (0, 160, 255)), ('leather', (255, 140, 0)), ('trim', (255, 255, 255))):
        m = z[part][..., None] * 0.8
        dbg = dbg * (1 - m) + np.array(c, np.float32) * m
    Image.fromarray(dbg.astype(np.uint8)).save(path, quality=88)


# ---------------------------------------------------------------------------------------------------------------
# Тело: кристаллы и каменная кожа. Общее для основной окраски и Option.

def ramp(t, stops):
    stops = np.array(stops, np.float32)
    lo = stops[0] + (stops[1] - stops[0]) * np.clip(t * 2, 0, 1)[..., None]
    hi = stops[1] + (stops[2] - stops[1]) * np.clip(t * 2 - 1, 0, 1)[..., None]
    return np.where((t < 0.5)[..., None], lo, hi)


def put(out, m, col):
    return out * (1 - m[..., None]) + np.clip(col, 0, 255) * m[..., None]


BODIES = {
    # Тёмно-зелёный нефрит амулета Шиннока, ядовито-зелёное свечение в трещинах.
    'jade': {'crystal': [(3, 8, 5), (12, 58, 36), (90, 205, 130)], 'glow': (120, 255, 80),
             'stone': (0.78, 0.84, 0.78), 'stone_gain': 0.9},
    # Тёмный аметист с ядовито-зелёными прожилками.
    'amethyst': {'crystal': [(8, 4, 12), (62, 20, 98), (180, 125, 230)], 'glow': (125, 255, 50),
                 'stone': (0.8, 0.75, 0.88), 'stone_gain': 0.9},
    # Чёрный обсидиан, кислотно-жёлто-зелёные трещины; камень кожи — старая кость.
    'obsidian': {'crystal': [(4, 4, 5), (24, 25, 28), (105, 110, 118)], 'glow': (200, 255, 60),
                 'stone': (1.0, 0.92, 0.74), 'stone_gain': 1.0},
    # Ревенант: выжженный пепельный кварц с призрачно-мятным свечением; камень кожи — тёмный уголь.
    'revenant': {'crystal': [(22, 23, 23), (98, 102, 100), (205, 212, 208)], 'glow': (110, 255, 170),
                 'stone': (0.55, 0.56, 0.58), 'stone_gain': 0.7},
}


def paint_body(rgb, z, body):
    out = rgb.copy()
    lum = rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722
    # Камень: тон по яркости оригинала. Нарисованные поверх жилы порчи выходили одиночными штрихами и
    # читались как дефект текстуры, поэтому камень без них.
    out = put(out, z['stone'], lum[..., None] * np.array(body['stone'], np.float32) * body['stone_gain'])
    # Кристалл раскладывается на три слоя оригинала, чтобы сохранить его рисунок. Бесцветная часть (минимум
    # по каналам) — блики и отражения, они остаются бесцветными. Красная часть без тонких линий — грани, они
    # получают цвет нового кристалла. Тонкие яркие линии (top-hat: opening стирает их, разница — они) —
    # трещины Pmsk.G, они светятся. Порог по яркости или high-pass здесь рвал линии в пятна и съедал грани.
    x = rgb / 255.0
    mn = x.min(-1)
    red = np.clip(x[..., 0] - mn, 0, 1)
    opened = to_img(red).filter(ImageFilter.MinFilter(5)).filter(ImageFilter.MaxFilter(5))
    opened = np.minimum(fblur(np.asarray(opened, np.float32) / 255.0, 1.0), red)
    line = np.clip(red - opened - 0.015, 0, 1)
    stops = body['crystal']
    col = ramp(np.clip(opened / 0.3, 0, 1) ** 1.3, stops)
    tint = np.array(stops[2], np.float32) / max(stops[2])
    # Степень делает стекло стекляннее: серая дымка в тёмном уходит, яркие блики становятся резче.
    spec = 255 * mn ** 1.4 * 1.6
    g = np.array(body['glow'], np.float32)
    ls = np.clip(line * 5.0, 0, 1)
    halo = np.clip(fblur(ls, 3.0) * 1.3, 0, 1)
    col = (col + spec[..., None] * (0.5 + 0.5 * tint)) * (1 - ls[..., None] * 0.85)
    col = col + g * ls[..., None] + g * 0.35 * halo[..., None]
    out = put(out, z['crystal'], col)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Костюм: оттенки материалов, как их задаёт игра.

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def luma(c):
    c = np.asarray(c, np.float32)
    return c[..., 0] * LUMA[0] + c[..., 1] * LUMA[1] + c[..., 2] * LUMA[2]


# Какую долю цвета детали взять из оттенка, а не из кадра. На кадре кожа и металл несут красно-бурый налёт
# «Кровавого кристалла» (его текстура тёплая, плюс кровь на броне) и голубые отражения комнаты; если только
# умножать на отношение оттенков, этот налёт остаётся пятнами, и броня выглядит сломанной. Поэтому цвет кожи
# и металла берётся из оттенка, а из кадра — яркость, то есть рельеф, складки и блики.
CHROMA = {'cloth': 0.5, 'leather': 0.9, 'trim': 0.9}


def paint_costume(rgb, z, tints):
    lin = (rgb / 255.0) ** 2.2
    out = lin.copy()
    for part in ('cloth', 'leather', 'trim'):
        if part not in tints:
            continue
        new, now = np.array(tints[part], np.float32), np.array(NOW[part], np.float32)
        gain = 1 - SHARE[part] + SHARE[part] * new / now
        bright = luma(lin)[..., None] * (1 - SHARE[part] + SHARE[part] * luma(new) / luma(now))
        c = CHROMA[part]
        col = (1 - c) * lin * gain + c * bright * new / luma(new)
        m = z[part][..., None]
        out = out * (1 - m) + col * m
    return np.clip(out, 0, 1) ** (1 / 2.2) * 255


def paint_gems(rgb, z, body):
    """Камни на ремнях голеней светятся цветом свечения кристаллов, с ореолом на металле вокруг."""
    g = np.array(body['glow'], np.float32)
    v = z['v'][..., None]
    out = put(rgb, z['gem'], g * np.clip(0.45 + 1.2 * v, 0, 1))
    halo = np.clip(blur(z['gem'], 4) * 1.5 - z['gem'], 0, 1)[..., None] * 0.35
    return np.clip(out + halo * g, 0, 255)


def swatch(rgb, mask):
    """Цвет зоны, каким он читается на экране: среднее по освещённой части, без самых ярких бликов."""
    w = mask > 0.8
    px = rgb[w].astype(np.float64)
    if len(px) < 50:
        return (0, 0, 0)
    lum = luma(px)
    lo, hi = np.percentile(lum, 70), np.percentile(lum, 97)
    sel = px[(lum >= lo) & (lum <= hi)]
    return tuple(int(c) for c in sel.mean(0))


def hexc(c):
    return '#%02x%02x%02x' % tuple(int(max(0, min(255, x))) for x in c)


# ---------------------------------------------------------------------------------------------------------------
# Варианты. Оттенки — то, что пойдёт в PRIMARY_AlbedoTint материалов (линейные множители, 1.0 = текстура как есть).

OLD_GOLD = (1.35, 0.95, 0.32)
MAIN = [
    {'key': 'main_1_jade', 'title': '1. Нефритовый яд', 'note': 'зелёный нефрит амулета, чёрная ткань, старое золото',
     'body': 'jade', 'tints': {'cloth': (0.42, 0.5, 0.45), 'leather': (0.5, 0.58, 0.52), 'trim': OLD_GOLD}},
    {'key': 'main_2_amethyst', 'title': '2. Аметист и яд', 'note': 'тёмный аметист, зелёные прожилки, тёмная сталь',
     'body': 'amethyst', 'tints': {'cloth': (0.75, 0.55, 1.0), 'leather': (0.6, 0.58, 0.72),
                                   'trim': (0.8, 0.82, 0.95)}},
    {'key': 'main_3_obsidian', 'title': '3. Обсидиан и кость', 'note': 'чёрный кристалл, кислотные трещины, костяной камень',
     'body': 'obsidian', 'tints': {'cloth': (0.32, 0.32, 0.34), 'leather': (0.55, 0.5, 0.45), 'trim': OLD_GOLD}},
    {'key': 'main_4_revenant', 'title': '4. Ревенант', 'note': 'пепельный кварц, призрачное свечение, мох и патина',
     'body': 'revenant', 'tints': {'cloth': (0.75, 0.9, 0.45), 'leather': (0.5, 0.45, 0.38),
                                   'trim': (0.42, 1.05, 0.8)}},
]
OPTION = [
    {'key': 'option_1_emerald', 'title': 'A. Изумрудный жрец', 'note': 'густо-зелёная ткань, чёрная кожа, золото',
     'tints': {'cloth': (0.12, 1.3, 0.5), 'leather': (0.4, 0.42, 0.4), 'trim': OLD_GOLD}},
    {'key': 'option_2_purple', 'title': 'B. Пурпур Преисподней', 'note': 'фиолетовая ткань, графит, кость',
     'tints': {'cloth': (1.3, 0.16, 2.2), 'leather': (0.55, 0.55, 0.66), 'trim': (2.6, 2.3, 1.6)}},
    {'key': 'option_3_shroud', 'title': 'C. Саван', 'note': 'ткань цвета старой кости, бурая кожа, золото',
     'tints': {'cloth': (13.0, 12.0, 9.0), 'leather': (0.8, 0.58, 0.42), 'trim': OLD_GOLD}},
    {'key': 'option_4_ash', 'title': 'D. Пепел и ржавчина', 'note': 'пепельная ткань, ржавая кожа, чёрное железо',
     'tints': {'cloth': (4.5, 4.7, 5.0), 'leather': (1.35, 0.55, 0.28), 'trim': (0.35, 0.37, 0.42)}},
]
OPTION_BODY = 'jade'  # тело в игре общее; на общем листе Option показан на теле варианта 1
OPTION_ON = ['main_2_amethyst', 'main_3_obsidian']  # отдельный лист: Option на телах этих вариантов


def tile(rgb, title, note, chips):
    """Плитка: подпись сверху, полоса образцов цвета снизу."""
    img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    w, h = img.size
    top, bottom = 92, 74
    t = Image.new('RGB', (w, h + top + bottom), (0, 0, 0))
    t.paste(img, (0, top))
    d = ImageDraw.Draw(t)
    d.text((18, 10), title, font=FONT, fill=(255, 255, 255))
    d.text((18, 54), note, font=SMALL, fill=(200, 200, 200))
    cw = (w - 18 * 2) // len(chips)
    for i, (label, col) in enumerate(chips):
        x = 18 + i * cw
        d.rectangle((x, h + top + 10, x + 34, h + top + 44), fill=tuple(int(c) for c in col), outline=(90, 90, 90))
        d.text((x + 42, h + top + 8), label, font=TINY, fill=(220, 220, 220))
        d.text((x + 42, h + top + 32), hexc(col), font=TINY, fill=(150, 150, 150))
    return t


def render():
    raw = np.asarray(Image.open(SRC).convert('RGB').crop(CROP)).astype(np.float32)
    z = zones(raw)
    base = clean_frame(raw, z)
    bodies = {k: paint_body(base, z, b) for k, b in BODIES.items()}
    palette, painted = {}, {}
    tiles = {'main': [], 'option': []}
    for group, variants in (('main', MAIN), ('option', OPTION)):
        for var in variants:
            body_key = var.get('body', OPTION_BODY)
            body = BODIES[body_key]
            out = paint_gems(paint_costume(bodies[body_key], z, var['tints']), z, body)
            painted[var['key']] = out
            chips = [('ткань', swatch(out, z['cloth'])), ('кожа', swatch(out, z['leather'])),
                     ('металл', swatch(out, z['trim']))]
            if group == 'main':
                chips += [('кристалл', body['crystal'][1]), ('свечение', body['glow'])]
            else:
                chips += [('тело', body['crystal'][1])]
            note = var['note'] if group == 'main' else var['note']
            t = tile(out, var['title'], note, chips)
            t.save(os.path.join(HERE, var['key'] + '.jpg'), quality=90)
            tiles[group].append(t)
            palette[var['key']] = {
                'title': var['title'], 'body': body_key,
                'tints': {k: list(v) for k, v in var['tints'].items()},
                'screen_hex': {name: hexc(c) for name, c in chips},
            }
    with open(os.path.join(HERE, 'palette.json'), 'w') as f:
        json.dump({'bodies': BODIES, 'variants': palette}, f, indent=2, ensure_ascii=False)
    sheet([tiles['main'], tiles['option']],
          ['Основная окраска — тело и костюм целиком',
           'Option — только ткань, кожа и металл (тело в игре общее; здесь — как в варианте 1)'], 'sheet.jpg')
    # Option на телах вариантов, которые понравились: тело в игре общее, поэтому Option смотрим на нём.
    rows, heads = [], []
    for main_key in OPTION_ON:
        var = next(m for m in MAIN if m['key'] == main_key)
        body = BODIES[var['body']]
        row = [tiles['main'][MAIN.index(var)]]
        for opt in OPTION:
            out = paint_gems(paint_costume(bodies[var['body']], z, opt['tints']), z, body)
            chips = [('ткань', swatch(out, z['cloth'])), ('кожа', swatch(out, z['leather'])),
                     ('металл', swatch(out, z['trim']))]
            row.append(tile(out, opt['title'], opt['note'], chips))
        rows.append(row)
        heads.append(f'{var["title"]}: слева основная, дальше Option A–D на том же теле')
    sheet(rows, heads, 'sheet_option_on_2_3.jpg')
    closeup(raw, [(MAIN[[m['key'] for m in MAIN].index(k)]['title'], painted[k]) for k in OPTION_ON])


# Участки крупного плана в координатах кадра: грудь с левым плечом, правое предплечье, пояс со щитком.
CLOSEUPS = [(510, 410, 990, 850), (1080, 540, 1320, 980), (700, 790, 1030, 1150)]


def closeup(raw, variants, scale=1.5):
    """Крупный план 1.5×: в первой строке кадр из игры («Кровавый кристалл»), ниже варианты, те же участки."""
    rows = [('Сейчас в игре: Кровавый кристалл', raw)] + variants
    boxes = [(x0 - CROP[0], y0 - CROP[1], x1 - CROP[0], y1 - CROP[1]) for x0, y0, x1, y1 in CLOSEUPS]
    gap, head = 12, 46
    ws = [int((b[2] - b[0]) * scale) for b in boxes]
    rh = int(max(b[3] - b[1] for b in boxes) * scale)
    s = Image.new('RGB', (sum(ws) + gap * (len(ws) - 1), len(rows) * (head + rh + gap)), (24, 24, 24))
    d = ImageDraw.Draw(s)
    for r, (title, rgb) in enumerate(rows):
        y = r * (head + rh + gap)
        d.text((10, y + 10), title, font=SMALL, fill=(235, 235, 235))
        img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
        x = 0
        for b, w in zip(boxes, ws):
            part = img.crop(b)
            s.paste(part.resize((w, int(part.height * scale)), Image.LANCZOS), (x, y + head))
            x += w + gap
    s.save(os.path.join(HERE, 'closeup.jpg'), quality=92)


def sheet(rows, heads, name, scale=0.5):
    rows = [[t.resize((int(t.width * scale), int(t.height * scale)), Image.LANCZOS) for t in r] for r in rows]
    tw, th = rows[0][0].size
    gap, head = 12, 64
    cols = max(len(r) for r in rows)
    W = cols * tw + (cols - 1) * gap
    H = len(rows) * (th + head) + gap
    s = Image.new('RGB', (W, H), (24, 24, 24))
    d = ImageDraw.Draw(s)
    y = 0
    for row, text in zip(rows, heads):
        d.text((12, y + 16), text, font=SMALL, fill=(235, 235, 235))
        y += head
        for i, t in enumerate(row):
            s.paste(t, (i * (tw + gap), y))
        y += th + gap
    s.save(os.path.join(HERE, name), quality=90)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'debug':
        img = np.asarray(Image.open(SRC).convert('RGB').crop(CROP)).astype(np.float32)
        debug(img, zones(img), sys.argv[2])
    else:
        render()
