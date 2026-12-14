"""Поножи «Набора 1» (эскиз: img/set1_sheet.jpg, предмет 3; gear_sketch.shin_guard).

Три продольные тёмно-синие пластины спереди голени с ложбинами между ними, сзади — гладкая подложка; всё это
стянуто двумя поперечными соломенными шнурами с узлами. Витки обмотки убраны в вершинах (точки легли на гладкую
поверхность + BACK_LIFT см, пластины выше ещё на plate_lift) и в текстурах. У колена и щиколотки остаётся полоса
родной обмотки. Привязка к костям не меняется. Обе голени смотрят в одни точки атласа (зеркально): узел шнура
на второй ноге — зеркально, тоже снаружи.

build(out, base, alt_trim=False): при alt_trim шнуры и узлы уходят в запасной слой материала — A = 255 в
Raiden_B_Pmsk, остальное как в обычной сборке (проба, в игре не проверено).

Запуск: ../../../../.venv/bin/python gear_shins.py  ->  build/items/shins/CHAR_Raiden_B.xxx (и alt/),
build/items/shins/shins.png, img/set1_shins_build.jpg
"""
import functools
import os
import sys

import numpy as np

import gear_lib as gl
import gear_wraps as gw
from mkx_package import Package

KEY = 'shins'
OUT = os.path.join(gl.BUILD, 'items', KEY, gl.CHAR)
OUT_ALT = os.path.join(gl.BUILD, 'items', KEY, 'alt', gl.CHAR)
SHEET = os.path.join(gl.IMG, f'set1_{KEY}_build.jpg')

# форма, см (s — вдоль голени от колена вниз, a — по окружности от передней линии, плюс — наружу)
BAND_KNEE = 2.0       # родная обмотка между краем штанины и поножем
BAND_ANKLE = 1.8      # родная обмотка между поножем и таби
RAMP = 0.8            # на этой длине от края зоны понож поднимается с витков
BACK_LIFT = 0.4       # гладкая подложка над гладкой поверхностью витков (вершины витков были на ±0,5 от неё)
PLATE_W_TOP, PLATE_W_BOTTOM = 7.0, 5.6        # ширина пластины у колена и у щиколотки
GROOVE_W = 0.6        # ложбина между пластинами
PLATE_END = 0.5       # от краёв зоны до концов пластин
PLATE_TIP = 1.8       # нижний конец пластины заострён: середина ниже краёв на столько
PLATE_GEO_H = 0.30    # пластина над подложкой в вершинах ...
PLATE_GEO_BULGE = 0.25  # ... и выпуклость посередине пластины
PLATE_GEO_EDGE = 0.7  # на этой ширине от края пластина поднимается (вершины реже 1,5 см — край мягкий)
PLATE_TEX_H = 0.22    # в карте нормалей: высота фаски пластины ...
PLATE_BEVEL = 0.35    # ... и её ширина
CORD_AT = (0.22, 0.72)  # шнуры: доли длины зоны от колена (как на эскизе)
CORD_W = 0.62
KNOT_A = 1.1          # узел — чуть наружу от передней линии
KNOT_W, KNOT_H = 0.75, 0.6    # полуширина (по окружности) и полувысота узла
KNOT_RISE = 0.35
TAIL_L, TAIL_W, TAIL_SPREAD = 1.5, 0.34, 0.45  # концы шнура под узлом: длина, ширина, развод внизу
GRAIN_H = 0.006

# цвет (Diff, 0..255) и затенение (A у Diff)
NAVY = (36, 44, 64)             # боковые пластины (эскиз: NAVY)
NAVY_HI = (46, 56, 80)          # средняя пластина светлее (эскиз: NAVY_HI)
BACKING = (27, 33, 48)          # подложка сзади и в ложбинах
EDGE_LIGHT = 1.45               # светлая кромка пластины (эскиз: светлая линия вдоль края)
GROOVE_DARK = 0.55
MOTTLE = 0.10
STRAW_GAIN = 2.6                # как кант наруча
KNOT_GAIN = 2.3
AO_BACK, AO_PLATE, AO_CORD = 190, 212, 228
AO_GROOVE, AO_SHADOW = 120, 0.35
NOT_PLATE = 2


@functools.lru_cache(maxsize=None)
def limb():
    return gw.find_limb(gl.Edit.load(gl.ORIG, gl.BODY), 'shin')


def zone(lb=None):
    """(s0, s1): участок поножа вдоль голени, см от кости колена."""
    lb = lb or limb()
    return lb.hem[0] + BAND_KNEE, lb.hem[1] - BAND_ANKLE


def inside(s, a):
    s0, s1 = zone()
    return (s >= s0) & (s <= s1)


def fade(s):
    s0, s1 = zone()
    return gw.smoothstep((s - s0) / RAMP) * gw.smoothstep((s1 - s) / RAMP)


def _width(s):
    s0, s1 = zone()
    t = np.clip((np.asarray(s, 'f8') - s0) / (s1 - s0), 0, 1)
    return PLATE_W_TOP + (PLATE_W_BOTTOM - PLATE_W_TOP) * t


def plate_center(k, s):
    """Середина пластины k (-1, 0, 1) по окружности, см."""
    return k * (_width(s) + GROOVE_W)


def _plate(s, a):
    """(номер пластины -1/0/1, поперёк пластины -1..1, см до края пластины; отрицательно — снаружи)."""
    s, a = np.asarray(s, 'f8'), np.asarray(a, 'f8')
    W = _width(s)
    k = np.clip(np.round(a / (W + GROOVE_W)), -1, 1)
    x = (a - k * (W + GROOVE_W)) / (W / 2)
    s0, s1 = zone()
    top = s - (s0 + PLATE_END)
    bottom = (s1 - PLATE_END - PLATE_TIP * np.abs(x) - s) / np.sqrt(1 + (PLATE_TIP / (W / 2)) ** 2)
    edge = np.minimum(np.minimum((1 - np.abs(x)) * W / 2, top), bottom)
    return k.astype(int), x, edge


def which_plate(s, a):
    k, _, edge = _plate(s, a)
    return np.where(edge > 0, k, NOT_PLATE)


def plate_lift(s, a):
    """Подъём пластин над подложкой в вершинах, см (0 вне пластин)."""
    _, x, edge = _plate(s, a)
    return (PLATE_GEO_H + PLATE_GEO_BULGE * (1 - np.clip(x, -1, 1) ** 2)) * gw.smoothstep(edge / PLATE_GEO_EDGE)


def lift(s, a):
    return BACK_LIFT + plate_lift(s, a)


def _cords():
    s0, s1 = zone()
    return [s0 + f * (s1 - s0) for f in CORD_AT]


def _cover(dist_inside, aa):
    return np.clip(dist_inside / np.maximum(aa, 1e-6) + 0.5, 0, 1)


def _segment(s, a, p, q):
    e = np.asarray(q, 'f8') - p
    t = np.clip(((s - p[0]) * e[0] + (a - p[1]) * e[1]) / (e @ e), 0, 1)
    return np.hypot(s - p[0] - t * e[0], a - p[1] - t * e[1]), t * np.hypot(*e)


def _ties(s, a, aa):
    """Шнуры, узлы и концы: (покрытие, тон, высота, расстояние до ближайшего шнура)."""
    cov, tone, h = np.zeros(len(s)), np.ones(len(s)), np.zeros(len(s))
    near = np.full(len(s), np.inf)

    def put(c, t, hh):
        nonlocal cov, tone, h
        top = c >= cov
        tone, h, cov = np.where(top, t, tone), np.where(top, hh, h), np.maximum(cov, c)

    for sc in _cords():
        c, t, hh = gw.rope(s - sc, a, CORD_W, aa)
        put(c, t, hh)
        near = np.minimum(near, np.abs(s - sc) - CORD_W / 2)
        for side in (-1, 1):
            p = np.array([sc + KNOT_H * 0.6, KNOT_A + side * 0.22])
            q = np.array([sc + KNOT_H + TAIL_L, KNOT_A + side * TAIL_SPREAD])
            d, al = _segment(s, a, p, q)
            c, t, hh = gw.rope(d, al, TAIL_W * (1 - 0.3 * al / TAIL_L), aa)
            put(c, t * 0.92, hh)
        u, v = (a - KNOT_A) / KNOT_W, (s - sc) / KNOT_H
        rr = (np.abs(u) ** 4 + np.abs(v) ** 4) ** 0.25
        c = _cover((1 - rr) * min(KNOT_W, KNOT_H), aa)
        # пряди узла идут поперёк шнура
        _, t, _ = gw.rope(a - KNOT_A, s - sc, 2 * KNOT_W, aa)
        put(c, t * KNOT_GAIN / STRAW_GAIN, KNOT_RISE * np.sqrt(np.clip(1 - rr ** 2, 0, 1)))
    return cov, tone, h, near


def _mix(base, top, k):
    k = np.asarray(k, 'f8')
    return base * (1 - k[:, None]) + top * k[:, None] if base.ndim == 2 else base * (1 - k) + top * k


def look(s, a, p3, aa, straw):
    """Цвет (rgb), затенение (A у Diff) и доля отделки (trim) в точках (s, a); p3 — место на модели для шума."""
    k, x, edge = _plate(s, a)
    on = _cover(edge, aa)
    noise = (1 + MOTTLE * 2 * gw.grain(p3, 31))[:, None]
    plate_rgb = np.where((k == 0)[:, None], np.array(NAVY_HI, 'f8'), np.array(NAVY, 'f8'))
    rim = np.clip(1 - np.maximum(edge, 0) / 0.18, 0, 1) * (edge > 0)
    plate_rgb = plate_rgb * (1 + (EDGE_LIGHT - 1) * rim)[:, None]
    groove = np.clip(1 - np.abs(edge) / (GROOVE_W / 2 + 0.05), 0, 1) * (edge <= 0)
    back = np.array(BACKING, 'f8')[None] * (1 - (1 - GROOVE_DARK) * groove)[:, None]
    rgb = _mix(back, plate_rgb, on) * noise
    ao = _mix(AO_BACK - (AO_BACK - AO_GROOVE) * groove, np.full(len(s), float(AO_PLATE)), on)
    cov, tone, _, near = _ties(s, a, aa)
    shadow = np.exp(-np.maximum(near, 0) / 0.22) * (1 - cov)
    ao = ao * (1 - AO_SHADOW * shadow)
    rgb = rgb * (1 - 0.25 * shadow)[:, None]
    rgb = _mix(rgb, np.asarray(straw, 'f8')[None] * STRAW_GAIN * tone[:, None], cov)
    ao = _mix(ao, np.full(len(s), float(AO_CORD)), cov)
    return np.clip(rgb, 0, 255), np.clip(ao, 0, 255), cov


def height(s, a, p3):
    """Рельеф для карты нормалей, см над поверхностью вершин (выпуклость пластин уже в вершинах)."""
    _, _, edge = _plate(s, a)
    h = GRAIN_H * gw.grain(p3, 41, fine=True) + PLATE_TEX_H * gw.smoothstep(edge / PLATE_BEVEL)
    cov, _, th, _ = _ties(s, a, np.full(len(s), 0.02))
    return _mix(h, h * 0 + PLATE_TEX_H * (edge > 0) + th, cov)


def mask():
    return gw.item_mask(limb(), sys.modules[__name__])


def build(out, base, alt_trim=False):
    """Пакет base -> out того же размера: поножи на голенях."""
    lb = limb()
    pkg = Package.load(os.fspath(base))
    edit = gl.Edit.load(pkg, gl.BODY)
    gw.shell(edit, lb, lift, fade)
    edit.write()
    images, painted = gw.paint(pkg, lb, sys.modules[__name__], alt_trim)
    gl.write_textures(pkg, images)
    gl.save_package(pkg, out)
    gl.assert_package_ok(out, base)
    gl.save_mask(KEY, painted, os.path.dirname(os.path.abspath(out)))
    return out


def render_sheet(base, built, path=SHEET, alt=None):
    return gw.render_sheet(KEY, base, built, path, alt)


if __name__ == '__main__':
    built = build(OUT, gl.ORIG)
    alt = build(OUT_ALT, gl.ORIG, alt_trim=True)
    print(f'пакет: {built}\nпроба запасного слоя: {alt}\nмаска: {os.path.join(os.path.dirname(built), KEY + ".png")}')
    print(f'лист: {render_sheet(gl.ORIG, built, alt=alt)}')
