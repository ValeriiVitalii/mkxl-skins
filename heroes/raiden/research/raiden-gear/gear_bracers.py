"""Наручи «Набора 1» (эскиз: img/set1_sheet.jpg, предмет 2; gear_sketch.bracer).

Гладкая тёмно-синяя кожаная оболочка поверх обмотки предплечья: витки убраны в вершинах (точки легли на гладкую
поверхность + LIFT см) и в текстурах. По краям — соломенный кант, вдоль тыльной стороны — светлый зигзаг поверх
тёмного шва, посередине — круглая бронзовая бляха со знаком. У локтя и запястья остаётся полоса родной обмотки.
Привязка к костям не меняется. Обе руки смотрят в одни точки атласа (зеркально), поэтому знак на бляхе
симметричен относительно оси руки: на второй руке он тот же.

build(out, base, alt_trim=False): при alt_trim отделка (кант, зигзаг, бляха) уходит в запасной слой материала —
A = 255 в Raiden_B_Pmsk, остальное как в обычной сборке (проба: оттенок второго игрока стоит только на основном
слое; в игре не проверено).

Запуск: ../../../../.venv/bin/python gear_bracers.py  ->  build/items/bracers/CHAR_Raiden_B.xxx (и alt/),
build/items/bracers/bracers.png, img/set1_bracers_build.jpg
"""
import functools
import os
import sys

import numpy as np

import gear_lib as gl
import gear_wraps as gw
from mkx_package import Package

KEY = 'bracers'
OUT = os.path.join(gl.BUILD, 'items', KEY, gl.CHAR)
OUT_ALT = os.path.join(gl.BUILD, 'items', KEY, 'alt', gl.CHAR)
SHEET = os.path.join(gl.IMG, f'set1_{KEY}_build.jpg')

# форма, см
BAND_ELBOW = 1.8      # родная обмотка между краем рукава и наручем
BAND_WRIST = 1.5      # родная обмотка между наручем и кистью
LIFT = 0.6            # оболочка над гладкой поверхностью витков (вершины витков были на ±0,5 от неё)
RAMP = 0.8            # на этой длине от края зоны оболочка поднимается с витков
KANT_W = 0.75         # соломенный кант по краям
ZIG_W = 0.33          # зигзаг
ZIG_AMP = 1.3         # размах зигзага по окружности от оси тыльной стороны
ZIG_TEETH = 4         # зубцов на всю длину
ZIG_GAP = 0.45        # от канта до концов зигзага
SEAM_W = 0.14         # тёмный шов вдоль оси под зигзагом
BOSS_R = 1.6          # бляха
BOSS_H = 0.22         # высота купола бляхи (только в рельефе)
BOSS_RING = 0.84      # бороздка вокруг знака, доля радиуса бляхи
RING_W = 0.10
SIGN_DEPTH = 0.035    # знак утоплен в бляху
GRAIN_H = 0.006       # мелкое зерно кожи

# знак — сдвоенная молния: молния эскиза (gear_sketch.bolt_mark, x поперёк руки, y вдоль) и её отражение;
# у отражённой пары нет «лево» и «право», поэтому на зеркальной второй руке знак тот же
BOLT = ((-2.5, -6), (2.5, -6), (0.5, -1), (4, -1), (-2.5, 7), (-0.5, 1.5), (-4, 1.5))
BOLT_SCALE = 0.064    # доля радиуса бляхи на единицу BOLT
BOLT_SHIFT = 0.30     # каждая молния сдвинута от оси на столько радиуса

# цвет (Diff, 0..255) и затенение (A у Diff)
LEATHER = (36, 44, 64)          # тёмно-синяя кожа (set1-design.md)
LEATHER_MOTTLE = 0.10
SEAM_DARK = 0.45
STRAW_GAIN = 2.6                # солома шляпы основы в атласе темнее, чем выглядит в игре; кант светлее её
ZIG_GAIN = 3.1                  # зигзаг ещё светлее
BRONZE_LIGHT, BRONZE, BRONZE_DARK = (226, 184, 110), (168, 124, 58), (84, 58, 26)
INK = (45, 30, 12)
AO_LEATHER, AO_TRIM, AO_SHADOW = 205, 228, 0.40     # тень у края канта и вокруг бляхи — доля затемнения


@functools.lru_cache(maxsize=None)
def limb():
    return gw.find_limb(gl.Edit.load(gl.ORIG, gl.BODY), 'fore')


def zone(lb=None):
    """(s0, s1): участок наруча вдоль предплечья, см от кости локтя."""
    lb = lb or limb()
    return lb.hem[0] + BAND_ELBOW, lb.hem[1] - BAND_WRIST


def inside(s, a):
    s0, s1 = zone()
    return (s >= s0) & (s <= s1)


def fade(s):
    s0, s1 = zone()
    return gw.smoothstep((s - s0) / RAMP) * gw.smoothstep((s1 - s) / RAMP)


def lift(s, a):
    return np.full(len(s), LIFT)


def _polygon_sd(x, y, poly):
    """Расстояние до границы многоугольника, плюс внутри."""
    P = np.asarray(poly, 'f8')
    d = np.full(len(x), np.inf)
    inside_ = np.zeros(len(x), bool)
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        e = b - a
        t = np.clip(((x - a[0]) * e[0] + (y - a[1]) * e[1]) / (e @ e), 0, 1)
        d = np.minimum(d, np.hypot(x - a[0] - t * e[0], y - a[1] - t * e[1]))
        cross = ((a[1] > y) != (b[1] > y)) & (x < a[0] + (y - a[1]) * e[0] / np.where(e[1] == 0, 1e-12, e[1]))
        inside_ ^= cross
    return np.where(inside_, d, -d)


def sign_sd(x, y):
    """Знак на бляхе в долях её радиуса: x поперёк руки, y вдоль (к запястью). Плюс — внутри знака."""
    x, y = np.asarray(x, 'f8'), np.asarray(y, 'f8')
    bolt = np.array(BOLT, 'f8') * BOLT_SCALE
    right = _polygon_sd(x - BOLT_SHIFT, y, bolt)
    left = _polygon_sd(-x - BOLT_SHIFT, y, bolt)
    return np.maximum(right, left)


def _zigzag():
    s0, s1 = zone()
    z0, z1 = s0 + KANT_W + ZIG_GAP, s1 - KANT_W - ZIG_GAP
    n = 2 * ZIG_TEETH
    return np.stack([np.linspace(z0, z1, n + 1), ZIG_AMP * np.where(np.arange(n + 1) % 2, 1.0, -1.0)], 1)


def _polyline(s, a, pts):
    """Расстояние от точек (s, a) до ломаной и координата вдоль неё, см."""
    best, along = np.full(len(s), np.inf), np.zeros(len(s))
    run = 0.0
    for p, q in zip(pts[:-1], pts[1:]):
        e = q - p
        ln = float(np.hypot(*e))
        t = np.clip(((s - p[0]) * e[0] + (a - p[1]) * e[1]) / (ln * ln), 0, 1)
        d = np.hypot(s - p[0] - t * e[0], a - p[1] - t * e[1])
        closer = d < best
        best = np.where(closer, d, best)
        along = np.where(closer, run + t * ln, along)
        run += ln
    return best, along


def _cover(dist_inside, aa):
    return np.clip(dist_inside / np.maximum(aa, 1e-6) + 0.5, 0, 1)


def _layers(s, a, aa):
    s0, s1 = zone()
    mid = (s0 + s1) / 2
    kant = [gw.rope(s - c, a, KANT_W, aa) for c in (s0 + KANT_W / 2, s1 - KANT_W / 2)]
    k_cov = np.maximum(kant[0][0], kant[1][0])
    first = kant[0][0] >= kant[1][0]
    k_tone = np.where(first, kant[0][1], kant[1][1])
    k_h = np.where(first, kant[0][2], kant[1][2])
    k_edge = np.minimum(np.abs(s - s0 - KANT_W), np.abs(s1 - KANT_W - s))
    zz = _zigzag()
    zd, zal = _polyline(s, a, zz)
    z_cov, z_tone, z_h = gw.rope(zd, zal, ZIG_W, aa)
    seam = _cover(SEAM_W / 2 - np.abs(a), aa) * ((s > zz[0, 0]) & (s < zz[-1, 0]))
    rho = np.hypot(s - mid, a)
    b_cov = _cover(BOSS_R - rho, aa)
    ring = _cover(RING_W / 2 - np.abs(rho - BOSS_RING * BOSS_R), aa)
    mark = _cover(sign_sd(a / BOSS_R, (s - mid) / BOSS_R) * BOSS_R, aa)
    return dict(k=(k_cov, k_tone, k_h, k_edge), z=(z_cov, z_tone, z_h, zd), seam=seam,
                boss=(b_cov, rho, ring, mark))


def _mix(base, top, k):
    k = np.asarray(k, 'f8')
    return base * (1 - k[:, None]) + top * k[:, None] if base.ndim == 2 else base * (1 - k) + top * k


def look(s, a, p3, aa, straw):
    """Цвет (rgb), затенение (A у Diff) и доля отделки (trim) в точках (s, a); p3 — место на модели для шума."""
    L = _layers(s, a, aa)
    straw = np.asarray(straw, 'f8')
    rgb = np.array(LEATHER, 'f8')[None] * (1 + LEATHER_MOTTLE * 2 * gw.grain(p3, 11))[:, None]
    rgb = rgb * (1 - SEAM_DARK * L['seam'])[:, None]
    k_cov, k_tone, _, k_edge = L['k']
    z_cov, z_tone, _, zd = L['z']
    b_cov, rho, ring, mark = L['boss']
    rgb = _mix(rgb, straw * ZIG_GAIN * z_tone[:, None], z_cov)
    t = np.clip(rho / BOSS_R, 0, 1)[:, None]
    light, mid_, dark = (np.array(c, 'f8') for c in (BRONZE_LIGHT, BRONZE, BRONZE_DARK))
    rim = 0.4 * mid_ + 0.6 * dark
    bronze = np.where(t < 0.6, light + (mid_ - light) * (t / 0.6), mid_ + (rim - mid_) * ((t - 0.6) / 0.4))
    bronze = _mix(bronze, np.array(BRONZE_DARK, 'f8')[None], ring * 0.8)
    bronze = _mix(bronze, np.array(INK, 'f8')[None], mark)
    rgb = _mix(rgb, bronze, b_cov)
    rgb = _mix(rgb, straw * STRAW_GAIN * k_tone[:, None], k_cov)
    shadow = np.maximum(np.exp(-np.maximum(k_edge, 0) / 0.25) * (1 - k_cov),
                        np.exp(-np.maximum(rho - BOSS_R, 0) / 0.3) * (1 - b_cov))
    shadow = np.maximum(shadow, 0.4 * np.exp(-np.maximum(zd - ZIG_W / 2, 0) / 0.08) * (1 - z_cov))
    ao = AO_LEATHER * (1 - AO_SHADOW * shadow)
    trim = np.maximum(np.maximum(k_cov, z_cov), b_cov)
    ao = _mix(ao, np.full(len(ao), float(AO_TRIM)) * (1 - 0.3 * ring * b_cov), trim)
    return np.clip(rgb, 0, 255), np.clip(ao, 0, 255), trim


def height(s, a, p3):
    """Рельеф для карты нормалей, см над оболочкой."""
    aa = np.full(len(s), 0.02)
    L = _layers(s, a, aa)
    h = GRAIN_H * gw.grain(p3, 21, fine=True) - 0.02 * L['seam']
    z_cov, _, z_h, _ = L['z']
    h = _mix(h, z_h, z_cov)
    b_cov, rho, ring, mark = L['boss']
    dome = BOSS_H * np.sqrt(np.clip(1 - (rho / BOSS_R) ** 2, 0, 1)) - 0.03 * ring - SIGN_DEPTH * mark
    h = _mix(h, dome, b_cov)
    k_cov, _, k_h, _ = L['k']
    return _mix(h, k_h, k_cov)


def mask():
    return gw.item_mask(limb(), sys.modules[__name__])


def build(out, base, alt_trim=False):
    """Пакет base -> out того же размера: оболочка на предплечьях и краска наруча."""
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
