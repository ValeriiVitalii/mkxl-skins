"""Наплечники-пластины «Набора 1» Рейдена (эскиз: gear_sketch.s1_pads, lamellar_pad).

Рубаха на плечах (секция 0, вершины с главной костью *Shoulder, *Arm, *ArmRoll_helper — по 225 на сторону)
поднимается наружу тремя продольными рядами: средний ряд поверх руки выше боковых. Сетка редкая (кольца через
3 см, по кругу через 20°), поэтому лепка — только ступеньки 0,5–1 см, а ряды, шнуровка, кант и тень под краем
нарисованы в Raiden_B_DIFF и Raiden_B_Norm по месту на модели. Привязка к костям не меняется: наплечник гнётся
вместе с рукавом.

Pmsk под плечами одинаковый у всей ткани рубахи (127, 0, 255, 0). Проба 10.12.2026 (решение пользователя): под
наплечниками B = 0, как у обмоток, остальные каналы те же. Похоже, B выбирает слой оттенка: у кимоно B = 255, и родной
Option красит его через ALTERNATE, у обмоток B = 0 — через PRIMARY. Если так, оттенок кимоно на наплечники больше не
ложится, и расцветки смогут дать им свой цвет через PRIMARY у RA_B1_Cloth1(_AP_)_MIC. Проба в игре подтвердила B.

Кроме наплечников, на PRIMARY в секции кимоно лежит только шов сзади на пятках (B = 126, наполовину PRIMARY). Когда
PRIMARY стал соломой наплечников, он стал бы наполовину соломенным, поэтому под ним B = 255, как у остального кимоно
(heel_rows, heel_texels; решение ведущего 10.12.2026, в игре не проверено).

Развёртка: рукав у обеих рук смотрит в одни и те же точки атласа (зеркально), грудь и спина у плеч — у каждой
стороны свои. Краска считается по месту в осях руки, симметричных для двух сторон, поэтому на общем участке обе
руки хотят одну и ту же краску, и она кладётся один раз.

Запуск: ../../../../.venv/bin/python gear_pads.py  ->  build/items/pads/CHAR_Raiden_B.xxx, build/items/pads/pads.png,
img/set1_pads_build.jpg
"""
import os
from dataclasses import dataclass

import numpy as np
from PIL import Image

import gear_lib as gl
import gear_scorch
from donor import world_bones
from ideas_lib import vnoise3
from mkx_package import Package
from mkx_skelmesh import mesh_skeleton
from render import unpack_bones, unpack_normals
from slots import tangent_frames

KEY = 'pads'
OUT = os.path.join(gl.BUILD, 'items', KEY, gl.CHAR)
SHEET = os.path.join(gl.IMG, f'set1_{KEY}_build.jpg')
MASK = os.path.join(os.path.dirname(OUT), f'{KEY}.png')
DIFF, NORM, PMSK = gl.TEXTURES
ALLOWED = (gl.BODY, DIFF, NORM, PMSK)

SECTION = 0
SIDES = ('Left', 'Right')
SHOULDER_BONES = ('Shoulder', 'Arm', 'ArmRoll_helper')
ATLAS_SECTIONS = (0, 1, 2, 3, 4)      # секции на Raiden_B_DIFF; у 5–7 (рот, глаза, ресницы) свои текстуры
COLLAR_SECTIONS = (2, 3)              # капюшон и ворот лежат на рубахе у шеи

# Оси руки: s — см вдоль руки от плечевого сустава (кость *Arm) к локтю, θ — градусы вокруг руки от «верха»
# (в позе привязки рука опущена на 30°; верх — наружная сторона опущенной руки), θ > 0 — к груди.
PAD_END = 16.5        # см: конец наплечника на руке (середина плеча-руки — 15,7 см от сустава)
PAD_EDGE = 85.0       # град.: передний и задний края
ROW_EDGE = 28.0       # град.: граница среднего ряда с боковыми
LIFT_SIDE = 1.0       # см: боковые ряды над тканью
LIFT_TOP = 1.8        # см: средний ряд над тканью (ступенька 0,8 над боковыми)
# Ступенька размазана на шаг сетки, середина перехода — на краю краски, иначе нарисованный край уехал бы
# от рельефа на полшага (до 1,5 см)
RAMP_END = 3.0        # см: шаг колец вдоль руки
RAMP_EDGE = 20.0      # град.: шаг вершин по кругу
MIN_LIFT = 0.3        # см: меньший сдвиг не делается
# Ворот и капюшон лежат на рубахе у шеи отдельным слоем: подъём сходит на нет, чтобы рубаха их не проткнула
PIN_NEAR, PIN_FADE = 1.0, 4.0         # см от ближайшей вершины ворота или капюшона

# краска: цвета эскиза (gear_sketch.NAVY, STRAW)
NAVY = (36, 44, 64)
NAVY_DARK = (12, 15, 24)
NAVY_EDGE = (95, 110, 145)            # светлая кромка бокового ряда у шва (как светлая линия под швом эскиза)
# Солома шляпы в атласе — (63, 57, 33): шляпа в игре выглядит светлее своей краски. Кант берёт её цвет из
# основы (палитра шляпы перейдёт и на кант), но светлее — до соломы эскиза (176, 156, 96)
STRAW_GAIN = 2.4
THREAD_GAIN = 1.3     # стежки светлее канта
TOP_TONE = 1.1        # средний ряд чуть светлее боковых
LEATHER_NOISE = 0.07  # доля: пятна кожи
TRIM_W = 1.1          # см: кант по краю
CORNER = 1.5          # см: скругление угла канта
GROOVE_W = 0.4        # см: тёмный шов между рядами
EDGE_LINE = 0.18      # см: светлая кромка бокового ряда за швом
LAP_W, LAP_DARK = 0.9, 0.3            # см: тень от среднего ряда на боковом за светлой кромкой и её сила
STITCH_STEP, STITCH_LEN, STITCH_W, STITCH_TILT = 3.2, 1.7, 0.38, 23.0   # см, см, см, град. от поперечного
SHADOW_W, SHADOW_DARK = 2.0, 0.55     # см: тень на рукаве за краем наплечника и её сила у края
AO_PLATE, AO_GROOVE, AO_SHADOW = 232, 110, 0.5    # затенение (A в Diff): пластина, шов, доля в тени
# рельеф в Norm, см
BULGE = 0.12          # выпуклость пластины ряда
STEP_N = 0.35         # ступенька кромки среднего ряда
GROOVE_DIP = 0.08     # шов между рядами
EDGE_BEAD = 0.06      # валик светлой кромки бокового ряда
TRIM_H = 0.22         # валик канта
STITCH_H = 0.07       # стежок
EDGE_DROP, EDGE_OUT = 0.45, 0.3       # обрыв края наплечника к ткани и его ширина снаружи края
BLEED_PX = 8          # разгон краски в пустое место атласа; на атлас 2048, для 4096 вдвое
LAYER_CHANNEL = 2     # Pmsk.B: под наплечниками 0 — слой PRIMARY (проба, см. в начале модуля)
KIMONO_LAYER = 255    # Pmsk.B кимоно — слой ALTERNATE
# B ткани кимоно в оригинале 255, сжатие BC7 опускает его до 251; ниже — не кимоно, а другой слой
HEEL_B_MAX = 250
HEEL_TRIANGLES = 60   # шов на пятках: по 30 треугольников на ногу, обе ноги в одних точках атласа


def _unit(a):
    a = np.asarray(a, 'f8')
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def _dot(a, b):
    # без matmul: numpy с Accelerate на macOS шлёт ложные предупреждения (см. gear_lib)
    return np.sum(np.asarray(a, 'f8') * np.asarray(b, 'f8'), axis=-1)


# --- поиск по строению модели -----------------------------------------------------------------------------------

def _bones(edit):
    names, parents, q, t = mesh_skeleton(edit.pkg, edit.mesh)
    return world_bones(names, parents, q, t)[0]


def _bone(edit, name):
    return np.asarray(_bones(edit)[name], 'f8')


@dataclass
class Frame:
    """Оси руки одной стороны: origin — плечевой сустав, d — к локтю, up — «верх» руки, fw — вперёд."""
    origin: np.ndarray
    d: np.ndarray
    up: np.ndarray
    fw: np.ndarray

    def coords(self, P):
        """(s, θ, r): см вдоль руки, градусы вокруг руки от верха (+ к груди), см до оси."""
        q = np.asarray(P, 'f8') - self.origin
        a, b = _dot(q, self.up), _dot(q, self.fw)
        return _dot(q, self.d), np.degrees(np.arctan2(b, a)), np.hypot(a, b)


def arm_frames(edit):
    bones = _bones(edit)
    out = {}
    for side in SIDES:
        A = np.asarray(bones[f'{side}Arm'], 'f8')
        d = _unit(np.asarray(bones[f'{side}ForeArm'], 'f8') - A)
        up = _unit(np.array([0, 0, 1.0]) - d * d[2])
        fw = _unit(np.array([1.0, 0, 0]) - d * d[0] - up * up[0])
        out[side] = Frame(A, d, up, fw)
    return out


def shoulder_verts(edit):
    """Вершины рубахи (секция 0) на плечах: главная кость — *Shoulder, *Arm или *ArmRoll_helper."""
    v0 = gl.section_verts(edit, SECTION)
    bmap = np.array(edit.mesh.chunks[edit.mesh.sections[SECTION].chunk].bone_map)
    bi, bw = unpack_bones(edit.SK[v0])
    main = np.array(edit.names)[bmap[np.minimum(bi[np.arange(len(v0)), bw.argmax(1)], len(bmap) - 1)]]
    return {side: v0[np.isin(main, [side + b for b in SHOULDER_BONES])] for side in SIDES}


def collar_distance(edit, P):
    """см от точек P до ближайшей вершины ворота или капюшона."""
    other = np.concatenate([gl.section_verts(edit, i) for i in COLLAR_SECTIONS])
    Q = edit.P[other].astype('f8')
    P = np.asarray(P, 'f8').reshape(-1, 3)
    return np.sqrt(((P[:, None, :] - Q[None]) ** 2).sum(-1)).min(1)


def lift_profile(s, th):
    """Подъём наружу (см) в точке руки (s, θ) без учёта ворота: средний ряд, боковые ряды, ноль за краем."""
    s, a = np.asarray(s, 'f8'), np.abs(np.asarray(th, 'f8'))
    top = np.clip(0.5 + (ROW_EDGE - a) / RAMP_EDGE, 0, 1)
    end = np.clip(0.5 + (PAD_END - s) / RAMP_END, 0, 1)
    edge = np.clip(0.5 + (PAD_EDGE - a) / RAMP_EDGE, 0, 1)
    return (LIFT_SIDE + (LIFT_TOP - LIFT_SIDE) * top) * end * edge


def _face_normals_by_point(P, tris, group):
    # в буфере обход обратный: векторное произведение рёбер смотрит внутрь
    face = -np.cross(P[tris[:, 1]] - P[tris[:, 0]], P[tris[:, 2]] - P[tris[:, 0]])
    acc = np.zeros((group.max() + 1, 3))
    for k in range(3):
        np.add.at(acc, group[tris[:, k]], face)
    return _unit(acc[group])


@dataclass
class Pads:
    verts: dict          # сторона -> вершины рубахи на плече (225)
    frames: dict         # сторона -> Frame
    rows: dict           # сторона -> строки треугольников секции 0, задевающих эти вершины
    lift: np.ndarray     # [n] подъём, см
    shift: np.ndarray    # [n, 3] сдвиг, см
    moved: np.ndarray    # сдвинутые вершины
    reframed: np.ndarray  # вершины, у которых пересчитываются нормаль и касательная (сдвинутые и их соседи)
    pinned: np.ndarray   # вершины плеч, сваренные с другими секциями (у ворота): не двигаются


def layout(orig):
    """Что и куда двигать — по оригиналу (gl.Edit.load(gl.ORIG, gl.BODY)), не по основе: так вещь не зависит от
    того, что уже лежит в пакете."""
    verts, frames = shoulder_verts(orig), arm_frames(orig)
    P0 = orig.P.astype('f8')
    mine = np.concatenate([verts[s] for s in SIDES])
    v0 = gl.section_verts(orig, SECTION)
    others = np.setdiff1d(np.arange(len(P0)), v0)
    welded = {tuple(p) for p in np.round(P0[others], gl.POS_DECIMALS).tolist()}
    pinned = np.array([v for v in mine if tuple(np.round(P0[v], gl.POS_DECIMALS).tolist()) in welded], 'i8')
    lift = np.zeros(len(P0))
    for side in SIDES:
        v = verts[side]
        s, th, _ = frames[side].coords(P0[v])
        fade = np.clip((collar_distance(orig, P0[v]) - PIN_NEAR) / PIN_FADE, 0, 1)
        lift[v] = lift_profile(s, th) * fade
    lift[pinned] = 0
    lift[lift < MIN_LIFT] = 0
    rows0 = gl.section_rows(orig, SECTION)
    tris = orig.tris[rows0].astype('i8')
    group = gl._position_groups(P0)
    normal = _face_normals_by_point(P0, tris, group)
    shift = lift[:, None] * normal
    moved = np.where(lift > 0)[0]
    rows = {s: rows0[np.isin(tris, verts[s]).any(1)] for s in SIDES}
    near = np.unique(tris[np.isin(tris, moved).any(1)])
    reframed = np.union1d(moved, near[np.isin(near, mine)])
    return Pads(verts, frames, rows, lift, shift, moved, reframed, pinned)


def _rotate(v, a, b):
    """Поворачивает v тем же поворотом, что переводит единичный a в единичный b."""
    axis = np.cross(a, b)
    c = np.sum(a * b, axis=1, keepdims=True)
    s2 = np.sum(axis * axis, axis=1, keepdims=True)
    k = np.where(s2 > 1e-18, (1 - c) / np.maximum(s2, 1e-18), 0.0)
    return v * c + np.cross(axis, v) + axis * np.sum(axis * v, axis=1, keepdims=True) * k


def apply(edit, pads):
    """Сдвигает вершины плеч и пересчитывает их нормали и касательные. Нормаль — родная, повёрнутая так же, как
    повернулась поверхность вокруг точки: у соседей сдвинутых вершин на ткани не появляется перелом света."""
    P0 = edit.P.astype('f8').copy()
    m = pads.moved
    edit.P[m] = (P0[m] + pads.shift[m]).astype('f4')
    tris = edit.tris[gl.section_rows(edit, SECTION)].astype('i8')
    group = gl._position_groups(P0)
    before = _face_normals_by_point(P0, tris, group)
    after = _face_normals_by_point(edit.P.astype('f8'), tris, group)
    r = pads.reframed
    N = unpack_normals(edit.T).astype('f8')
    N[r] = _unit(_rotate(N[r], before[r], after[r]))
    T = tangent_frames(edit.P, edit.UV[:, :2], tris, N)
    T[:, 3] = edit.T[:, 3]
    edit.T[r] = T[r]


# --- точки атласа ------------------------------------------------------------------------------------------------

def _raster(uv, tris, size):
    """Точки атласа под треугольниками (покрытие как у gl.texel_mask): ys, xs, номер треугольника, барицентрические
    координаты центра точки (зажаты в треугольник) и насколько центр внутри (для выбора между соседями)."""
    t = np.asarray(uv, 'f8')[np.asarray(tris, 'i8')]
    t = (t - np.floor(t.min(axis=1, keepdims=True))) * size
    out = []
    for k, tri in enumerate(t):
        e1, e2 = tri[1] - tri[0], tri[2] - tri[0]
        den = e1[0] * e2[1] - e1[1] * e2[0]
        if abs(den) < 1e-12:
            continue
        x0, y0 = np.maximum(np.floor(tri.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(tri.max(0)).astype(int), size)
        if x1 <= x0 or y1 <= y0:
            continue
        X, Y = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
        inside = np.ones(X.shape, bool)
        for i in range(3):
            a, b, c = tri[i], tri[(i + 1) % 3], tri[(i + 2) % 3]
            n = np.array([a[1] - b[1], b[0] - a[0]])
            if n @ (c - a) < 0:
                n = -n
            inside &= n[0] * (X - a[0]) + n[1] * (Y - a[1]) + max(n[0], 0) + max(n[1], 0) > 1e-9
        X, Y = X[inside], Y[inside]
        px, py = X + 0.5 - tri[0, 0], Y + 0.5 - tri[0, 1]
        b1 = (px * e2[1] - e2[0] * py) / den
        b2 = (e1[0] * py - px * e1[1]) / den
        bary = np.stack([1 - b1 - b2, b1, b2], 1)
        score = bary.min(1)
        bary = np.clip(bary, 0, 1)
        bary /= bary.sum(1, keepdims=True)
        out.append((Y, X, np.full(len(X), k), bary, score))
    if not out:
        z = np.zeros(0, 'i8')
        return z, z, z, np.zeros((0, 3)), np.zeros(0)
    return tuple(np.concatenate(c) for c in zip(*out))


@dataclass
class Field:
    """Точки атласа size×size под треугольниками плеч и место каждой на модели (поза привязки, оригинал)."""
    size: int
    ys: np.ndarray
    xs: np.ndarray
    side: np.ndarray     # номер стороны в SIDES
    tri: np.ndarray      # [k, 3] вершины треугольника
    bary: np.ndarray     # [k, 3]
    p3: np.ndarray       # [k, 3] см
    dpx: np.ndarray      # [k, 3] см на точку атласа вдоль x (u)
    dpy: np.ndarray      # [k, 3] то же вдоль y (v)
    s: np.ndarray
    th: np.ndarray
    r: np.ndarray
    e: np.ndarray        # см до края наплечника (+ внутри)
    g: np.ndarray        # см до границы среднего ряда (+ в боковом ряду)
    stitch: np.ndarray   # см до оси ближайшего стежка


def _features(frames, side, P):
    """s, θ, r, e, g и расстояние до стежка в точках P (side — номер стороны в SIDES у каждой точки)."""
    P = np.asarray(P, 'f8')
    s, th, r = np.zeros(len(P)), np.zeros(len(P)), np.zeros(len(P))
    for i, name in enumerate(SIDES):
        sel = side == i
        if sel.any():
            s[sel], th[sel], r[sel] = frames[name].coords(P[sel])
    a = np.abs(th)
    e_lat = np.radians(PAD_EDGE - a) * r
    e_end = PAD_END - s
    ql, qe = CORNER - e_lat, CORNER - e_end
    corner = (ql > 0) & (qe > 0)
    e = np.where(corner, CORNER - np.hypot(np.maximum(ql, 0), np.maximum(qe, 0)), np.minimum(e_lat, e_end))
    g = np.radians(a - ROW_EDGE) * r
    # стежки поперёк границы рядов, с наклоном; спереди и сзади наклон зеркальный, как на эскизе
    last = PAD_END - TRIM_W - 0.5 * STITCH_STEP
    k = np.round((last - s) / STITCH_STEP)
    stitch = np.full(len(P), np.inf)
    tilt = np.radians(STITCH_TILT)
    for dk in (-1, 0, 1):
        kk = k + dk
        sc = last - kk * STITCH_STEP
        ds, dg = s - sc, g
        dirs, dirg = np.sin(tilt) * np.sign(th), np.cos(tilt)
        t = np.clip(ds * dirs + dg * dirg, -STITCH_LEN / 2, STITCH_LEN / 2)
        dist = np.hypot(ds - t * dirs, dg - t * dirg)
        stitch = np.where(kk >= 0, np.minimum(stitch, dist), stitch)
    return s, th, r, e, g, stitch


def field(orig, pads, size, sides=SIDES):
    """Точки атласа под треугольниками плеч сторон sides; точка в нескольких треугольниках (общий участок рукава
    у двух рук, кромки соседних треугольников) берёт тот, где её центр глубже."""
    uv = orig.UV[:, :2].astype('f8')
    parts = []
    for name in sides:
        rows = pads.rows[name]
        ys, xs, k, bary, score = _raster(uv, orig.tris[rows], size)
        parts.append((ys, xs, orig.tris[rows][k].astype('i8'), bary, score, np.full(len(ys), SIDES.index(name))))
    ys, xs, tri, bary, score, side = (np.concatenate(c) for c in zip(*parts))
    pix = ys.astype('i8') * size + xs
    order = np.lexsort((-score, pix))
    first = np.ones(len(order), bool)
    first[1:] = pix[order][1:] != pix[order][:-1]
    sel = order[first]
    ys, xs, tri, bary, side = ys[sel], xs[sel], tri[sel], bary[sel], side[sel]
    P0 = orig.P.astype('f8')
    pv = P0[tri]
    p3 = np.einsum('kj,kjc->kc', bary, pv)
    # производные места на модели по точкам атласа: развёртка треугольника в точках, её обратная
    t = uv[tri] * size
    d1, d2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    den = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    den = np.where(np.abs(den) > 1e-12, den, 1e-12)
    e1, e2 = pv[:, 1] - pv[:, 0], pv[:, 2] - pv[:, 0]
    dpx = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / den[:, None]
    dpy = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) / den[:, None]
    s, th, r, e, g, stitch = _features(pads.frames, side, p3)
    return Field(size, ys, xs, side, tri, bary, p3, dpx, dpy, s, th, r, e, g, stitch)


# --- краска ------------------------------------------------------------------------------------------------------

def straw_color(diff, hat):
    """Цвет канта: средняя солома конуса шляпы в Diff основы, осветлённая до соломы эскиза."""
    cone = gl.components(hat, gl.section_rows(hat, 0))[0]
    a = np.asarray(diff.convert('RGB'))
    m = gl.texel_mask(hat.UV[:, :2], hat.tris[cone], a.shape[0]) & ~gear_scorch.footprint()   # без копоти
    return np.clip(np.median(a[m], 0) * STRAW_GAIN, 0, 255)


def _cover(dist, px):
    """Доля точки атласа (размер px см) внутри области, край которой на расстоянии dist см (+ внутри)."""
    return np.clip(0.5 + dist / np.maximum(px, 1e-6), 0, 1)


def _texel_cm(f):
    return np.sqrt(np.linalg.norm(f.dpx, axis=1) * np.linalg.norm(f.dpy, axis=1))


def _smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _mix(a, b, w):
    return a * (1 - w[:, None]) + b * w[:, None]


def diff_values(f, src, straw):
    """Краска Diff в точках f: [k, 4] и где она меняется. src — Diff основы, float [S, S, 4]."""
    old = src[f.ys, f.xs].astype('f8')
    px = _texel_cm(f)
    straw = np.asarray(straw, 'f8')
    thread = np.clip(straw * THREAD_GAIN, 0, 255)
    navy, dark = np.array(NAVY, 'f8'), np.array(NAVY_DARK, 'f8')
    # шум — по зеркально одинаковому месту, иначе на общем участке рукава руки хотели бы разную краску
    q = f.p3.copy()
    q[:, 1] = np.abs(q[:, 1])
    noise = vnoise3(q, 0.8, 11) * 0.65 + vnoise3(q, 2.3, 12) * 0.35
    top = _cover(-f.g, px)
    rgb = navy[None] * (1 + LEATHER_NOISE * (2 * noise - 1))[:, None] * (1 + (TOP_TONE - 1) * top)[:, None]
    # шов между рядами: тёмная полоса, за ней на боковом ряду светлая кромка и тень от среднего ряда
    groove = _cover(GROOVE_W / 2 - np.abs(f.g), px)
    after = f.g - GROOVE_W / 2
    line = _cover(after, px) * _cover(EDGE_LINE - after, px)
    lap = np.clip(1 - (after - EDGE_LINE) / LAP_W, 0, 1) * _cover(after - EDGE_LINE, px)
    rgb *= (1 - LAP_DARK * lap)[:, None]
    rgb = _mix(rgb, np.array(NAVY_EDGE, 'f8')[None], 0.8 * line)
    rgb = _mix(rgb, dark[None], groove)
    ao = AO_PLATE * (1 - 0.25 * lap) * (1 - groove) + AO_GROOVE * groove
    # стежки: светлая нить, к краям темнее
    st = _cover(STITCH_W / 2 - f.stitch, px)
    shade = 0.75 + 0.25 * np.clip(1 - (f.stitch / (STITCH_W / 2)) ** 2, 0, 1)
    rgb = _mix(rgb, thread[None] * shade[:, None], st)
    ao = ao * (1 - st) + 215 * st
    # кант: валик соломы с тёмной кромкой изнутри и снаружи
    trim = _cover(TRIM_W - f.e, px)
    x = np.clip(f.e / TRIM_W, 0, 1)
    cord = straw[None] * (0.72 + 0.38 * np.sin(np.pi * x))[:, None]
    line = _cover(0.07 - np.abs(f.e - TRIM_W), px)
    cord = _mix(cord, straw[None] * 0.35, line)
    rgb = _mix(rgb, cord, trim)
    ao = ao * (1 - trim) + (200 + 40 * np.sin(np.pi * x)) * trim
    # за краем — рукав в тени наплечника
    inside = _cover(f.e, px)
    fade = np.clip(1 + f.e / SHADOW_W, 0, 1) ** 1.5 * (1 - inside)
    out = old.copy()
    out[:, :3] = _mix(old[:, :3] * (1 - SHADOW_DARK * fade)[:, None], rgb, inside)
    out[:, 3] = old[:, 3] * (1 - AO_SHADOW * fade) * (1 - inside) + ao * inside
    changed = f.e > -SHADOW_W
    out[~changed] = old[~changed]
    return out, changed


def _height(e, g, stitch):
    """Рельеф наплечника в см (для Norm): выпуклые пластины рядов, ступенька кромки среднего ряда, шов, валик
    канта, стежки и обрыв края к ткани. Подъём самих рядов — в геометрии, здесь только детали."""
    a = np.abs(g) - GROOVE_W / 2
    h = BULGE * (1 - np.exp(-np.clip(np.minimum(a, e), 0, None) / 0.8))
    # средний ряд выше: ступенька идёт поперёк шва, стенка ступеньки и есть тёмный шов
    h += STEP_N * _smooth((GROOVE_W / 2 - g) / GROOVE_W)
    h -= GROOVE_DIP * np.clip(1 - np.abs(g) / (GROOVE_W / 2), 0, 1)
    h += EDGE_BEAD * np.clip(1 - np.abs(a - EDGE_LINE / 2) / (EDGE_LINE / 2), 0, 1) * (g > 0)
    h += STITCH_H * np.clip(1 - (stitch / (STITCH_W / 2)) ** 2, 0, 1)
    x = np.clip(e / TRIM_W, 0, 1)
    in_trim = (e >= 0) & (e < TRIM_W)
    h = np.where(in_trim, TRIM_H * np.sqrt(np.clip(np.sin(np.pi * x), 0, 1)) + 0.5 * h * x, h)
    h = np.where(e < 0, -EDGE_DROP * np.clip(-e / EDGE_OUT, 0, 1), h)
    return h


def norm_values(f, src, frames, orig, edit):
    """Карта нормалей в точках f: [k, 4] и где она меняется. Нормаль, которую хотим увидеть, — родная нормаль
    ткани, наклонённая рельефом деталей; в карту она пишется в осях новой (сдвинутой) поверхности, поэтому
    скос геометрии у края пропадает на свету, и пластина выглядит плоской до самого обрыва края."""
    old = src[f.ys, f.xs].astype('f8')
    h0 = _height(f.e, f.g, f.stitch)
    hx = _height(*_features(frames, f.side, f.p3 + f.dpx)[3:]) - h0
    hy = _height(*_features(frames, f.side, f.p3 + f.dpy)[3:]) - h0
    # градиент высоты на поверхности: J (JᵀJ)⁻¹ (hx, hy), J — столбцы dpx, dpy
    a, b, c = _dot(f.dpx, f.dpx), _dot(f.dpx, f.dpy), _dot(f.dpy, f.dpy)
    det = np.maximum(a * c - b * b, 1e-12)
    gx, gy = (c * hx - b * hy) / det, (a * hy - b * hx) / det
    grad = f.dpx * gx[:, None] + f.dpy * gy[:, None]
    b3 = f.bary[:, :, None]
    N0 = _unit((unpack_normals(orig.T[f.tri.ravel()]).reshape(-1, 3, 3) * b3).sum(1))
    D = _unit(N0 - grad)
    tv = edit.T[f.tri.ravel()].reshape(-1, 3, 8)
    N1 = _unit((((tv[..., 4:7].astype('f8') - 127.5) / 127.5) * b3).sum(1))
    T1 = (((tv[..., 0:3].astype('f8') - 127.5) / 127.5) * b3).sum(1)
    T1 = _unit(T1 - N1 * _dot(T1, N1)[:, None])
    sign = np.where(tv[np.arange(len(tv)), f.bary.argmax(1), 7] >= 128, 1.0, -1.0)
    B1 = np.cross(N1, T1) * sign[:, None]
    n = np.stack([_dot(D, T1), _dot(D, B1), np.maximum(_dot(D, N1), 0.15)], 1)
    n = _unit(n)
    out = old.copy()
    out[:, :3] = np.clip(np.round(n * 127.5 + 127.5), 0, 255)
    changed = f.e > -EDGE_OUT
    out[~changed] = old[~changed]
    return out, changed


def _covered(orig, hat, size):
    rows = np.concatenate([gl.section_rows(orig, i) for i in ATLAS_SECTIONS])
    return gl.texel_mask(orig.UV[:, :2], orig.tris[rows], size) | gl.texel_mask(hat.UV[:, :2], hat.tris, size)


def paint(orig, edit, pads, diff, norm, straw, hat):
    """Новые Diff (2048) и Norm (4096) и маска точек вещи (2048: краска Diff и Norm с разгоном)."""
    out = {}
    masks = []
    for name, img, fn in ((DIFF, diff, 'diff'), (NORM, norm, 'norm')):
        a = np.asarray(img.convert('RGBA')).copy()
        S = a.shape[0]
        f = field(orig, pads, S)
        src = a
        if fn == 'diff':
            val, ch = diff_values(f, src, straw)
        else:
            val, ch = norm_values(f, src, pads.frames, orig, edit)
        a[f.ys[ch], f.xs[ch]] = np.clip(np.round(val[ch]), 0, 255).astype('u1')
        painted = np.zeros((S, S), bool)
        painted[f.ys[ch], f.xs[ch]] = True
        painted = gl.bleed(a, painted, _covered(orig, hat, S), BLEED_PX * S // 2048)
        out[name] = Image.fromarray(a)
        masks.append(gl.pool_mask(painted, 2048))
    return out[DIFF], out[NORM], masks[0] | masks[1]


def pmsk_layer(orig, pads, pmsk, hat, mask):
    """Новая Pmsk (2048): внутри наплечника канал LAYER_CHANNEL = 0, на краю — по доле точки внутри, с разгоном в
    пустое место атласа, но не за маску вещи mask. Под швом на пятках (heel_texels) — KIMONO_LAYER, вне mask.
    Остальные каналы не меняются."""
    a = np.asarray(pmsk.convert('RGBA')).copy()
    S = a.shape[0]
    f = field(orig, pads, S)
    inside = _cover(f.e, _texel_cm(f))
    ch = inside > 0
    b = a[..., LAYER_CHANNEL:LAYER_CHANNEL + 1].astype('f8')
    b[f.ys[ch], f.xs[ch], 0] *= 1 - inside[ch]
    painted = np.zeros((S, S), bool)
    painted[f.ys[ch], f.xs[ch]] = True
    full = gl.bleed(b, painted, _covered(orig, hat, S), BLEED_PX) & mask
    a[full, LAYER_CHANNEL] = np.clip(np.round(b[full, 0]), 0, 255).astype('u1')
    a[heel_texels(orig, pads, pmsk, hat), LAYER_CHANNEL] = KIMONO_LAYER
    return Image.fromarray(a)


def heel_rows(orig, pads, pmsk):
    """Строки секции кимоно вне наплечников, которые лежат не на слое кимоно: Pmsk.B в середине треугольника не выше
    HEEL_B_MAX. В оригинале это только шов сзади на пятках; найдётся другое — ValueError: что с ним делать, решать
    отдельно (светлые точки по краям островов кимоно сюда не попадают — середины их треугольников на слое кимоно)."""
    b = np.asarray(pmsk.convert('RGBA'))[..., LAYER_CHANNEL]
    S = b.shape[0]
    mine = np.concatenate([pads.rows[s] for s in SIDES])
    rows = np.setdiff1d(gl.section_rows(orig, SECTION), mine)
    t = orig.tris[rows].astype('i8')
    live = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])
    c = orig.UV[:, :2].astype('f8')[t].mean(1)
    px = np.minimum(((c - np.floor(c)) * S).astype(int), S - 1)
    heel = rows[live & (b[px[:, 1], px[:, 0]] <= HEEL_B_MAX)]
    if len(heel) != HEEL_TRIANGLES:
        raise ValueError(f'в секции кимоно не на слое кимоно {len(heel)} треугольников, а у шва на пятках '
                         f'{HEEL_TRIANGLES}: нашлось что-то ещё')
    return heel


def heel_texels(orig, pads, pmsk, hat):
    """Точки атласа шва на пятках (2048) с разгоном в пустое место, как у слоя наплечников. Точки других секций
    сюда не попадают: остров шва отдельный."""
    S = pmsk.size[0]
    rows = heel_rows(orig, pads, pmsk)
    painted = gl.texel_mask(orig.UV[:, :2], orig.tris[rows], S)
    covered = _covered(orig, hat, S)
    others = np.setdiff1d(np.concatenate([gl.section_rows(orig, i) for i in ATLAS_SECTIONS]), rows)
    if (painted & gl.texel_mask(orig.UV[:, :2], orig.tris[others], S)).any():
        raise ValueError('остров шва на пятках делит точки атласа с другими треугольниками')
    return gl.bleed(np.zeros((S, S, 1)), painted, covered, BLEED_PX)


# --- сборка ------------------------------------------------------------------------------------------------------

def _check_base(edit, orig, pads):
    mine = np.concatenate([pads.verts[s] for s in SIDES])
    for key in ('P', 'T', 'SK', 'UV', 'PM'):
        if not np.array_equal(getattr(edit, key)[mine], getattr(orig, key)[mine]):
            raise ValueError('вершины плеч в основе уже изменены (наплечники уже собраны или чужая вещь '
                             'двигала рубаху на плечах) — собирать поверх нельзя')


def build(out, base):
    """Пакет base -> out того же размера с наплечниками. Маска точек атласа — pads.png рядом с out."""
    pkg = Package.load(base)
    orig = gl.Edit.load(gl.ORIG, gl.BODY)
    pads = layout(orig)
    edit = gl.Edit.load(pkg, gl.BODY)
    _check_base(edit, orig, pads)
    apply(edit, pads)
    edit.write()
    hat = gl.Edit.load(pkg, gl.HAT)
    tex = gl.read_textures(pkg, [DIFF, NORM, PMSK])
    straw = straw_color(tex[DIFF], hat)
    diff, norm, mask = paint(orig, edit, pads, tex[DIFF], tex[NORM], straw, hat)
    pmsk = pmsk_layer(orig, pads, tex[PMSK], hat, mask)
    gl.write_textures(pkg, {DIFF: diff, NORM: norm, PMSK: pmsk})
    gl.save_package(pkg, out)
    gl.assert_package_ok(out, base, ALLOWED)
    gl.save_mask(KEY, mask, os.path.dirname(os.path.abspath(out)))
    return out


# --- лист «до / после» --------------------------------------------------------------------------------------------

SHOTS = [
    ('Спереди', dict(yaw=0.0, center=(0, 0, 150), scale=5.2)),
    ('3/4', dict(yaw=0.75, center=(0, 0, 150), scale=5.2)),
    ('Сзади', dict(yaw=np.pi, center=(0, 0, 150), scale=5.2)),
    ('Плечо сбоку', dict(yaw=-np.pi / 2, center=(0, -30, 165), scale=11.0)),
    ('Руки вверх', dict(yaw=0.35, center=(0, 0, 175), scale=4.2, pose=gl.POSES['arms_up'])),
    ('Руки вниз', dict(yaw=0.35, center=(0, 0, 150), scale=5.2, pose=gl.POSES['arms_down'])),
]


def render_sheet(base, built, path=SHEET, shots=SHOTS):
    a, b = gl.Model(base), gl.Model(built)
    cells = []
    for label, kw in shots:
        kw = dict(kw)
        args = (kw.pop('yaw'), kw.pop('center'), kw.pop('scale'))
        cells += [(a.shot(*args, size=(620, 620), **kw), f'{label}: основа'),
                  (b.shot(*args, size=(620, 620), **kw), f'{label}: наплечники')]
    return gl.sheet(cells, 4, path, 'Набор 1: наплечники-пластины (из собранного пакета)')


if __name__ == '__main__':
    built = build(OUT, gl.ORIG)
    print(f'пакет: {built}')
    print(f'маска: {MASK}')
    print(f'лист: {render_sheet(gl.ORIG, built)}')
