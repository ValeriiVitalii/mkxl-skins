"""Тест «Набора 1»: каменная пластина на поясе и каменные наколенники (по эскизу ideas_sketch.idea_belt).

Пластина пояса — кусок металлической секции на кости C_LeftDragJoint0; геометрия не меняется, только краска:
камень с предплечья по развёртке, тени и прорези старой краски остаются, сверху трещины. Наколенники — лепка
передней половины штанин у колена и камень в текстуре под щитком (по месту на модели). Меняются только позиции и касательные
вершин ткани у коленей и точки атласа под пластиной и щитками (плюс разгон краски в пустое место атласа).

Маска материалов Pmsk, канал A — выбор слоя материала: 0 — PRIMARY_*, 255 — ALTERNATE_* (параметры обоих слоёв
есть у всех материалов CHAR_*_MAT; у кожи ремней A = 255 ровно на заклёпках, и ALTERNATE у них — металл с
DNM_Metal_Groovy; у тела A = 255 на каменном рукаве с DNM_Metal_Rocky). У TR_A1_Metal_MIC задан только
PRIMARY (металличность 0.75), второй слой берёт значения CHAR_Metal_MAT: металличность 0, шероховатость 0.5,
блеск 0.5 — пластина получает его. У ткани матовее PRIMARY (блеск 0.1 против 0.3, без подповерхностного
рассеяния, слабее узор ткани) — щиток получает его. Смысл R, G, B не установлен, они не меняются.
Всё это выведено из файлов, в игре не проверено.
"""
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from PIL import Image

from donor import world_bones
from druza_mesh import ATLAS_SECTIONS, _rows, _wrap, dilate, raster
from druza_paint import BLEED_PX, _bleed, _sample, _tri_ids, rock_rect, tri_wave
from ideas_lib import vnoise3
from mkx_skelmesh import mesh_skeleton
from render import unpack_bones
from slots import tangent_frames

METAL, CLOTH = 0, 1
PLATE_BONE, PLATE_MIN_TRIS = 'C_LeftDragJoint0', 300
KNEE_BONES = {-1: 'LeftKnee_helper', 1: 'RightKnee_helper'}
FRONT_X = 1.0          # см: передняя половина штанины; по нормалям нельзя — складки смотрят вбок
PAD_W, PAD_H, PAD_UP = 7.0, 9.5, 1.5     # полуширина, полувысота щитка и подъём его центра над костью колена, см
PAD_TAPER = 0.40       # насколько щиток сужается книзу
PAD_POWER = 3.0        # 2 — овал эскиза; 3 — плита со скруглёнными углами
PAD_RAISE, RIDGE_RAISE, RIDGE_W = 2.6, 0.6, 0.22         # плато, продольное ребро (см) и его полуширина в долях
PAD_EDGE = 0.18        # доля размера щитка, на которой он поднимается от ткани до плато
PIN_FADE = 3.0         # см: у ткани, сваренной с другой секцией, щиток сходит на нет на таком расстоянии
MIN_LIFT = 0.02        # см: меньший сдвиг не делается, чтобы не трогать вершины на волосок
PAINT_RR = 1.5         # треугольники, у которых хоть одна вершина ближе этого, красятся

PLATE_STONE = dict(keep=0.8, gain=1.05, crack=0.6, seed=7)
PAD_STONE = dict(keep=0.15, gain=1.05, crack=0.6, seed=9)
PAD_ROCK_PX = 7.0      # точек камня (атлас 2048) на сантиметр щитка: столько же точек атласа у ткани под ним,
                       # то есть крупность узора как в эскизе, где камень брался по развёртке 1:1
TEX_EDGE = 0.04                          # ширина перехода камень/ткань в долях размера щитка
RING_AT, RING_W, RING_DARK = 1.07, 0.09, 0.6              # тень на ткани вокруг кромки
RIM_AT, RIM_W, RIM_LIGHT, BEVEL = 0.965, 0.035, 0.18, 0.6  # фаска по краю плиты: светлее и наклон нормали наружу
RING_AO = 0.35         # насколько темнее затенение (A в Diff) в тени вокруг щитка
GROOVE = 1.0           # глубина трещин в карте нормалей
SLOT_KEEP, SLOT_STEEP = 0.7, 0.5          # насколько ослабить камень на крутых местах пластины
PLATE_LAYER, PAD_LAYER = 255, 0


@dataclass
class Belt:
    plate_rows: np.ndarray    # строки треугольников пластины пояса
    knee_rows: dict           # сторона -> строки треугольников ткани у колена, которые красятся
    knees: dict               # сторона -> центр кости колена в позе привязки
    lift: np.ndarray          # [n] сдвиг вершины вперёд, см
    moved: np.ndarray         # номера сдвинутых вершин


def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def _smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def plate_rows(edit):
    """Пластина на поясе: самый крупный кусок металла, который слушается кости C_LeftDragJoint0."""
    rows = _rows(edit, (METAL,))
    tris = edit.tris[rows]
    pm = edit.streams['point_map']
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, c in pm[tris].tolist():
        ra = find(a)
        parent[find(b)] = ra
        parent[find(c)] = ra
    comp = np.array([find(pm[t[0]]) for t in tris])
    bmap = np.array(edit.mesh.chunks[edit.mesh.sections[METAL].chunk].bone_map)
    bi, bw = unpack_bones(edit.streams['skin'])
    best = None
    for c in np.unique(comp):
        r = rows[comp == c]
        v = np.unique(edit.tris[r])
        w = np.zeros(len(edit.names))
        for k in range(4):
            np.add.at(w, bmap[bi[v, k]], bw[v, k])
        if edit.names[int(w.argmax())] == PLATE_BONE and len(r) > PLATE_MIN_TRIS and (best is None or len(r) > len(best)):
            best = r
    return best


def knee_centers(edit):
    names, parents, q, t = mesh_skeleton(edit.pkg, edit.mesh)
    bones = world_bones(names, parents, q, t)[0]
    return {side: np.asarray(bones[name], 'f8') for side, name in KNEE_BONES.items()}


def pad_coords(P, knee):
    """Расстояние до центра щитка в долях его размера (1 — кромка) и поперечная координата в долях полуширины."""
    P = np.asarray(P, 'f8')
    dy, dz = (P[:, 1] - knee[1]) / PAD_W, (P[:, 2] - (knee[2] + PAD_UP)) / PAD_H
    dy = dy / np.where(dz < 0, 1 - PAD_TAPER * np.clip(-dz, 0, 1), 1.0)
    return (np.abs(dy) ** PAD_POWER + np.abs(dz) ** PAD_POWER) ** (1 / PAD_POWER), dy


def knee_lift(P, knee, pinned=None):
    """Сдвиг вперёд (по +X) для точек P: плато с продольным ребром посередине. pinned — позиции, которые не
    должны сдвинуться (ткань, сваренная с ремнём или сапогом): у них щиток плавно сходит на нет."""
    P = np.asarray(P, 'f8')
    rr, dy = pad_coords(P, knee)
    lift = _smooth((1 - rr) / PAD_EDGE) * (PAD_RAISE + RIDGE_RAISE * np.exp(-(dy / RIDGE_W) ** 2))
    if pinned is not None and len(pinned):
        dist = np.linalg.norm(P[:, None, :] - np.asarray(pinned, 'f8')[None], axis=-1).min(1)
        lift *= np.clip(dist / PIN_FADE, 0, 1)
    return np.where(lift >= MIN_LIFT, lift, 0.0)


def _knee_rows(edit, P0, knee, side):
    rows = _rows(edit, (CLOTH,))
    t = edit.tris[rows]
    front = (P0[t, 0] > FRONT_X).all(1) & (P0[t[:, 0], 1] * side > 0)
    near = (pad_coords(P0[t.ravel()], knee)[0].reshape(-1, 3) < PAINT_RR).any(1)
    return rows[front & near]


def _rotate(v, a, b):
    """Поворачивает v тем же поворотом, что переводит единичный a в единичный b."""
    axis = np.cross(a, b)
    c = np.sum(a * b, axis=1, keepdims=True)
    s2 = np.sum(axis * axis, axis=1, keepdims=True)
    k = np.where(s2 > 1e-18, (1 - c) / np.maximum(s2, 1e-18), 0.0)
    return v * c + np.cross(axis, v) + axis * np.sum(axis * v, axis=1, keepdims=True) * k


def _frames(edit, P0, moved):
    """Нормаль сдвинутой вершины — родная, повёрнутая так же, как повернулась поверхность вокруг её точки:
    у почти не сдвинутых вершин она остаётся родной, и на кромке щитка не появляется ступенька в освещении.
    Касательная — заново по новой форме (slots.tangent_frames)."""
    tris = edit.tris[_rows(edit, (CLOTH,))].astype('i8')
    group = np.unique(np.round(P0, 3), axis=0, return_inverse=True)[1].ravel()

    def surface(P):
        # в игре обход обратный: векторное произведение рёбер смотрит внутрь
        face = -np.cross(P[tris[:, 1]] - P[tris[:, 0]], P[tris[:, 2]] - P[tris[:, 0]])
        acc = np.zeros((group.max() + 1, 3))
        for k in range(3):
            np.add.at(acc, group[tris[:, k]], face)
        return _unit(acc[group])

    before, after = surface(P0), surface(edit.P.astype('f8'))
    N = _unit((edit.T[:, 4:7].astype('f8') - 127.5) / 127.5)
    N[moved] = _unit(_rotate(N[moved], before[moved], after[moved]))
    edit.T[moved] = tangent_frames(edit.P, edit.UV[:, :2], tris, N)[moved]


def apply(edit):
    P0 = edit.P.astype('f8').copy()
    n_sec = len(edit.mesh.sections)
    cloth = np.unique(edit.tris[_rows(edit, (CLOTH,))])
    others = np.setdiff1d(np.unique(edit.tris[_rows(edit, [i for i in range(n_sec) if i != CLOTH])]), cloth)
    welded = {tuple(p) for p in np.round(P0[others], 3).tolist()}
    knees = knee_centers(edit)
    lift = np.zeros(len(P0))
    rows = {}
    for side in (-1, 1):
        sel = cloth[(P0[cloth, 0] > FRONT_X) & (P0[cloth, 1] * side > 0)]
        pinned = np.array([p for p in P0[sel] if tuple(np.round(p, 3).tolist()) in welded]).reshape(-1, 3)
        lift[sel] = knee_lift(P0[sel], knees[side], pinned)
        rows[side] = _knee_rows(edit, P0, knees[side], side)
    moved = np.where(lift > 0)[0]
    edit.P[moved, 0] = (P0[moved, 0] + lift[moved]).astype('f4')
    _frames(edit, P0, moved)
    return Belt(plate_rows(edit), rows, knees, lift, moved)


# --- атлас -------------------------------------------------------------------------------------------------------

def _pixels(tris_uv, S):
    """Точки атласа S×S под треугольниками: ys, xs, номер треугольника, барицентрические координаты [q, 3]
    и производные двух последних по x и y точки атласа [q, 2, 2]."""
    tuv = _wrap(tris_uv) * S
    ids = _tri_ids(tuv / S, S)
    ys, xs = np.nonzero(ids)
    t = ids[ys, xs] - 1
    A, B, C = tuv[t, 0], tuv[t, 1], tuv[t, 2]
    v0, v1 = B - A, C - A
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    den = np.where(np.abs(den) > 1e-9, den, 1e-9)
    p = np.stack([xs + 0.5, ys + 0.5], 1) - A
    b1 = (p[:, 0] * v1[:, 1] - v1[:, 0] * p[:, 1]) / den
    b2 = (v0[:, 0] * p[:, 1] - p[:, 0] * v0[:, 1]) / den
    bary = np.clip(np.stack([1 - b1 - b2, b1, b2], 1), 0, 1)
    bary /= np.maximum(bary.sum(1, keepdims=True), 1e-9)
    d = np.stack([np.stack([v1[:, 1], -v0[:, 1]], 1), np.stack([-v1[:, 0], v0[:, 0]], 1)], 1) / den[:, None, None]
    return ys, xs, t, bary, d


def _place(edit, rows, S):
    """Точки атласа под треугольниками rows и место каждой на модели в позе привязки (и его производные по x, y)."""
    P0 = edit.streams['positions'].astype('f8')
    tris = edit.tris[rows]
    ys, xs, t, bary, d = _pixels(edit.UV[tris, :2], S)
    pv = P0[tris[t]]
    p3 = np.einsum('qk,qkc->qc', bary, pv)
    e = np.stack([pv[:, 1] - pv[:, 0], pv[:, 2] - pv[:, 0]], 1)
    dp = np.einsum('qab,qbc->qac', d, e)          # [q, (x, y), 3]
    return ys, xs, p3, dp


def knee_field(edit, belt, size, side):
    """Точки атласа под тканью колена стороны side и расстояние каждой до центра щитка (в долях размера)."""
    ys, xs, p3, _ = _place(edit, belt.knee_rows[side], size)
    return ys, xs, pad_coords(p3, belt.knees[side])[0]


def masks(edit, belt, size):
    """Где в атласе size×size пластина пояса, полный камень щитка и тень вокруг него (точки общие у обоих колен)."""
    plate = np.zeros((size, size), bool)
    ys, xs, _, _ = _place(edit, belt.plate_rows, size)
    plate[ys, xs] = True
    ys, xs, rr = knee_field(edit, belt, size, 1)
    stone, ring = np.zeros_like(plate), np.zeros_like(plate)
    stone[ys[rr <= 1 - TEX_EDGE], xs[rr <= 1 - TEX_EDGE]] = True
    near = (rr > 1) & (rr < RING_AT + RING_W)
    ring[ys[near], xs[near]] = True
    return SimpleNamespace(plate=plate, stone=stone, ring=ring)


def rock_pixels(edit, img):
    """Точки участка с камнем (середина развёртки левого предплечья) из картинки любого размера."""
    a = np.asarray(img)
    S = a.shape[0]
    lo, hi = rock_rect(edit)
    x0, y0, x1, y1 = (int(round(c * S)) for c in (*lo, *hi))
    return a[y0:y1, x0:x1].reshape(-1, a.shape[-1])


def _covered(edit, size):
    return raster(edit.UV[edit.tris[_rows(edit, ATLAS_SECTIONS)], :2], size)


def _core(edit, belt, size):
    m = masks(edit, belt, size)
    ys, xs, rr = knee_field(edit, belt, size, 1)
    core = m.plate.copy()
    hit = rr < RING_AT + RING_W
    core[ys[hit], xs[hit]] = True
    return core


def allowed_mask(edit, belt, size):
    """Где краска может меняться: пластина, щиток с тенью вокруг и пустое место атласа рядом с ними."""
    core = _core(edit, belt, size)
    return core | (dilate(core, BLEED_PX * size // 2048) & ~_covered(edit, size))


# --- краска ------------------------------------------------------------------------------------------------------

def _lum(c):
    return c @ np.array([0.30, 0.59, 0.11])


def _rock_by_uv(xs, ys, S, rock):
    """Камень для точек атласа: зеркальный повтор участка предплечья в масштабе 1:1. -> (где брать камень,
    якобиан [q, 2, 2]: сколько точек камня на точку атласа по каждой оси; в отражённом повторе он со знаком минус)."""
    lo, hi = rock
    span = hi - lo
    c = np.stack([(xs + 0.5) / S, (ys + 0.5) / S], 1) / span
    sign = np.where(np.floor(c) % 2 == 1, -1.0, 1.0)
    return lo + tri_wave(c) * span, sign[:, :, None] * np.eye(2)[None]


def _rock_by_place(p3, dp, S, rock, knee):
    """Камень для щитка — по месту на модели (вид спереди), а не по развёртке: щиток лежит на нескольких
    полосах развёртки штанов, и узор по развёртке рвался бы на каждом шве. Крупность — как в эскизе."""
    lo, hi = rock
    span = hi - lo
    scale = PAD_ROCK_PX / (span * 2048)                     # доля участка камня на сантиметр
    c = np.stack([p3[:, 1] - knee[1], p3[:, 2] - knee[2] - PAD_UP], 1) * scale + 0.5
    sign = np.where(np.floor(c) % 2 == 1, -1.0, 1.0)
    dc = dp[:, :, 1:3].transpose(0, 2, 1) * scale[None, :, None]     # [q, (a, b), (x, y)]
    return lo + tri_wave(c) * span, (S * span * sign)[:, :, None] * dc


def _crack(p3, seed):
    n = np.abs(vnoise3(p3, 0.30, seed) - 0.5) + 0.35 * np.abs(vnoise3(p3, 0.85, seed + 1) - 0.5)
    return np.clip(1 - n / 0.030, 0, 1)


def _crack_slope(p3, dp, seed, S):
    """Наклон нормали от трещины: в карте нормалей xy = минус градиент высоты по точкам атласа (проверено
    по самой Tremor_A1_Norm: производные её R по y и G по x согласованы), высота — минус линия трещины."""
    line = _crack(p3, seed)
    g = np.stack([_crack(p3 + dp[:, 0], seed) - line, _crack(p3 + dp[:, 1], seed) - line], 1)
    return GROOVE * g * (S / 2048)


def _stone_rgb(src, ys, xs, at, p3, keep, gain, crack, seed):
    """Камень вместо старой краски: яркость старой краски (тени, прорези) модулирует камень, сверху трещины."""
    rgb = _sample(src, at)[:, :3] * gain
    lum = _lum(src[ys, xs, :3])
    shade = np.clip(lum / max(float(np.median(lum)), 1.0), 0.15, 1.5)
    return rgb * (1 - keep + keep * shade)[:, None] * (1 - crack * _crack(p3, seed))[:, None]


def _decode(c):
    return (np.asarray(c, 'f8') - 127.5) / 127.5


def _encode(n):
    return np.clip(np.round(_unit(n) * 127.5 + 127.5), 0, 255)


def _rock_normal(src, at, jac):
    """Нормаль камня в осях точек атласа: xy карты — минус наклон высоты, поэтому при переносе узора наклон
    пересчитывается через якобиан (знак отражённого повтора и поворот осей развёртки входят в него)."""
    r = _decode(_sample(src, at)[:, :3])
    r[:, :2] = np.einsum('qij,qi->qj', jac, r[:, :2])
    return r


def _paint_plate(a, src, kind, edit, belt, rock):
    S = a.shape[0]
    ys, xs, p3, dp = _place(edit, belt.plate_rows, S)
    at, jac = _rock_by_uv(xs, ys, S, rock)
    if kind == 'diff':
        a[ys, xs, :3] = _stone_rgb(src, ys, xs, at, p3, **PLATE_STONE)
    elif kind == 'norm':
        # рельеф камня поверх родного; на стенках прорезей и кромках, где свой наклон уже крутой, камень
        # слабее, иначе прорези теряются в шуме камня
        n = _decode(src[ys, xs, :3])
        k = 1 - SLOT_KEEP * np.clip(np.linalg.norm(n[:, :2], axis=1) / SLOT_STEEP, 0, 1)
        n[:, :2] += (_rock_normal(src, at, jac)[:, :2] + _crack_slope(p3, dp, PLATE_STONE['seed'], S)) * k[:, None]
        a[ys, xs, :3] = _encode(n)
    else:
        a[ys, xs, 3] = PLATE_LAYER
    return ys, xs


def _paint_pad(a, src, kind, edit, belt, rock):
    S = a.shape[0]
    ys, xs, p3, dp = _place(edit, belt.knee_rows[1], S)
    rr, _ = pad_coords(p3, belt.knees[1])
    hit = rr < RING_AT + RING_W
    ys, xs, p3, dp, rr = ys[hit], xs[hit], p3[hit], dp[hit], rr[hit]
    w = np.clip((1 - rr) / TEX_EDGE, 0, 1)
    shadow = np.clip(1 - np.abs(rr - RING_AT) / RING_W, 0, 1) * (1 - w)
    rim = np.clip(1 - np.abs(rr - RIM_AT) / RIM_W, 0, 1)
    old = src[ys, xs]
    at, jac = _rock_by_place(p3, dp, S, rock, belt.knees[1])
    if kind == 'diff':
        stone = _stone_rgb(src, ys, xs, at, p3, **PAD_STONE) * (1 + RIM_LIGHT * rim)[:, None]
        rgb = stone * w[:, None] + old[:, :3] * (1 - RING_DARK * shadow)[:, None] * (1 - w)[:, None]
        ao = (old[:, 3] * (1 - w) + _sample(src, at)[:, 3] * w) * (1 - RING_AO * shadow)
        a[ys, xs] = np.concatenate([rgb, ao[:, None]], 1)
    elif kind == 'norm':
        # под плитой складки ткани пропадают: нормаль — рельеф камня, фаска по краю и трещины
        out = (np.c_[(pad_coords(p3 + dp[:, 0], belt.knees[1])[0] - rr), (pad_coords(p3 + dp[:, 1], belt.knees[1])[0] - rr)])
        n = _rock_normal(src, at, jac)
        n[:, :2] += BEVEL * rim[:, None] * _unit(out) + _crack_slope(p3, dp, PAD_STONE['seed'], S)
        n = _unit(_decode(old[:, :3])) * (1 - w)[:, None] + _unit(n) * w[:, None]
        a[ys, xs, :3] = _encode(n)
    else:
        a[ys, xs, 3] = old[:, 3] * (1 - w) + PAD_LAYER * w
    return ys, xs


def _paint_one(img, kind, edit, belt, rock):
    mode = img.mode
    src = np.asarray(img.convert('RGBA')).astype('f8')
    a = src.copy()
    S = a.shape[0]
    painted = np.zeros((S, S), bool)
    for fn in (_paint_plate, _paint_pad):
        ys, xs = fn(a, src, kind, edit, belt, rock)
        painted[ys, xs] = True
    # левая штанина смотрит в те же точки атласа, что правая, поэтому щиток рисуется один раз
    _bleed(a, painted, ~_covered(edit, S), BLEED_PX * S // 2048)
    out = Image.fromarray(np.clip(np.round(a), 0, 255).astype('u1'))
    return out if mode == 'RGBA' else out.convert(mode)


def paint(edit, belt, diff, norm, pmsk):
    rock = rock_rect(edit)
    return tuple(_paint_one(img, kind, edit, belt, rock) for img, kind in ((diff, 'diff'), (norm, 'norm'), (pmsk, 'pmsk')))
