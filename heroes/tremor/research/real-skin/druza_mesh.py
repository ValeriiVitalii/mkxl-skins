"""Геометрия «Друзы» в меше Tremor_A: чешуя на руках (сдвиг вершин кожи) и плита с кристаллами в слотах плеч."""
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import druza
from slots import fill_slot, find_slot, tangent_frames

SIZE = 2048
SKIN_SECTIONS = (2, 3)
BODY_SECTIONS = (2, 3, 6, 7)
ATLAS_SECTIONS = (0, 1, 2, 3, 6, 7)     # секции, которые рисуются атласом Tremor_A1_*
MARGIN_PX, GAP_PX, SLAB_SHARE = 4, 4, 0.85
MOVED = 0.05                            # см: вершина считается сдвинутой


@dataclass
class Layout:
    slab_rect: tuple          # u0, v0, u1, v1 в атласе, правая сторона
    crystal_rect: tuple
    slot_tris_uv: np.ndarray  # [q, 3, 2] старые треугольники слотов в атласе (v по модулю 1)
    relief_tris: np.ndarray   # [r, 3] треугольники чешуи правой руки
    height: np.ndarray        # [n] высота чешуи, см
    tier: np.ndarray          # [n] номер яруса, -1 вне чешуи
    arm: np.ndarray           # [n, 3] см вдоль руки, см вокруг руки, доля s внутри яруса


def _wrap(tris_uv):
    tris_uv = np.asarray(tris_uv, 'f8')
    return tris_uv - np.floor(tris_uv.min(axis=1, keepdims=True))


def raster(tris_uv, size):
    """Где в атласе size×size лежат треугольники tris_uv [q, 3, 2] (развёртка по модулю 1)."""
    img = Image.new('L', (size, size), 0)
    draw = ImageDraw.Draw(img)
    for t in _wrap(tris_uv) * size:
        draw.polygon([tuple(p) for p in t], fill=255)
    return np.asarray(img) > 0


def _filter(mask, r, flt):
    img = Image.fromarray(mask.astype('u1') * 255).filter(flt(2 * r + 1))
    return np.asarray(img) > 0


def erode(mask, r):
    return _filter(mask, r, ImageFilter.MinFilter)


def dilate(mask, r):
    return _filter(mask, r, ImageFilter.MaxFilter)


def _rows(edit, sections):
    out = []
    for i in sections:
        sec = edit.mesh.sections[i]
        out.append(np.arange(sec.base_index // 3, sec.base_index // 3 + sec.triangles))
    return np.concatenate(out)


def _orig(edit):
    n = edit.streams['count']
    return np.array(edit.mesh.indices).reshape(-1, 3), edit.streams['uv'][:n, :2].astype('f8')


def slot_rows(edit):
    return np.concatenate([find_slot(edit, -1).tri_rows, find_slot(edit, 1).tri_rows])


def foreign_tris_uv(edit):
    tris, uv = _orig(edit)
    rows = np.setdiff1d(_rows(edit, ATLAS_SECTIONS), slot_rows(edit))
    return uv[tris[rows]]


def _largest_rect(mask):
    """Наибольший прямоугольник из True: (x0, y0, x1, y1), правые границы не включены."""
    h, w = mask.shape
    heights = np.zeros(w + 1, int)
    best, rect = 0, (0, 0, 0, 0)
    for y in range(h):
        heights[:w] = np.where(mask[y], heights[:w] + 1, 0)
        stack = []
        for x in range(w + 1):
            start = x
            while stack and stack[-1][1] >= heights[x]:
                start, hh = stack.pop()
                if hh * (x - start) > best:
                    best, rect = hh * (x - start), (start, y - hh + 1, x, y + 1)
            stack.append((start, heights[x]))
    return rect


def free_rects(edit, slot, size=SIZE):
    """Место под плиту и кристаллы внутри старого островка пластины, где нет чужих деталей."""
    tris, uv = _orig(edit)
    own = raster(uv[tris[slot.tri_rows]], size)
    free = erode(own & ~raster(foreign_tris_uv(edit), size), MARGIN_PX)
    ys, xs = np.nonzero(free)
    y0, x0 = ys.min(), xs.min()
    rx0, ry0, rx1, ry1 = _largest_rect(free[y0:ys.max() + 1, x0:xs.max() + 1])
    rx0, rx1, ry0, ry1 = rx0 + x0, rx1 + x0, ry0 + y0, ry1 + y0
    wide = rx1 - rx0 >= ry1 - ry0
    length = (rx1 - rx0 if wide else ry1 - ry0) - GAP_PX
    cut = int(length * SLAB_SHARE)
    if wide:
        slab, cryst = (rx0, ry0, rx0 + cut, ry1), (rx0 + cut + GAP_PX, ry0, rx1, ry1)
    else:
        slab, cryst = (rx0, ry0, rx1, ry0 + cut), (rx0, ry0 + cut + GAP_PX, rx1, ry1)
    norm = lambda r: tuple(float(c) / size for c in r)
    return norm(slab), norm(cryst)


def to_rect(local, rect, long_axis):
    """Развёртка детали (0..1) в прямоугольник атласа; ось long_axis детали ложится вдоль длинной стороны."""
    u0, v0, u1, v1 = rect
    a, b = local[:, long_axis], local[:, 1 - long_axis]
    if u1 - u0 >= v1 - v0:
        return np.stack([u0 + a * (u1 - u0), v0 + b * (v1 - v0)], 1)
    return np.stack([u0 + b * (u1 - u0), v0 + a * (v1 - v0)], 1)


def skin_and_others(edit):
    """Вершины кожи (секции 2, 3) и вершины всех остальных секций."""
    skin = np.unique(edit.tris[_rows(edit, SKIN_SECTIONS)])
    rest = [i for i in range(len(edit.mesh.sections)) if i not in SKIN_SECTIONS]
    return skin, np.setdiff1d(np.unique(edit.tris[_rows(edit, rest)]), skin)


def _relief(edit):
    skin, others = skin_and_others(edit)
    P, height, tier, arm = druza.relieve_arms(edit.P, skin, others)
    edit.P = P.astype('f4')
    return height, tier, arm, others


def _relief_frames(edit, height, P0, others):
    """Нормали сдвинутой кожи — сумма нормалей граней по месту; касательные — заново по новой форме.

    У кожи, сваренной с ремнём, нормаль остаётся родной: чешуя там сходит на нет, а ремень свою не меняет.
    """
    skin_tris = edit.tris[_rows(edit, SKIN_SECTIONS)].astype('i8')
    P = edit.P.astype('f8')
    # в игре обход обратный: векторное произведение рёбер смотрит внутрь
    face = -np.cross(P[skin_tris[:, 1]] - P[skin_tris[:, 0]], P[skin_tris[:, 2]] - P[skin_tris[:, 0]])
    pm = np.unique(np.round(P0, 3), axis=0, return_inverse=True)[1].ravel()
    acc = np.zeros((pm.max() + 1, 3))
    for k in range(3):
        np.add.at(acc, pm[skin_tris[:, k]], face)
    touched = skin_tris[(height[skin_tris] > MOVED).any(1)]
    welded = np.isin(pm, np.unique(pm[others]))
    affected = np.where(np.isin(pm, np.unique(pm[touched])) & ~welded)[0]
    N = (edit.T[:, 4:7].astype('f8') - 127.5) / 127.5
    N[affected] = acc[pm[affected]] / np.maximum(np.linalg.norm(acc[pm[affected]], axis=1, keepdims=True), 1e-12)
    frames = tangent_frames(P, edit.UV[:, :2], skin_tris, N)
    edit.T[affected] = frames[affected]


def apply(edit):
    tris0, uv0 = _orig(edit)
    P0 = edit.P.copy()
    height, tier, arm, others = _relief(edit)
    _relief_frames(edit, height, P0, others)
    body = edit.P[np.unique(tris0[_rows(edit, BODY_SECTIONS)])].astype('f8')
    slab_rect, crystal_rect = free_rects(edit, find_slot(edit, 1))
    for side, bone in ((-1, 'LeftShoulder'), (1, 'RightShoulder')):
        slot = find_slot(edit, side)
        slab, cr = druza.build_side(body, side)
        sp, sn, st, suv = slab.arrays()
        cp, cn, ct, cuv = cr.arrays()
        atlas = np.concatenate([to_rect(suv, slab_rect, 1), to_rect(cuv, crystal_rect, 0)])
        if side < 0:
            atlas[:, 1] += 1          # левая сторона смотрит в тот же участок атласа со сдвигом v на 1
        local = np.concatenate([suv, cuv])
        fill_slot(edit, slot, np.concatenate([sp, cp]), np.concatenate([sn, cn]),
                  np.concatenate([st, ct + len(sp)]), atlas, slot.uv1_lo + local * (slot.uv1_hi - slot.uv1_lo), bone)
    skin_tris = tris0[_rows(edit, SKIN_SECTIONS)]
    right = skin_tris[(height[skin_tris] > MOVED).any(1) & (edit.P[skin_tris[:, 0], 1] > 0)]
    return Layout(slab_rect, crystal_rect, _wrap(uv0[tris0[slot_rows(edit)]]), right, height, tier, arm)
