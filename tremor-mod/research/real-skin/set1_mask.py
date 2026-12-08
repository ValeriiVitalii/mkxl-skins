"""Тест «Набора 1»: каменная маска (по эскизу ideas_sketch.idea_mask).

Маска — два куска металлической секции на кости Mask: лицевая часть (617 вершин) и изнанка (90 вершин, все
грани смотрят к лицу). Число вершин и треугольников не меняется: вершины слегка сдвигаются вдоль луча от
центра головы (шероховатость и два скола), краска под маской меняется на камень с предплечья основы, старые
тени и прорези остаются. Тёмные заплатки в прорезях — ткань (секция 1) на той же кости, сваренная с краями
прорезей; она не наша и не двигается, поэтому у сварки сдвиг сходит на нет.
"""
from dataclasses import dataclass

import numpy as np
from PIL import Image

from donor import world_bones
from druza_mesh import _rows, dilate
from druza_paint import BLEED_PX, _bleed, rock_rect
from ideas_lib import vnoise3
from mkx_skelmesh import mesh_skeleton
from render import unpack_bones
from set1_belt import (SLOT_KEEP, SLOT_STEEP, _covered, _crack_slope, _decode, _encode, _place, _rock_by_uv,
                       _rock_normal, _rotate, _stone_rgb, _unit)
from slots import tangent_frames

METAL = 0
MASK_BONE, HEAD_BONE = 'Mask', 'Head'
ROUGH = ((0.55, 0.9, 21), (1.3, 0.35, 22))     # частота шума (1/см), размах (см), зерно — как в эскизе
# сколы: центр — доли габаритов маски по y и z (левая скула, подбородок справа), по x — лицевая поверхность.
# В эскизе центры заданы числами (16.0, −6.5, 199.5) и (17.0, 4.5, 191.0), но они висят перед маской (до неё
# 3.7 и 2.3 см), и сколов почти не видно; здесь x берётся с поверхности, а скол скулы сдвинут к середине
# с y = −6.5 на −5.0 — точка эскиза за краем маски (кромка на этой высоте при y ≈ −6.1).
CHIP_YZ = ((0.1788, 0.6576), (0.7891, 0.1538))
CHIP_R, CHIP_DEPTH = (3.0, 2.6), (0.7, 0.6)     # радиус и глубина скола, см
CHIP_POWER = 0.6
PIN_FADE = 1.0         # см: у сварки с тканью прорезей сдвиг сходит на нет; 3 см, как у пояса, съели бы почти всю маску
GAP_KEEP = 0.5         # сдвиг не больше этой доли зазора до чужой поверхности (кожа, глаза, капюшон, заплатки)
NEAR = 4.0             # см: чужие треугольники ближе этого к габаритам маски проверяются на зазор
MIN_MOVE = 0.02        # см: меньший сдвиг не делается
MAX_MOVE = 1.6         # см: предел сдвига на всякий случай (формула даёт не больше 1.33)

MASK_STONE = dict(keep=0.7, gain=1.1, crack=0.75, seed=3)      # как _stone в эскизе (seed по умолчанию)
# Pmsk, A — слой материала: 255 — запасной (у металла он неметаллический), как у пластины пояса. Родная маска
# там 0–184, в среднем 13. На поясе этот приём заметной матовости в игре не дал.
MASK_LAYER = 255


@dataclass
class Mask:
    rows: np.ndarray      # строки треугольников маски
    verts: np.ndarray     # её вершины
    center: np.ndarray    # центр головы: кость Head в позе привязки
    bump: np.ndarray      # [len(verts)] сдвиг вдоль луча от центра, см (минус — внутрь)
    gap: np.ndarray       # [len(verts)] исходное расстояние до ближайшей чужой поверхности, см
    moved: np.ndarray     # номера сдвинутых вершин


def pieces(edit, rows):
    """Связные куски (по номерам точек point_map) среди строк треугольников rows."""
    pm = edit.streams['point_map']
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, c in pm[edit.tris[rows]].tolist():
        ra = find(a)
        parent[find(b)] = ra
        parent[find(c)] = ra
    comp = np.array([find(pm[t[0]]) for t in edit.tris[rows]])
    return [rows[comp == c] for c in np.unique(comp)]


def mask_rows(edit):
    """Все куски металла, у которых главная кость — Mask."""
    bmap = np.array(edit.mesh.chunks[edit.mesh.sections[METAL].chunk].bone_map)
    bi, bw = unpack_bones(edit.streams['skin'])
    out = []
    for r in pieces(edit, _rows(edit, (METAL,))):
        v = np.unique(edit.tris[r])
        w = np.zeros(len(edit.names))
        for k in range(4):
            np.add.at(w, bmap[bi[v, k]], bw[v, k])
        if edit.names[int(w.argmax())] == MASK_BONE:
            out.append(r)
    return np.sort(np.concatenate(out))


def head_center(edit):
    names, parents, q, t = mesh_skeleton(edit.pkg, edit.mesh)
    return np.asarray(world_bones(names, parents, q, t)[0][HEAD_BONE], 'f8')


def welded(edit, verts):
    """Вершины маски, у которых есть двойник по положению вне маски (сварка с другой деталью)."""
    outside = np.ones(len(edit.P), bool)
    outside[verts] = False
    key = {tuple(p) for p in np.round(edit.P[outside], 3).tolist()}
    return np.array([v for v, p in zip(verts, np.round(edit.P[verts], 3).tolist()) if tuple(p) in key], int)


def roughness(P):
    P = np.asarray(P, 'f8')
    return sum((vnoise3(P, f, seed) - 0.5) * amp for f, amp, seed in ROUGH)


def chip_depth(P, centers, radii, depths):
    P = np.asarray(P, 'f8')
    out = np.zeros(len(P))
    for c, r, d in zip(centers, radii, depths):
        out += d * np.clip(1 - np.linalg.norm(P - c, axis=1) / r, 0, 1) ** CHIP_POWER
    return out


def chip_centers(P, tris):
    """Центры сколов на лицевой поверхности маски: y, z — по долям габаритов маски, x — первое пересечение
    луча из-за маски вдоль −x с её треугольниками tris (лицевая сторона спереди изнанки)."""
    P, tris = np.asarray(P, 'f8'), np.asarray(tris, 'i8')
    v = np.unique(tris)
    lo, hi = P[v].min(0), P[v].max(0)
    A, B, C = (P[tris[:, k]] for k in range(3))
    out = []
    for fy, fz in CHIP_YZ:
        q = lo[1:] + np.array([fy, fz]) * (hi[1:] - lo[1:])
        e1, e2, w = B[:, 1:] - A[:, 1:], C[:, 1:] - A[:, 1:], q - A[:, 1:]
        den = e1[:, 0] * e2[:, 1] - e2[:, 0] * e1[:, 1]
        ok = np.abs(den) > 1e-12
        den = np.where(ok, den, 1.0)
        b1 = (w[:, 0] * e2[:, 1] - e2[:, 0] * w[:, 1]) / den
        b2 = (e1[:, 0] * w[:, 1] - w[:, 0] * e1[:, 1]) / den
        hit = ok & (b1 >= 0) & (b2 >= 0) & (b1 + b2 <= 1)
        x = (A[:, 0] + b1 * (B[:, 0] - A[:, 0]) + b2 * (C[:, 0] - A[:, 0]))[hit]
        out.append((x.max(), *q))
    return np.array(out)


def _seg_d2(p, a, b):
    ab = b - a
    t = np.clip(np.sum((p - a) * ab, -1) / np.maximum(np.sum(ab * ab, -1), 1e-12), 0, 1)
    return np.sum((p - a - t[..., None] * ab) ** 2, -1)


def surface_distance(P, tri, chunk=48):
    """Расстояние от точек P [n, 3] до ближайшего из треугольников tri [m, 3, 3] (вырожденные — как отрезки)."""
    P, tri = np.asarray(P, 'f8'), np.asarray(tri, 'f8')
    a, b, c = tri[None, :, 0], tri[None, :, 1], tri[None, :, 2]
    n = np.cross(b - a, c - a)
    nn = np.sum(n * n, -1)
    ok = nn > 1e-12
    out = np.empty(len(P))
    for i in range(0, len(P), chunk):
        p = P[i:i + chunk, None]
        d2 = np.minimum(np.minimum(_seg_d2(p, a, b), _seg_d2(p, b, c)), _seg_d2(p, c, a))
        t = np.sum((p - a) * n, -1) / np.where(ok, nn, 1.0)
        q = p - t[..., None] * n
        inside = ok & (np.sum(np.cross(b - a, q - a) * n, -1) >= 0) & (np.sum(np.cross(c - b, q - b) * n, -1) >= 0) \
            & (np.sum(np.cross(a - c, q - c) * n, -1) >= 0)
        out[i:i + chunk] = np.sqrt(np.where(inside, t * t * nn, d2).min(1))
    return out


def neighbour_tris(edit, rows):
    """Все чужие треугольники (любой секции) у маски: кожа, глаза, ресницы, капюшон, заплатки прорезей."""
    P = edit.P.astype('f8')
    v = np.unique(edit.tris[rows])
    lo, hi = P[v].min(0) - NEAR, P[v].max(0) + NEAR
    others = np.setdiff1d(np.arange(len(edit.tris)), rows)
    tri = P[edit.tris[others].astype('i8')]
    keep = (tri.min(1) <= hi).all(1) & (tri.max(1) >= lo).all(1)
    return tri[keep]


def _frames(edit, P0, moved, rows):
    """Нормаль сдвинутой вершины — родная, повёрнутая так же, как повернулась поверхность вокруг неё (как у
    щитков пояса). Поверхность считается по вершинам с тем же положением и той же родной нормалью: так швы
    развёртки остаются гладкими, а лицевая сторона и изнанка на общей кромке не гасят друг друга."""
    tris = edit.tris[rows].astype('i8')
    group = np.unique(np.c_[np.round(P0, 3), edit.T[:, 4:7]], axis=0, return_inverse=True)[1].ravel()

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
    frames = tangent_frames(edit.P, edit.UV[:, :2], tris, N)[moved]
    frames[:, 3] = edit.T[moved, 3]
    edit.T[moved] = frames


def apply(edit):
    rows = mask_rows(edit)
    v = np.unique(edit.tris[rows]).astype(int)
    P0 = edit.P.astype('f8').copy()
    P = P0[v]
    center = head_center(edit)
    raw = roughness(P) - chip_depth(P, chip_centers(P0, edit.tris[rows]), CHIP_R, CHIP_DEPTH)
    g = np.unique(np.round(P, 3), axis=0, return_inverse=True)[1].ravel()
    bump = (np.bincount(g, raw) / np.bincount(g))[g]
    w = welded(edit, v)
    if len(w):
        dist = np.linalg.norm(P[:, None] - P0[w][None], axis=-1).min(1)
        bump *= np.clip(dist / PIN_FADE, 0, 1)
    gap = surface_distance(P, neighbour_tris(edit, rows))
    lim = np.minimum(GAP_KEEP * gap, MAX_MOVE)
    bump = np.clip(bump, -lim, lim)
    bump = np.where(np.abs(bump) >= MIN_MOVE, bump, 0.0)
    ray = _unit(P - center)
    hit = bump != 0
    moved = v[hit]
    edit.P[moved] = (P[hit] + ray[hit] * bump[hit, None]).astype('f4')
    _frames(edit, P0, moved, rows)
    return Mask(rows, v, center, bump, gap, moved)


# --- краска ------------------------------------------------------------------------------------------------------

def texels(edit, mask, size):
    """Где в атласе size×size маска (обе её части: лицевая и изнанка)."""
    out = np.zeros((size, size), bool)
    ys, xs, _, _ = _place(edit, mask.rows, size)
    out[ys, xs] = True
    return out


def allowed_mask(edit, mask, size):
    """Где краска может меняться: маска и пустое место атласа рядом с ней (разгон краски)."""
    core = texels(edit, mask, size)
    return core | (dilate(core, BLEED_PX * size // 2048) & ~_covered(edit, size))


def _paint_mask(a, src, kind, edit, mask, rock):
    """Как пластина пояса: камень по развёртке 1:1, старая светотень остаётся, трещины — по месту на модели
    (в позе привязки, до лепки: так узор не зависит от сдвигов)."""
    S = a.shape[0]
    ys, xs, p3, dp = _place(edit, mask.rows, S)
    at, jac = _rock_by_uv(xs, ys, S, rock)
    if kind == 'diff':
        a[ys, xs, :3] = _stone_rgb(src, ys, xs, at, p3, **MASK_STONE)
    elif kind == 'norm':
        # рельеф камня поверх родного; на стенках прорезей, отверстий и кромках, где свой наклон уже крутой,
        # камень слабее, иначе они теряются в шуме камня
        n = _decode(src[ys, xs, :3])
        k = 1 - SLOT_KEEP * np.clip(np.linalg.norm(n[:, :2], axis=1) / SLOT_STEEP, 0, 1)
        n[:, :2] += (_rock_normal(src, at, jac)[:, :2] + _crack_slope(p3, dp, MASK_STONE['seed'], S)) * k[:, None]
        a[ys, xs, :3] = _encode(n)
    else:
        a[ys, xs, 3] = MASK_LAYER
    return ys, xs


def _paint_one(img, kind, edit, mask, rock):
    mode = img.mode
    src = np.asarray(img.convert('RGBA')).astype('f8')
    a = src.copy()
    S = a.shape[0]
    painted = np.zeros((S, S), bool)
    ys, xs = _paint_mask(a, src, kind, edit, mask, rock)
    painted[ys, xs] = True
    _bleed(a, painted, ~_covered(edit, S), BLEED_PX * S // 2048)
    out = Image.fromarray(np.clip(np.round(a), 0, 255).astype('u1'))
    return out if mode == 'RGBA' else out.convert(mode)


def paint(edit, mask, diff, norm, pmsk):
    """Diff, Norm, Pmsk основы -> те же с каменной маской. Камень — с предплечья самой основы (у расцветки
    на нём её прожилки)."""
    rock = rock_rect(edit)
    return tuple(_paint_one(img, kind, edit, mask, rock) for img, kind in ((diff, 'diff'), (norm, 'norm'), (pmsk, 'pmsk')))
