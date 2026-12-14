"""Текстуры «Друзы»: камень и кристаллы на месте родных пластин, каменная чешуя на коже руки.

Камень везде берётся с каменного предплечья Тремора в том же атласе (цвет, рельеф и маска). Меняются только
два прямоугольника под плиту и кристаллы и треугольники чешуи; краска разгоняется на несколько точек только
по пустому месту атласа. Остальное место старых пластин и заклёпок не трогается: в собранной модели эти
треугольники схлопнуты, а перекраска заклёпок на мелких уровнях текстуры затекала на соседние ремни.
"""
import numpy as np
from PIL import Image, ImageDraw

from druza_mesh import ATLAS_SECTIONS, _orig, _rows, _wrap, dilate, foreign_tris_uv, raster

CRYSTAL_RGB = np.array([0.50, 0.86, 0.98]) * 255
GREEN_RGB = np.array([110, 235, 70], 'f8')   # ядовито-зелёные пятна внутри кристаллов, у всех скинов одни
# R маски: у родных пластин 0, у маски лица и пряжек 127–128 — плита берёт первое, кристаллы второе
SLAB_PMSK, CRYSTAL_PMSK = (0, 0, 0), (128, 0, 0)
FLAT_NORMAL = (128, 128, 255)
BLEED_PX = 8                 # на атлас 2048; для 4096 вдвое больше
W_LO, W_HI = 0.3, 1.0        # см: от какой высоты чешуи начинается камень и где он полный
GAP_DARK, GAP_S = 0.35, 0.15 # затемнение щели у верхнего края пластины, уходящего под ярус выше
TILE_CM = 16.0               # сколько сантиметров руки занимает один повтор каменной текстуры


def tri_wave(x):
    """Зеркальный повтор 0..1..0: соседние повторы текстуры стыкуются без шва."""
    return 1 - np.abs(np.mod(x, 2) - 1)


def rock_rect(edit):
    """Участок атласа с камнем: середина (25–75 перцентили) развёртки левого предплечья."""
    tris, uv = _orig(edit)
    P = edit.streams['positions']
    body = np.unique(tris[_rows(edit, (2, 3, 6, 7))])
    fore = body[(np.abs(P[body, 1]) > 62) & (np.abs(P[body, 1]) < 78) & (P[body, 1] < 0)]
    fuv = np.mod(uv[fore], 1.0)
    lo, hi = np.percentile(fuv, 25, axis=0), np.percentile(fuv, 75, axis=0)
    return lo, hi


def _covered(edit, layout, size):
    tris, uv = _orig(edit)
    return raster(uv[tris[_rows(edit, ATLAS_SECTIONS)]], size)


def _relief_uv(edit, layout):
    tris, uv = _orig(edit)
    return np.mod(uv[layout.relief_tris], 1.0)


def _rects(layout, size):
    mask = np.zeros((size, size), bool)
    for rect in (layout.slab_rect, layout.crystal_rect):
        x0, y0, x1, y1 = _rect_px(rect, size)
        mask[y0:y1, x0:x1] = True
    return mask


def _core(edit, layout, size):
    slot = _rects(layout, size) & raster(layout.slot_tris_uv, size) & ~raster(foreign_tris_uv(edit), size)
    return slot, raster(_relief_uv(edit, layout), size)


def allowed_mask(edit, layout, size):
    """Где краска может меняться: прямоугольники плиты и кристаллов, треугольники чешуи и пустое место рядом."""
    slot, relief = _core(edit, layout, size)
    core = slot | relief
    return core | (dilate(core, BLEED_PX * size // 2048) & ~_covered(edit, layout, size))


def _sample(src, uv):
    """Билинейная выборка src [S, S, C] в точках uv [N, 2] (0..1)."""
    S = src.shape[0]
    x, y = uv[:, 0] * S - 0.5, uv[:, 1] * S - 0.5
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    g = lambda yy, xx: src[np.clip(yy, 0, S - 1), np.clip(xx, 0, S - 1)]
    return (g(y0, x0) * (1 - fx) * (1 - fy) + g(y0, x0 + 1) * fx * (1 - fy)
            + g(y0 + 1, x0) * (1 - fx) * fy + g(y0 + 1, x0 + 1) * fx * fy)


def _rect_px(rect, S):
    return [int(round(c * S)) for c in rect]


def _rect_local(rect, S):
    """Координаты точек прямоугольника: (ys, xs, вдоль длинной стороны 0..1, вдоль короткой 0..1)."""
    x0, y0, x1, y1 = _rect_px(rect, S)
    ys, xs = np.mgrid[y0:y1, x0:x1]
    ys, xs = ys.ravel(), xs.ravel()
    a, b = (xs + 0.5 - x0) / (x1 - x0), (ys + 0.5 - y0) / (y1 - y0)
    return (ys, xs, a, b) if x1 - x0 >= y1 - y0 else (ys, xs, b, a)


def _vnoise(a, b, fa, fb, seed):
    """Гладкий шум по сетке fa×fb; по a периодичен, чтобы на стыке последней и первой грани не было шва."""
    g = np.random.default_rng(seed).random((fb + 2, fa))
    x, y = a * fa, b * fb
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    tx, ty = _smooth(0, 1, x - x0), _smooth(0, 1, y - y0)
    at = lambda yy, xx: g[np.clip(yy, 0, fb + 1), xx % fa]
    return (at(y0, x0) * (1 - tx) * (1 - ty) + at(y0, x0 + 1) * tx * (1 - ty)
            + at(y0 + 1, x0) * (1 - tx) * ty + at(y0 + 1, x0 + 1) * tx * ty)


def _smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def _inclusions(a, b):
    """Доля зелёного: облачка в случайных местах. Все шипы берут один участок атласа, но повёрнуты вокруг
    своей оси по-разному, поэтому одинаковые пятна на них не читаются как повтор."""
    n = _vnoise(a, b, 14, 4, 5) * 0.65 + _vnoise(a, b, 30, 8, 6) * 0.35
    return _smooth(0.60, 0.72, n)


def _crystal(a, b, S, rect, rgb):
    """Цвет кристалла: светлее к острию (b -> 1), зелёные пятна внутри, тёмные линии на рёбрах шестигранника."""
    x0, y0, x1, y1 = _rect_px(rect, S)
    long_px = max(x1 - x0, y1 - y0)
    edge = np.abs(a * 6 - np.round(a * 6)) * long_px / 6 < 1.5
    w = _inclusions(a, b)[:, None]
    shade = (0.72 + 0.40 * b)[:, None]
    rgb = (np.asarray(rgb, 'f8')[None] * (1 - w) + GREEN_RGB[None] * w) * shade
    rgb[edge] *= 0.6
    return np.clip(rgb, 0, 255)


def _paint_slots(a, src, kind, edit, layout, slot_core, rock, crystal_rgb):
    S = a.shape[0]
    lo, hi = rock
    ys, xs = np.nonzero(slot_core)
    u0, v0 = layout.slab_rect[0], layout.slab_rect[1]
    rw, rh = hi - lo
    local = np.stack([tri_wave((xs / S - u0) / rw), tri_wave((ys / S - v0) / rh)], 1)
    val = _sample(src, lo + local * (hi - lo))
    if kind == 'pmsk':
        val[:, :3] = SLAB_PMSK
        val[:, 3] = a[ys, xs, 3]
    a[ys, xs] = val
    cy, cx, ca, cb = _rect_local(layout.crystal_rect, S)
    if kind == 'diff':
        a[cy, cx, :3] = _crystal(ca, cb, S, layout.crystal_rect, crystal_rgb)
    elif kind == 'norm':
        a[cy, cx, :3] = FLAT_NORMAL
    else:
        a[cy, cx, :3] = CRYSTAL_PMSK


def _tri_ids(tris_uv, S):
    img = Image.new('I', (S, S), 0)
    draw = ImageDraw.Draw(img)
    for i, t in enumerate(_wrap(tris_uv) * S):
        draw.polygon([tuple(p) for p in t], fill=i + 1)
    return np.asarray(img)


def _paint_relief(a, src, kind, edit, layout, rock):
    S = a.shape[0]
    lo, hi = rock
    tri_uv = _wrap(_relief_uv(edit, layout)) * S
    ids = _tri_ids(tri_uv / S, S)
    ys, xs = np.nonzero(ids)
    t = ids[ys, xs] - 1
    p = np.stack([xs + 0.5, ys + 0.5], 1)
    A, B, C = tri_uv[t, 0], tri_uv[t, 1], tri_uv[t, 2]
    v0, v1, v2 = B - A, C - A, p - A
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    den = np.where(np.abs(den) > 1e-9, den, 1e-9)
    b1 = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
    b2 = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
    bary = np.clip(np.stack([1 - b1 - b2, b1, b2], 1), 0, 1)
    bary /= np.maximum(bary.sum(1, keepdims=True), 1e-9)
    verts = layout.relief_tris[t]
    lerp = lambda f: np.sum(bary * f[verts], axis=1)
    w = np.clip((lerp(layout.height) - W_LO) / (W_HI - W_LO), 0, 1)
    along, around, s = (lerp(layout.arm[:, k]) for k in range(3))
    tiers = layout.tier[verts]
    tier = np.where(tiers[np.arange(len(t)), bary.argmax(1)] >= 0, tiers[np.arange(len(t)), bary.argmax(1)], tiers.max(1))
    local = np.stack([tri_wave(0.37 * tier + around / TILE_CM), tri_wave(0.53 * tier + along / TILE_CM)], 1)
    val = _sample(src, lo + local * (hi - lo))
    old = a[ys, xs]
    if kind == 'diff':
        val[:, :3] *= (1 - GAP_DARK * np.clip(1 - s / GAP_S, 0, 1))[:, None]
    if kind == 'pmsk':
        val[:, 3] = 255            # слой «камень рукава»: в вариациях чешуя меняется вместе с рукавом
    a[ys, xs] = old * (1 - w[:, None]) + val * w[:, None]
    return w > 0, ys, xs


def _bleed(a, painted, empty, r):
    """Разгоняет краску наружу на r точек по пустому месту атласа: каждая новая точка — среднее соседей."""
    filled = painted.copy()
    S = a.shape[0]
    for _ in range(r):
        grow = dilate(filled, 1) & empty & ~filled
        ys, xs = np.nonzero(grow)
        acc, cnt = np.zeros((len(ys), a.shape[2])), np.zeros(len(ys))
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            yy, xx = np.clip(ys + dy, 0, S - 1), np.clip(xs + dx, 0, S - 1)
            ok = filled[yy, xx]
            acc[ok] += a[yy[ok], xx[ok]]
            cnt[ok] += 1
        keep = cnt > 0
        a[ys[keep], xs[keep]] = acc[keep] / cnt[keep, None]
        filled[ys[keep], xs[keep]] = True


def _paint_one(img, kind, edit, layout, rock, crystal_rgb):
    mode = img.mode
    src = np.asarray(img.convert('RGBA')).astype('f4')
    a = src.copy()
    S = a.shape[0]
    slot_core, _ = _core(edit, layout, S)
    _paint_slots(a, src, kind, edit, layout, slot_core, rock, crystal_rgb)
    hit, ys, xs = _paint_relief(a, src, kind, edit, layout, rock)
    painted = slot_core.copy()
    painted[ys[hit], xs[hit]] = True
    _bleed(a, painted, ~_covered(edit, layout, S), BLEED_PX * S // 2048)
    out = Image.fromarray(np.clip(np.round(a), 0, 255).astype('u1'), 'RGBA')
    return out if mode == 'RGBA' else out.convert(mode)


def paint(edit, layout, diff, norm, pmsk, crystal_rgb=CRYSTAL_RGB):
    rock = rock_rect(edit)
    return tuple(_paint_one(img, kind, edit, layout, rock, crystal_rgb) for img, kind in ((diff, 'diff'), (norm, 'norm'), (pmsk, 'pmsk')))
