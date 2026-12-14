"""Эскиз «Друза»: каменная плита на плече и пучок кристаллов-шипов. Геометрия строится кодом.

Плита повторяет форму плеча Тремора (огибающая тела и ремней плюс толщина), кристаллы — гранёные призмы
с остриём. Бюджет на плечо — слоты родных пластин и заклёпок: 628 вершин, 1 022 треугольника.
"""
import numpy as np

BUDGET_VERTS, BUDGET_TRIS = 628, 1022
AXIS_X = -3.0


class Part:
    """Набор треугольников с плоскими гранями: у каждой грани свои вершины, чтобы рёбра были острыми."""
    def __init__(self):
        self.pos, self.nrm, self.tri, self.uv = [], [], [], []

    def face(self, pts, away_from, uv=None):
        """Грань, развёрнутая наружу от точки away_from."""
        pts = [np.asarray(p, 'f8') for p in pts]
        uv = list(uv) if uv is not None else [(0.0, 0.0)] * len(pts)
        n = np.cross(pts[1] - pts[0], pts[2] - pts[0])
        if np.dot(n, np.mean(pts, axis=0) - away_from) < 0:
            pts, uv, n = pts[::-1], uv[::-1], -n
        n /= max(np.linalg.norm(n), 1e-9)
        b = len(self.pos)
        self.pos += pts
        self.uv += uv
        self.nrm += [n] * len(pts)
        for i in range(1, len(pts) - 1):
            self.tri.append((b, b + i, b + i + 1))

    def arrays(self):
        return np.array(self.pos, 'f4'), np.array(self.nrm, 'f4'), np.array(self.tri, 'i4'), np.array(self.uv, 'f4')


def axis_point(y_abs, side):
    """Ось плеча: от шеи к руке, чуть вниз."""
    return np.array([AXIS_X, side * y_abs, 172.5 - 0.17 * (y_abs - 12.0)])


def slab_grid(body, side, rng, nu=6, nv=9, y0=16.0, y1=49.0, phi0=22.0, phi1=163.0, thick=1.8):
    """Точки верхней поверхности плиты: [nu, nv, 3]. body — вершины тела и ремней около плеча."""
    grid = np.zeros((nu, nv, 3))
    radius = np.zeros((nu, nv))
    for i in range(nu):
        y_abs = y0 + (y1 - y0) * i / (nu - 1)
        a = axis_point(y_abs, side)
        near = body[np.abs(body[:, 1] - a[1]) < 4.0]
        rel = near - a
        ang = np.degrees(np.arctan2(rel[:, 2], rel[:, 0]))
        rad = np.hypot(rel[:, 0], rel[:, 2])
        for j in range(nv):
            phi = phi0 + (phi1 - phi0) * j / (nv - 1)
            d = np.abs((ang - phi + 180) % 360 - 180)
            sel = rad[d < 14]
            radius[i, j] = (sel.max() if len(sel) else 14.0) + thick
    # сгладить огибающую и добавить грубость камня
    sm = radius.copy()
    sm[1:-1, 1:-1] = (radius[1:-1, 1:-1] * 2 + radius[:-2, 1:-1] + radius[2:, 1:-1] + radius[1:-1, :-2] + radius[1:-1, 2:]) / 6
    sm = np.maximum(sm, radius - 0.3) + rng.uniform(0.0, 1.3, sm.shape)
    for i in range(nu):
        y_abs = y0 + (y1 - y0) * i / (nu - 1)
        a = axis_point(y_abs, side)
        for j in range(nv):
            phi = np.radians(phi0 + (phi1 - phi0) * j / (nv - 1))
            if j in (0, nv - 1):
                phi += np.radians(rng.uniform(-9, 9))   # рваный край
            jit = rng.uniform(-0.8, 0.8) if 0 < i < nu - 1 else rng.uniform(-1.5, 1.5)
            grid[i, j] = a + sm[i, j] * np.array([np.cos(phi), 0, np.sin(phi)]) + np.array([0, side * jit, 0])
    return grid


UV_MARGIN = 0.08     # поле развёртки по краю плиты: туда уходят внутренние точки кромки


def build_slab(part, grid, side, skirt=2.6):
    """Развёртка: первая координата — вдоль оси плеча (i), вторая — вокруг плеча (j), обе в 0..1."""
    nu, nv, _ = grid.shape
    m = UV_MARGIN
    U = lambda i: m + (1 - 2 * m) * i / (nu - 1)
    V = lambda j: m + (1 - 2 * m) * j / (nv - 1)
    ys = [abs(grid[i, 0, 1]) for i in range(nu)]

    def quad(a, b, c, d, uva=None, away=None):
        # верх смотрит прочь от оси плеча в своём сечении: одна общая точка на оси у краёв плиты ошибается
        if away is None:
            away = axis_point(abs(np.mean([a[1], b[1], c[1], d[1]])), side)
        part.face([a, b, c, d], away, uva)

    for i in range(nu - 1):
        for j in range(nv - 1):
            uv = [(U(i), V(j)), (U(i + 1), V(j)), (U(i + 1), V(j + 1)), (U(i), V(j + 1))]
            quad(grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1], uv)

    # кромка: край плиты загибается к телу, чтобы плита выглядела камнем с толщиной, а не листом
    def inward(p, y_abs):
        a = axis_point(y_abs, side)
        v = p - a
        return p - v / np.linalg.norm(v) * skirt

    for i in range(nu - 1):
        # кромка смотрит прочь от соседнего ряда плиты: от оси плеча её направление не определить
        quad(inward(grid[i, 0], ys[i]), inward(grid[i + 1, 0], ys[i + 1]), grid[i + 1, 0], grid[i, 0],
             [(U(i), 0), (U(i + 1), 0), (U(i + 1), V(0)), (U(i), V(0))], (grid[i, 1] + grid[i + 1, 1]) / 2)
        quad(grid[i, nv - 1], grid[i + 1, nv - 1], inward(grid[i + 1, nv - 1], ys[i + 1]), inward(grid[i, nv - 1], ys[i]),
             [(U(i), V(nv - 1)), (U(i + 1), V(nv - 1)), (U(i + 1), 1), (U(i), 1)], (grid[i, nv - 2] + grid[i + 1, nv - 2]) / 2)
    for j in range(nv - 1):
        quad(grid[nu - 1, j], inward(grid[nu - 1, j], ys[-1]), inward(grid[nu - 1, j + 1], ys[-1]), grid[nu - 1, j + 1],
             [(U(nu - 1), V(j)), (1, V(j)), (1, V(j + 1)), (U(nu - 1), V(j + 1))], (grid[nu - 2, j] + grid[nu - 2, j + 1]) / 2)
        quad(inward(grid[0, j], ys[0]), grid[0, j], grid[0, j + 1], inward(grid[0, j + 1], ys[0]),
             [(0, V(j)), (U(0), V(j)), (U(0), V(j + 1)), (0, V(j + 1))], (grid[1, j] + grid[1, j + 1]) / 2)


def build_crystal(part, base, direction, length, radius, sides, rng, sink=2.0, shaft=0.30):
    """Гранёный шип: короткое основание-призма (доля shaft длины), дальше грани сходятся в остриё.

    Развёртка: грань k занимает полосу u от k/sides до (k+1)/sides; v = 0 у основания, shaft на изломе, 1 на острие.
    """
    d = np.asarray(direction, 'f8'); d /= np.linalg.norm(d)
    ref = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(d, ref); u /= np.linalg.norm(u)
    v = np.cross(d, u)
    twist = rng.uniform(0, 2 * np.pi)
    ring = lambda at, r: [base + d * at + r * (np.cos(twist + 2 * np.pi * k / sides) * u + np.sin(twist + 2 * np.pi * k / sides) * v) for k in range(sides)]
    lo, hi = ring(-sink, radius), ring(length * shaft, radius * 0.9)
    tip = base + d * length
    inside = base + d * length * 0.2
    for k in range(sides):
        n = (k + 1) % sides
        u0, u1 = k / sides, (k + 1) / sides
        part.face([lo[k], lo[n], hi[n], hi[k]], inside, [(u0, 0), (u1, 0), (u1, shaft), (u0, shaft)])
        part.face([hi[k], hi[n], tip], inside, [(u0, shaft), (u1, shaft), ((u0 + u1) / 2, 1)])


# (u, v) — место на плите в долях; наклон: вперёд(+)/назад(-), наружу, вверх; длина, радиус, число граней
CRYSTALS = [
    (0.62, 0.52, (-0.30, 0.55, 0.78), 16.0, 1.9, 6),
    (0.38, 0.60, (-0.45, 0.25, 0.86), 12.0, 1.5, 6),
    (0.80, 0.46, (-0.10, 0.80, 0.58), 11.5, 1.5, 6),
    (0.55, 0.30, (0.45, 0.50, 0.74), 8.0, 1.15, 5),
    (0.82, 0.68, (-0.60, 0.70, 0.40), 8.5, 1.15, 5),
    (0.25, 0.42, (0.15, 0.20, 0.96), 6.5, 0.95, 4),
    (0.92, 0.30, (0.35, 0.88, 0.32), 6.0, 0.9, 4),
    (0.50, 0.78, (-0.80, 0.35, 0.48), 6.0, 0.9, 4),
]


def build_side(body, side, seed=7):
    """-> (плита, кристаллы) как Part. body — вершины тела и ремней (N,3)."""
    rng = np.random.default_rng(seed)
    region = body[(body[:, 1] * side > 8) & (body[:, 1] * side < 60) & (body[:, 2] > 148)]
    grid = slab_grid(region, side, rng)
    slab, crystals = Part(), Part()
    build_slab(slab, grid, side)
    nu, nv, _ = grid.shape
    for cu, cv, (fx, fy, fz), length, radius, sides in CRYSTALS:
        fi, fj = cu * (nu - 1), cv * (nv - 1)
        i, j = min(int(fi), nu - 2), min(int(fj), nv - 2)
        a, b = fi - i, fj - j
        base = ((1 - a) * (1 - b) * grid[i, j] + a * (1 - b) * grid[i + 1, j] + (1 - a) * b * grid[i, j + 1] + a * b * grid[i + 1, j + 1])
        build_crystal(crystals, base, (fx, side * fy, fz), length, radius, sides, rng)
    return slab, crystals


# --- Продолжение вниз: каменная чешуя на плече руки -----------------------------------------------------------
# Строится не новой геометрией, а лепкой: вершины кожи самой руки выдвигаются наружу. Они уже привязаны
# к костям руки, поэтому чешуя двигается вместе с рукой, а бюджет наплечника не тратится.

ARM_JOINT, ELBOW = np.array([-2.0, 26.1, 169.9]), np.array([-2.0, 53.3, 154.2])
# ярус: начало и конец вдоль руки (0 — плечевой сустав, 1 — локоть), полуширина в градусах, высота в см, высота клыка
TIERS = [(-0.34, 0.14, 118.0, 2.4, 2.6), (0.08, 0.44, 108.0, 3.6, 3.8), (0.38, 0.70, 94.0, 3.1, 3.4), (0.64, 0.96, 80.0, 2.6, 2.8)]
CHEVRON = 0.16      # насколько середина пластины опущена к локтю относительно её краёв (в долях длины руки)


def arm_frame(side):
    a0, a1 = ARM_JOINT * [1, side, 1], ELBOW * [1, side, 1]
    axis = a1 - a0
    length = np.linalg.norm(axis)
    axis /= length
    up = np.array([0, 0, 1.0]) - axis[2] * axis
    up /= np.linalg.norm(up)
    return a0, axis, length, up, np.array([1.0, 0, 0])


PIN_FADE = 3.0      # см: на таком расстоянии от сварного шва с ремнём чешуя плавно сходит на нет


def arm_relief(positions, verts, side, seed=11, pinned=None):
    """Выдвигает вершины verts (кожа руки) наружу.

    -> (новые позиции, высота на вершину, номер яруса на вершину, [см вдоль руки, см вокруг руки, доля s внутри яруса]).
    s = 0 у верхнего края пластины (там она уходит под ярус выше), 1 у нижней кромки.
    pinned — позиции, которые не должны сдвинуться (кожа, сваренная с ремнём по совпадающим вершинам).
    """
    rng = np.random.default_rng(seed)
    a0, axis, length, up, front = arm_frame(side)
    P = positions.astype('f8').copy()
    rel = P[verts] - a0
    t = rel @ axis / length
    radial = rel - np.outer(rel @ axis, axis)
    r = np.linalg.norm(radial, axis=1)
    theta = np.degrees(np.arctan2(radial @ front, radial @ up))
    height, tier, s_all = np.zeros(len(verts)), np.full(len(verts), -1), np.zeros(len(verts))
    for k, (t0, t1, half, h, fang) in enumerate(TIERS):
        a = np.clip(np.abs(theta) / half, 0, 1)
        shift = CHEVRON * (1 - a)            # пластина заострена книзу, как чешуйка
        s = (t - (t0 + shift)) / (t1 - t0)
        inside = (s >= 0) & (s <= 1) & (np.abs(theta) < half)
        ang = np.clip((half - np.abs(theta)) / 10, 0, 1)
        hk = h * (0.30 + 0.70 * s ** 1.5) * ang
        # клык: остриё чешуйки у нижней кромки приподнято и торчит наружу
        hk += fang * np.exp(-((1 - s) * (t1 - t0) * length / 2.2) ** 2) * np.exp(-(np.radians(theta) * r / 2.6) ** 2)
        hk = hk * inside
        over = hk > height
        height[over], tier[over], s_all[over] = hk[over], k, s[over]
    noise = rng.uniform(-0.08, 0.08, len(verts))
    # вершины в одном месте (шов развёртки) получают общую шероховатость, иначе шов разойдётся щелью
    _, inv = np.unique(np.round(P[verts], 3), axis=0, return_inverse=True)
    inv = inv.ravel()
    noise = (np.bincount(inv, noise) / np.bincount(inv))[inv]
    height *= 1 + noise
    if pinned is not None and len(pinned):
        dist = np.linalg.norm(P[verts][:, None, :] - np.asarray(pinned)[None, :, :], axis=-1).min(1)
        f = np.clip(dist / PIN_FADE, 0, 1)
        height *= f * f * (3 - 2 * f)
    out = radial / np.maximum(r, 1e-6)[:, None]
    P[verts] += out * height[:, None]
    return P.astype('f4'), height, tier, np.stack([t * length, np.radians(theta) * r, s_all], 1)


def relieve_arms(positions, skin, others):
    """Чешуя на обе руки. skin — вершины кожи, others — вершины остальных секций (с ними кожа может быть сварена).

    -> (позиции, высота, ярус, координаты на руке) для всех вершин.
    """
    P0 = np.asarray(positions)
    n = len(P0)
    height, tier, arm = np.zeros(n, 'f4'), np.full(n, -1, 'i4'), np.zeros((n, 3), 'f4')
    welded = {tuple(p) for p in np.round(P0[others], 3).tolist()}
    P = P0
    for side in (-1, 1):
        sel = skin[(P0[skin, 1] * side > 19) & (P0[skin, 1] * side < 60) & (P0[skin, 2] > 140)]
        pinned = np.array([p for p in P0[sel] if tuple(np.round(p, 3).tolist()) in welded]).reshape(-1, 3)
        P, h, tr, st = arm_relief(P, sel, side, pinned=pinned)
        height[sel], tier[sel], arm[sel] = h, tr, st
    return P, height, tier, arm
