"""Общее для наручей и поножей «Набора 1»: обмотки секции 1 (предплечья и голени).

Куски обмоток находятся по строению модели: связные куски секции 1, главная кость, ось от кости сустава к кости
кисти или стопы. Место на конечности задаётся координатами s (см вдоль оси) и a (см по окружности гладкой
поверхности от угла 0). У правой стороны угол отсчитывается зеркально, поэтому зеркальные точки обеих сторон
получают одни координаты — а развёртка у сторон общая, и краска считается один раз.

Витки обмотки убираются в вершинах: точки кладутся на гладкую поверхность r(s, угол) (полиномы Лежандра по s ×
гармоники по углу, подогнанные по самим виткам) плюс подъём вещи. Под вещью витки убираются и в текстурах:
Diff (цвет и затенение в A), Norm (рельеф). Всё считается по оригиналу (ORIG), поэтому вещь ложится одинаково
на любую основу и в любом порядке с другими вещами.
"""
import functools
from dataclasses import dataclass

import numpy as np
from PIL import Image

import gear_lib as gl
import gear_scorch
from donor import world_bones
from ideas_lib import vnoise3
from mkx_skelmesh import mesh_skeleton

SECTION = 1
DIFF, NORM, PMSK = gl.TEXTURES
SIDES = ('Left', 'Right')
# ось конечности (от кости к кости) и направление угла 0: у предплечья — вверх (в позе привязки там тыльная
# сторона кисти, шов развёртки снизу), у голени — вперёд
AXES = {'fore': ('ForeArm', 'Hand', (0.0, 0.0, 1.0)), 'shin': ('Leg', 'Foot', (1.0, 0.0, 0.0))}
HEM_R = 16.0          # см: вершины других секций ближе к оси — рукав, штанина, кисть, таби
SPAN_IN = 1.0         # см: гладкая поверхность подгоняется по виткам от края рукава (штанины) до кисти (таби) без этого
FIT_ORDER = {'fore': (4, 3), 'shin': (5, 4)}     # степень полинома по s и число гармоник по углу
ARC_DS, ARC_N = 0.25, 720                        # шаг таблицы длины дуги: см по s, точек по окружности
RING_DS, RING_HARM = 2.0, 4                      # кольцо для разброса радиуса: см по s и гармоник по углу
MIN_MOVE = 0.005      # см: меньший сдвиг вершины не делается
BLEED_PX = 6          # на атлас 2048: краска разгоняется в пустое место атласа (у Norm 4096 — вдвое больше)
MAX_SLOPE = 2.5       # предел наклона рельефа в карте нормалей
EYE_MATERIALS = ('Eye',)                         # секции глаз и рта рисуются своими текстурами

LUMA = (0.299, 0.587, 0.114)
# второй игрок: у RA_B1_Cloth2_AP_MIC основной слой обесцвечивается (PRIMARY_AlbedoTintDesaturate 1.0) и
# умножается на PRIMARY_AlbedoTint — для листов это имитируется по точкам атласа с A < 128 в Pmsk
P2_TINT = (1.5, 0.1, 0.1)
P2_LAYER = 128

ROPE_PERIOD = 0.42    # см: шаг витка у шнура и канта
ROPE_TWIST = 1.3      # тангенс наклона прядей к оси шнура
ROPE_RISE = 0.55      # доля полуширины: высота шнура над кожей

# проверочный рендер с рельефом: картинка Diff × затенение × свет по карте нормалей (в осях развёртки), только
# для листов — gl.Model рисует один Diff
RELIEF_LIGHT = (-0.45, -0.55, 0.70)
RELIEF_AO = 0.35      # насколько затенение из A у Diff темнит цвет


def _unit(v):
    v = np.asarray(v, 'f8')
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# --- конечность ---

@dataclass
class Side:
    """Кусок обмотки одной стороны и его оси: s — вдоль d от кости A, угол — от e1 к e2."""
    name: str
    verts: np.ndarray
    rows: np.ndarray
    A: np.ndarray
    d: np.ndarray
    e1: np.ndarray
    e2: np.ndarray

    def cyl(self, P):
        X = np.asarray(P, 'f8').reshape(-1, 3) - self.A
        s = (X * self.d).sum(1)
        rad = X - s[:, None] * self.d
        x1, x2 = (rad * self.e1).sum(1), (rad * self.e2).sum(1)
        return s, np.hypot(x1, x2), np.arctan2(x2, x1)

    def point(self, s, r, th):
        s, r, th = (np.asarray(x, 'f8') for x in (s, r, th))
        return (self.A + s[:, None] * self.d
                + r[:, None] * (np.cos(th)[:, None] * self.e1 + np.sin(th)[:, None] * self.e2))


def _basis(x, th, deg, harm):
    cols = []
    for i in range(deg + 1):
        L = np.polynomial.legendre.Legendre.basis(i)(x)
        cols.append(L)
        for k in range(1, harm + 1):
            cols += [L * np.cos(k * th), L * np.sin(k * th)]
    return np.stack(cols, 1)


@dataclass
class Limb:
    """Обмотки обеих сторон: hem — где кончаются рукав (штанина) и начинаются кисть (таби), s в см; span —
    участок, по которому подогнана гладкая поверхность. edit — оригинал, по нему считается всё."""
    kind: str
    edit: object
    sides: dict
    hem: tuple
    span: tuple
    coef: np.ndarray
    order: tuple
    arc_s: np.ndarray = None
    arc_c: np.ndarray = None

    def _x(self, s):
        lo, hi = self.span
        return 2 * (np.clip(np.asarray(s, 'f8'), lo, hi) - lo) / (hi - lo) - 1

    def radius(self, s, th):
        """Радиус гладкой поверхности (без витков); за пределами span — как на его краю."""
        with np.errstate(all='ignore'):        # ложные предупреждения matmul, см. gl._compute_visibility
            return _basis(self._x(s), np.asarray(th, 'f8'), *self.order) @ self.coef

    def _table(self):
        if self.arc_c is None:
            s = np.arange(self.span[0] - 3, self.span[1] + 3 + ARC_DS, ARC_DS)
            th = np.linspace(-np.pi, np.pi, ARC_N + 1)
            S, TH = np.meshgrid(s, th, indexing='ij')
            r = self.radius(S.ravel(), TH.ravel()).reshape(S.shape)
            dth = th[1] - th[0]
            rp = (np.roll(r[:, :-1], -1, 1) - np.roll(r[:, :-1], 1, 1)) / (2 * dth)
            rp = np.concatenate([rp, rp[:, :1]], 1)
            dl = np.sqrt(r ** 2 + rp ** 2)
            c = np.concatenate([np.zeros((len(s), 1)), np.cumsum((dl[:, 1:] + dl[:, :-1]) / 2 * dth, 1)], 1)
            self.arc_s, self.arc_c = s, c - c[:, ARC_N // 2][:, None]
        return self.arc_s, self.arc_c

    def _lookup(self, s, j):
        gs, c = self._table()
        fs = np.clip((np.asarray(s, 'f8') - gs[0]) / ARC_DS, 0, len(gs) - 1.000001)
        i0 = np.floor(fs).astype(int)
        w = fs - i0
        j = np.clip(j, 0, ARC_N - 0.000001)
        j0 = np.floor(j).astype(int)
        v = j - j0
        top = c[i0, j0] * (1 - v) + c[i0, j0 + 1] * v
        bot = c[i0 + 1, j0] * (1 - v) + c[i0 + 1, j0 + 1] * v
        return top * (1 - w) + bot * w

    def arc(self, s, th):
        """см по окружности гладкой поверхности от угла 0 (знак — как у угла)."""
        th = np.angle(np.exp(1j * np.asarray(th, 'f8')))
        return self._lookup(s, (th + np.pi) / (2 * np.pi) * ARC_N)

    def perimeter(self, s):
        s = np.asarray(s, 'f8')
        return self._lookup(s, np.full(len(s), float(ARC_N))) - self._lookup(s, np.zeros(len(s)))

    def coords(self, t, pts):
        """(s, a) точек pts, лежащих на кусках сторон t.side (Texels)."""
        s, a = np.zeros(len(pts)), np.zeros(len(pts))
        for k, name in enumerate(SIDES):
            sel = t.side == k
            if sel.any():
                ss, _, th = self.sides[name].cyl(pts[sel])
                s[sel], a[sel] = ss, self.arc(ss, th)
        return s, a


def _bones(edit):
    names, parents, q, t = mesh_skeleton(edit.pkg, edit.mesh)
    return {k: np.asarray(v, 'f8') for k, v in world_bones(names, parents, q, t)[0].items()}


def _eye_sections(edit):
    mats = gl._materials(edit.pkg, edit.mesh)
    return {i for i, s in enumerate(edit.mesh.sections) if any(k in mats[s.material] for k in EYE_MATERIALS)}


def find_limb(edit, kind):
    """Обмотки предплечий (kind='fore') или голеней ('shin') в оригинале edit: куски секции 1, оси, края
    рукава/штанины и кисти/таби, гладкая поверхность под витками."""
    if kind not in AXES:
        raise ValueError(f'нет такой конечности: {kind} (есть {", ".join(AXES)})')
    joint, end, up = AXES[kind]
    bones = _bones(edit)
    sides = {}
    for rows in gl.components(edit, gl.section_rows(edit, SECTION)):
        verts = np.unique(edit.tris[rows])
        main = gl.main_bone(edit, verts)
        name = next((n for n in SIDES if main.startswith(n)), None)
        mine = 'ForeArm' in main if kind == 'fore' else ('Leg' in main and 'UpLeg' not in main)
        if name is None or not mine or name in sides:
            continue
        A, B = bones[name + joint], bones[name + end]
        d = _unit(B - A)
        e1 = _unit(np.asarray(up) - np.dot(up, d) * d)
        e2 = np.cross(d, e1) * (1 if name == 'Left' else -1)
        sides[name] = Side(name, verts, np.asarray(rows, 'i8'), A, d, e1, e2)
    if set(sides) != set(SIDES):
        raise ValueError(f'{kind}: в секции {SECTION} не нашлись обе стороны ({", ".join(sides) or "ни одной"})')
    left = sides['Left']
    s, _, _ = left.cyl(edit.P[left.verts])
    mid = (s.min() + s.max()) / 2
    eyes = _eye_sections(edit)
    others = np.unique(np.concatenate([edit.tris[gl.section_rows(edit, i)].ravel()
                                       for i in range(len(edit.mesh.sections)) if i != SECTION and i not in eyes]))
    so, ro, _ = left.cyl(edit.P[others])
    near = (ro < HEM_R) & (so > s.min() - 10) & (so < s.max() + 10)
    top, bottom = so[near & (so < mid)], so[near & (so > mid)]
    if not len(top) or not len(bottom):
        raise ValueError(f'{kind}: не нашлись края соседних секций у обмотки')
    hem = (float(top.max()), float(bottom.min()))
    span = (hem[0] + SPAN_IN, hem[1] - SPAN_IN)
    order = FIT_ORDER[kind]
    xs, xr, xt = [], [], []
    for side in sides.values():
        P = np.unique(np.round(edit.P[side.verts].astype('f8'), gl.POS_DECIMALS), axis=0)
        ss, rr, tt = side.cyl(P)
        keep = (ss > span[0] - 1) & (ss < span[1] + 1)
        xs.append(ss[keep]), xr.append(rr[keep]), xt.append(tt[keep])
    s_all, r_all, t_all = (np.concatenate(x) for x in (xs, xr, xt))
    limb = Limb(kind, edit, sides, hem, span, None, order)
    coef, *_ = np.linalg.lstsq(_basis(limb._x(s_all), t_all, *order), r_all, rcond=None)
    limb.coef = coef
    return limb


def ring_spread(side, P, lo, hi):
    """Разброс радиуса по кольцам: в каждом кольце длиной RING_DS см между lo и hi — СКО остатка радиуса после
    гармоник до RING_HARM по углу (и их наклона по s); медиана по кольцам. Витки обмотки дают его, гладкая
    поверхность — нет."""
    s, r, th = side.cyl(P)
    out = []
    for a in np.arange(lo, hi - RING_DS / 2, RING_DS):
        sel = (s >= a) & (s < a + RING_DS)
        B = _basis(np.zeros(sel.sum()), th[sel], 0, RING_HARM)
        M = np.concatenate([B, B * (s[sel] - a - RING_DS / 2)[:, None]], 1)
        if sel.sum() < 2 * M.shape[1]:
            continue
        c, *_ = np.linalg.lstsq(M, r[sel], rcond=None)
        out.append((r[sel] - M @ c).std())
    return float(np.median(out))


# --- вершины ---

def check_base(edit, limb):
    """Строение кусков в основе — как в оригинале (треугольники, развёртка, привязка, номера точек)."""
    o = limb.edit
    for side in limb.sides.values():
        v, rows = side.verts, side.rows
        same = (np.array_equal(edit.tris[rows], o.tris[rows]) and np.array_equal(edit.UV[v], o.UV[v])
                and np.array_equal(edit.SK[v], o.SK[v]) and np.array_equal(edit.PM[v], o.PM[v]))
        if not same:
            raise ValueError(f'{limb.kind}: в основе обмотка {side.name} устроена не как в оригинале')


@functools.lru_cache(maxsize=None)
def _groups(edit_id):
    return gl._position_groups(_EDITS[edit_id].P.astype('f8'))


_EDITS = {}


def welded(limb, side):
    """bool по вершинам куска: вершина в одной точке с вершиной другого куска или секции (край рукава, кисти,
    штанины, таби сварены с обмоткой)."""
    _EDITS[id(limb.edit)] = limb.edit
    g = _groups(id(limb.edit))
    out = np.ones(len(g), bool)
    out[side.verts] = False
    return np.isin(g[side.verts], g[out])


def shell(edit, limb, lift, fade):
    """Кладёт вершины кусков на гладкую поверхность + lift(s, a) см с долей fade(s) (0 — как в оригинале,
    1 — на поверхности вещи) и пересчитывает их нормали. Возвращает номера сдвинутых вершин.

    Сваренные с соседними секциями вершины не двигаются (иначе шов разойдётся) и их нормали не пересчитываются:
    нормаль такой точки зависит от соседней секции, которую может менять другая вещь."""
    check_base(edit, limb)
    moved, frames = [], []
    for side in limb.sides.values():
        P0 = limb.edit.P[side.verts].astype('f8')
        s, r, th = side.cyl(P0)
        f = fade(s)
        target = side.point(s, limb.radius(s, th) + lift(s, limb.arc(s, th)), th)
        new = P0 + f[:, None] * (target - P0)
        go = np.linalg.norm(new - P0, axis=1) >= MIN_MOVE
        weld = welded(limb, side)
        if (go & weld).any():
            raise ValueError(f'{limb.kind}: вещь сдвинула бы {int((go & weld).sum())} вершин, сваренных с соседней '
                             'секцией — шов разойдётся')
        edit.P[side.verts[go]] = new[go].astype('f4')
        moved.append(side.verts[go])
        near = np.isin(edit.tris[side.rows], side.verts[go]).any(1)
        frames.append(np.setdiff1d(np.unique(edit.tris[side.rows][near]), side.verts[weld]))
    moved = np.concatenate(moved)
    gl.recompute_frames(edit, np.concatenate(frames))
    return moved


# --- атлас ---

@dataclass
class Texels:
    """Точки атласa S×S под кусками: строка, столбец, сторона (номер в SIDES), место на модели в позе привязки
    (p3) и места соседних точек атласа по x и y (px, py) — для рельефа и сглаживания краёв."""
    ys: np.ndarray
    xs: np.ndarray
    side: np.ndarray
    p3: np.ndarray
    px: np.ndarray
    py: np.ndarray

    def take(self, sel):
        return Texels(*(getattr(self, k)[sel] for k in ('ys', 'xs', 'side', 'p3', 'px', 'py')))


def _raster(uv, P, tris, S):
    """Каждой точке атласа под треугольниками — свой треугольник (тот, где её центр, иначе любой задевающий,
    как в gl.texel_mask), барицентрические координаты центра (зажатые в треугольник) и производные места."""
    t = np.asarray(uv, 'f8')[tris]
    t = (t - np.floor(t.min(axis=1, keepdims=True))) * S
    own = np.full((S, S), -1, 'i8')
    prio = np.zeros((S, S), 'i1')
    for i, tri in enumerate(t):
        e1, e2 = tri[1] - tri[0], tri[2] - tri[0]
        det = e1[0] * e2[1] - e1[1] * e2[0]
        x0, y0 = np.maximum(np.floor(tri.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(tri.max(0)).astype(int), S)
        if abs(det) < 1e-12:
            if np.ptp(tri, axis=0).max() > 0:
                pts = np.concatenate([np.linspace(tri[k], tri[(k + 1) % 3], 64) for k in range(3)])
                x, y = np.floor(pts).astype(int).T
                ok = (x >= 0) & (x < S) & (y >= 0) & (y < S) & (prio[np.clip(y, 0, S - 1), np.clip(x, 0, S - 1)] == 0)
                own[y[ok], x[ok]], prio[y[ok], x[ok]] = i, 1
            continue
        if x1 <= x0 or y1 <= y0:
            continue
        X, Y = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
        cx, cy = X + 0.5 - tri[0, 0], Y + 0.5 - tri[0, 1]
        b1 = (cx * e2[1] - cy * e2[0]) / det
        b2 = (e1[0] * cy - e1[1] * cx) / det
        inside = (b1 >= 0) & (b2 >= 0) & (b1 + b2 <= 1)
        over = np.ones(X.shape, bool)
        for k in range(3):
            a, b, c = tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]
            n = np.array([a[1] - b[1], b[0] - a[0]])
            if n @ (c - a) < 0:
                n = -n
            over &= n[0] * (X - a[0]) + n[1] * (Y - a[1]) + max(n[0], 0) + max(n[1], 0) > 1e-9
        p = np.where(inside, 2, np.where(over, 1, 0)).astype('i1')
        sub_p, sub_o = prio[y0:y1, x0:x1], own[y0:y1, x0:x1]
        take = p > sub_p
        sub_o[take], sub_p[take] = i, p[take]
    ys, xs = np.nonzero(own >= 0)
    k = own[ys, xs]
    T = t[k]
    e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    flat = np.abs(det) < 1e-12
    det = np.where(flat, 1.0, det)
    cx, cy = xs + 0.5 - T[:, 0, 0], ys + 0.5 - T[:, 0, 1]
    b1 = (cx * e2[:, 1] - cy * e2[:, 0]) / det
    b2 = (e1[:, 0] * cy - e1[:, 1] * cx) / det
    bary = np.clip(np.stack([1 - b1 - b2, b1, b2], 1), 0, 1)
    bary[flat] = 1 / 3
    bary /= bary.sum(1, keepdims=True)
    V = np.asarray(P, 'f8')[tris[k]]
    p3 = np.einsum('qk,qkc->qc', bary, V)
    E1, E2 = V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]
    # обратная к [e1 e2]: (b1, b2) = inv · (x, y)
    i00, i01, i10, i11 = e2[:, 1] / det, -e2[:, 0] / det, -e1[:, 1] / det, e1[:, 0] / det
    dx = E1 * i00[:, None] + E2 * i10[:, None]
    dy = E1 * i01[:, None] + E2 * i11[:, None]
    if flat.any():
        dx[flat], dy[flat] = np.median(dx[~flat], 0), np.median(dy[~flat], 0)
    return ys, xs, p3, p3 + dx, p3 + dy


def place(limb, edit, name, S):
    side = limb.sides[name]
    ys, xs, p3, px, py = _raster(edit.UV[:, :2], edit.P, edit.tris[side.rows].astype('i8'), S)
    return Texels(ys, xs, np.full(len(ys), SIDES.index(name), 'i1'), p3, px, py)


@functools.lru_cache(maxsize=None)
def _texels(limb_id, S):
    limb = _LIMBS[limb_id]
    parts = [place(limb, limb.edit, n, S) for n in SIDES]
    seen = np.zeros(S * S, bool)
    keep = []
    for t in parts:
        k = t.ys.astype('i8') * S + t.xs
        fresh = ~seen[k]
        seen[k[fresh]] = True
        keep.append(t.take(fresh))
    return Texels(*(np.concatenate([getattr(t, f) for t in keep]) for f in ('ys', 'xs', 'side', 'p3', 'px', 'py')))


_LIMBS = {}


def texels(limb, edit, S):
    """Точки атласа под обоими кусками; общие точки считаются по левой стороне (место то же — проверка 4)."""
    if edit is not limb.edit:
        raise ValueError('места точек атласа считаются по оригиналу, с которым найдена конечность')
    _LIMBS[id(limb)] = limb
    return _texels(id(limb), S)


@functools.lru_cache(maxsize=None)
def _orig_edits():
    pkg = gl._orig_package()
    return gl.Edit.load(pkg, gl.BODY), gl.Edit.load(pkg, gl.HAT)


@functools.lru_cache(maxsize=None)
def covered(S):
    """Точки атласа Raiden_B_* под треугольниками тела (кроме секций глаз и рта) и шляпы в оригинале."""
    body, hat = _orig_edits()
    rows = np.concatenate([gl.section_rows(body, i) for i in range(len(body.mesh.sections))
                           if i not in _eye_sections(body)])
    m = gl.texel_mask(body.UV[:, :2], body.tris[rows], S)
    return m | gl.texel_mask(hat.UV[:, :2], hat.tris, S)


def island(limb, edit, S):
    rows = np.concatenate([s.rows for s in limb.sides.values()])
    return gl.texel_mask(edit.UV[:, :2], edit.tris[rows], S)


def _blocks(mask):
    S = mask.shape[0]
    b = mask.reshape(S // 4, 4, S // 4, 4).any((1, 3))
    return np.repeat(np.repeat(b, 4, 0), 4, 1)


def free_space(limb, S):
    """Пустое место атласа, куда можно разогнать краску: не под треугольниками и не в блоках BC7 4×4, где
    есть чужие точки (перекодирование блока задело бы их)."""
    cov = covered(S)
    return ~cov & ~_blocks(cov & ~island(limb, limb.edit, S))


def _dilate(m):
    p = np.pad(m, 1)
    return (p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
            | p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:])


def bleed(a, painted, free, r):
    """Разгоняет краску на r точек в free: каждая новая точка — среднее закрашенных соседей по кресту.
    Возвращает маску закрашенного вместе с разгоном."""
    filled = painted.copy()
    S = a.shape[0]
    for _ in range(r):
        grow = _dilate(filled) & free & ~filled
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
    return filled


# --- краска ---

@functools.lru_cache(maxsize=None)
def _hat_brim_mask():
    _, hat = _orig_edits()
    cone = gl.components(hat, gl.section_rows(hat, 0))[0]       # конус с полями; каркас забирают другие вещи
    return gl.texel_mask(hat.UV[:, :2], hat.tris[cone], 2048) & ~gear_scorch.footprint()   # без копоти


def hat_straw(diff):
    """Солома шляпы в атласе основы: медиана цвета под конусом шляпы (RGB, 0..255)."""
    a = np.asarray(diff.convert('RGB'), 'f8')
    return np.median(a[_hat_brim_mask()], 0)


def rope(across, along, width, aa):
    """Витой шнур: across — см от оси шнура, along — см вдоль него, aa — ширина сглаживания края (см).
    -> (покрытие 0..1, множитель яркости, высота над кожей в см)."""
    across, along = np.asarray(across, 'f8'), np.asarray(along, 'f8')
    half = width / 2
    cov = np.clip((half - np.abs(across)) / np.maximum(aa, 1e-6) + 0.5, 0, 1)
    prof = np.sqrt(np.clip(1 - (across / half) ** 2, 0, 1))
    phase = np.mod((along + across * ROPE_TWIST) / ROPE_PERIOD, 1.0)
    strand = np.sin(np.pi * phase) ** 0.7
    tone = 0.62 + 0.38 * prof * (0.45 + 0.55 * strand)
    h = half * ROPE_RISE * prof * (0.8 + 0.2 * strand)
    return cov, tone, h


def grain(p3, seed, fine=False):
    """Шум кожи по месту на модели (без швов развёртки): крупные пятна или мелкое зерно, -0.5..0.5."""
    if fine:
        return vnoise3(p3, 3.2, seed) - 0.5
    return 0.65 * (vnoise3(p3, 0.35, seed) - 0.5) + 0.35 * (vnoise3(p3, 1.1, seed + 1) - 0.5)


def p2_tint(rgb):
    """Имитация оттенка второго игрока на основном слое: обесцветить и умножить на P2_TINT."""
    lum = np.asarray(rgb, 'f8') @ np.array(LUMA)
    return np.clip(lum[:, None] * np.array(P2_TINT), 0, 255)


def _encode_normals(n):
    return np.clip(np.round(_unit(n) * 127.5 + 127.5), 0, 255)


def paint(pkg, limb, item, alt_trim=False):
    """Краска вещи по месту на конечности. item — модуль вещи с функциями:
    inside(s, a) -> bool, look(s, a, p3, aa, straw) -> (rgb, ao, trim), height(s, a, p3) -> см.
    Diff: цвет и затенение (A); Norm: рельеф height (в осях развёртки: xy — минус наклон высоты по точкам
    атласа, проверено по Raiden_B_Norm против затенения); Pmsk — только при alt_trim: A = 255 под отделкой
    (trim), остальные каналы как в основе. -> ({текстура: картинка}, маска краски 2048 с разгоном, по всем
    текстурам: точка Norm 4096 задевает точку маски под собой)."""
    src = gl.read_textures(pkg, [DIFF, NORM] + ([PMSK] if alt_trim else []))
    straw = hat_straw(src[DIFF])
    out, mask = {}, None
    for name, img in src.items():
        S = img.size[0]
        t = texels(limb, limb.edit, S)
        s, a = limb.coords(t, t.p3)
        sel = item.inside(s, a)
        t, s, a = t.take(sel), s[sel], a[sel]
        arr = np.asarray(img.convert('RGBA'), 'f8').copy()
        aa = np.linalg.norm(t.px - t.p3, axis=1)
        if name == NORM:
            h0 = item.height(s, a, t.p3)
            slope = []
            for q in (t.px, t.py):
                sq, aq = limb.coords(t, q)
                slope.append((item.height(sq, aq, q) - h0) / np.maximum(np.linalg.norm(q - t.p3, axis=1), 1e-6))
            g = np.clip(np.stack(slope, 1), -MAX_SLOPE, MAX_SLOPE)
            arr[t.ys, t.xs, :3] = _encode_normals(np.c_[-g, np.ones(len(g))])
        else:
            rgb, ao, trim = item.look(s, a, t.p3, aa, straw)
            if name == DIFF:
                arr[t.ys, t.xs, :3] = rgb
                arr[t.ys, t.xs, 3] = ao
            else:
                arr[t.ys, t.xs, 3] = arr[t.ys, t.xs, 3] * (1 - trim) + 255 * trim
        painted = np.zeros((S, S), bool)
        painted[t.ys, t.xs] = True
        rgb0 = arr[..., :3].copy()
        filled = gl.pool_mask(bleed(arr, painted, free_space(limb, S), BLEED_PX * S // 2048), 2048)
        mask = filled if mask is None else mask | filled
        if name == PMSK:
            arr[..., :3] = rgb0          # у маски меняется только выбор слоя, и в разгоне тоже
        out[name] = Image.fromarray(np.clip(np.round(arr), 0, 255).astype('u1'), 'RGBA')
    return out, mask


def item_mask(limb, item):
    """Маска вещи на атласе 2048 — точки, которые пишет paint: зона вещи в Diff (2048) и в Norm (4096) с разгоном
    в пустое место. Считается без цвета: где ляжет разгон, зависит только от зоны и пустого места."""
    out = np.zeros((2048, 2048), bool)
    for S in (2048, 4096):
        filled = bleed(np.zeros((S, S, 1)), zone_mask(limb, item, S), free_space(limb, S), BLEED_PX * S // 2048)
        out |= gl.pool_mask(filled, 2048)
    return out


def zone_mask(limb, item, S=2048):
    """Точки атласа, которые красит вещь (без разгона в пустое место)."""
    t = texels(limb, limb.edit, S)
    s, a = limb.coords(t, t.p3)
    m = np.zeros((S, S), bool)
    sel = item.inside(s, a)
    m[t.ys[sel], t.xs[sel]] = True
    return m


# --- листы ---

def view(direction):
    """(yaw, pitch) камеры gl.Model.shot, которая стоит в стороне direction и смотрит на центр кадра."""
    x, y, z = _unit(direction)
    return float(np.arctan2(-y, x)), float(np.arcsin(np.clip(z, -1, 1)))


def _section_texels(pkg, S=2048):
    e = gl.Edit.load(pkg, gl.BODY)
    return gl.texel_mask(e.UV[:, :2], e.tris[gl.section_rows(e, SECTION)], S)


def looks(path):
    """Картинки для gl.Model.tex: 'plain' — Diff как есть; 'relief' — с затенением и рельефом карты нормалей
    (приблизительно); 'p2' — то же, но основной слой секции 1 (A < 128 в Pmsk) как у второго игрока."""
    from mkx_package import Package
    pkg = Package.load(path)
    tex = gl.read_textures(pkg)
    D = np.asarray(tex[DIFF], 'f8')
    n = (np.asarray(tex[NORM], 'f8')[..., :3] - 127.5) / 127.5
    S = D.shape[0]
    f = n.shape[0] // S
    n = _unit(n.reshape(S, f, S, f, 3).mean((1, 3)))
    L = _unit(RELIEF_LIGHT)
    shade = np.clip(n @ L, 0, None) / L[2]
    k = (1 - RELIEF_AO + RELIEF_AO * D[..., 3] / 255) * shade
    plain = D[..., :3]
    out = {'plain': plain}
    p2 = plain.copy()
    m = _section_texels(pkg, S) & (np.asarray(tex[PMSK])[..., 3] < P2_LAYER)
    p2[m] = p2_tint(p2[m])
    out['relief'] = plain * k[..., None]
    out['p2'] = p2 * k[..., None]
    return {key: Image.fromarray(np.clip(np.round(v), 0, 255).astype('u1'), 'RGB') for key, v in out.items()}


class Shots:
    """Кадры одного пакета: модель грузится один раз, текстура меняется по виду (looks)."""

    def __init__(self, path):
        self.model = gl.Model(path)
        self.looks = looks(path)

    def shot(self, look, direction, center, scale, pose=None, size=(600, 600)):
        self.model.tex = self.looks[look]
        yaw, pitch = view(direction)
        return self.model.shot(yaw, center, scale, pose=pose, size=size, pitch=pitch)

    def center(self, verts, pose=None):
        P = self.model.posed(pose)[0]
        return P[np.asarray(verts)].mean(0)


SHOT = (560, 560)
SCALE = {'fore': 15.0, 'shin': 11.5}          # точек на см в крупных кадрах
FULL = ((0.0, 0.0, 118.0), 2.2)               # кадр во весь рост: центр (см) и масштаб


@functools.lru_cache(maxsize=None)
def orig_limb(kind):
    return find_limb(_orig_edits()[0], kind)


def _cells(kind, a, b, c):
    """Кадры листа: (подпись, Shots, вид, направление камеры, поза, центр-кусок или None — весь рост)."""
    side = orig_limb(kind).sides['Left']
    if kind == 'fore':
        out, down, palm = side.e2, -side.e2, -side.e1
        dorsal = side.e1
        rows = [
            ('До: тыльная сторона', a, 'relief', dorsal, None),
            ('После: тыльная сторона', b, 'relief', dorsal, None),
            ('После: сбоку', b, 'relief', out + 0.4 * dorsal, None),
            ('После: снизу (шов развёртки)', b, 'relief', palm, None),
            ('До: локоть согнут', a, 'relief', (0.2, -1.0, 0.25), 'elbows'),
            ('После: локоть согнут', b, 'relief', (0.2, -1.0, 0.25), 'elbows'),
            ('После: руки вниз', b, 'relief', (1.0, -0.7, 0.15), 'arms_down'),
            ('После: руки вверх', b, 'relief', (1.0, -0.5, 0.1), 'arms_up'),
        ]
    else:
        front, outer = side.e1, side.e2
        rows = [
            ('До: спереди', a, 'relief', front, None),
            ('После: спереди', b, 'relief', front, None),
            ('После: снаружи', b, 'relief', outer, None),
            ('После: сзади', b, 'relief', -front, None),
            ('До: колено согнуто', a, 'relief', (0.15, -1.0, 0.1), 'knees'),
            ('После: колено согнуто', b, 'relief', (0.15, -1.0, 0.1), 'knees'),
            ('После: колено согнуто, 3/4', b, 'relief', (1.0, -0.8, 0.2), 'knees'),
            ('После: во весь рост, 3/4', b, 'relief', (1.0, -0.8, 0.1), 'full'),
        ]
        down = None
    view_p2 = rows[1][3]
    rows += [('После: только Diff (gl.Model как есть)', b, 'plain', view_p2, None),
             ('Второй игрок, имитация: до', a, 'p2', view_p2, None),
             ('Второй игрок, имитация: обычная сборка', b, 'p2', view_p2, None)]
    if c is not None:
        rows.append(('Второй игрок, имитация: alt_trim', c, 'p2', view_p2, None))
    return rows


def render_sheet(key, base, built, path, alt=None):
    """Лист «до / после» из собранных пакетов: крупно, в позах, имитация окраски второго игрока."""
    kind = 'fore' if key == 'bracers' else 'shin'
    a, b = Shots(base), Shots(built)
    c = Shots(alt) if alt else None
    verts = orig_limb(kind).sides['Left'].verts
    cells = []
    for label, shots, look, direction, pose in _cells(kind, a, b, c):
        if pose == 'full':
            img = shots.shot(look, direction, FULL[0], FULL[1], size=SHOT)
        else:
            p = gl.POSES[pose] if pose else None
            img = shots.shot(look, direction, shots.center(verts, p), SCALE[kind], pose=p, size=SHOT)
        cells.append((img, label))
    title = {'bracers': 'Наручи', 'shins': 'Поножи'}[key]
    return gl.sheet(cells, 4, path, f'{title} (из собранного пакета; Diff + затенение + карта нормалей, приблизительно)')
