"""Эскизы идей для «Набора 1»: каменная маска, предплечья, плиты на спине, пояс с коленями, свечение.

Запуск: ../../../../.venv/bin/python ideas_sketch.py [mask arms back belt glow all]. Картинки — в img/idea_*.jpg.
Черновик: форма и цвет показаны на модели из собранного пакета, в игру отсюда ничего не идёт.
"""
import os
import sys

import numpy as np

from ideas_lib import HERE, Model, sheet, vnoise3
from druza_mesh import free_rects
from druza_testlib import load_original
from slots import MeshEdit, find_slot

IMG = os.path.join(HERE, 'img')


def _lum(c):
    return c @ np.array([0.30, 0.59, 0.11], 'f4')


def _stone(m, old, p, keep=0.75, gain=1.0, crack=0.5, zoom=1.0, seed=3):
    """Камень вместо старой краски: рисунок камня по развёртке (p[:, 3:5]), старые тени и прорези остаются,
    сверху трещины по месту в пространстве (p[:, :3])."""
    lo, hi = m.rock()
    span = (hi - lo) * zoom
    rock = m.rock_color(p[:, 3] / span[0], p[:, 4] / span[1], tile=1.0, gain=gain)
    lum = _lum(old)
    shade = np.clip(lum / max(float(np.median(lum)), 1.0), 0.15, 1.5)
    out = rock * (1 - keep + keep * shade)[:, None]
    n = np.abs(vnoise3(p[:, :3], 0.30, seed) - 0.5) + 0.35 * np.abs(vnoise3(p[:, :3], 0.85, seed + 1) - 0.5)
    line = np.clip(1 - n / 0.030, 0, 1)
    return out * (1 - crack * line)[:, None]


def _paint_stone(m, tris, weight=None, pos=None, **kw):
    w = np.ones(len(m.P)) if weight is None else weight
    local = np.concatenate([m.P if pos is None else pos, m.UV], 1)
    m.paint(tris, w, local, lambda old, p: _stone(m, old, p, **kw))


# --- 1. маска ---------------------------------------------------------------------------------------------------

def idea_mask(m):
    parts = [(t, v) for t, v, bone in m.parts(0) if bone == 'Mask']
    tris = np.concatenate([t for t, _ in parts])
    v = np.unique(tris)
    P0 = m.P[v].copy()
    _paint_stone(m, tris, keep=0.7, gain=1.1, crack=0.75)
    # грубая поверхность: общая шероховатость и два скола — на левой скуле и у подбородка справа
    g = np.unique(np.round(P0, 3), axis=0, return_inverse=True)[1].ravel()
    bump = (vnoise3(P0, 0.55, 21) - 0.5) * 0.9 + (vnoise3(P0, 1.3, 22) - 0.5) * 0.35
    for c, r, depth in (((16.0, -6.5, 199.5), 3.0, 0.7), ((17.0, 4.5, 191.0), 2.6, 0.6)):
        d = np.linalg.norm(P0 - np.array(c), axis=1)
        bump -= depth * np.clip(1 - d / r, 0, 1) ** 0.6
    bump = (np.bincount(g, bump) / np.bincount(g))[g]
    # сдвиг — от центра головы, а не по нормали: у маски есть изнанка с обратными нормалями, и по нормалям
    # лицевая сторона с изнанкой разъехались бы навстречу друг другу
    n = P0 - np.array([2.0, 0.0, 197.0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    moved = np.zeros(len(m.P), bool)
    moved[v] = True
    m.P[v] = P0 + n * bump[:, None]
    m.renormal((0,), moved)
    return m


# --- 2. предплечья и кулаки ---------------------------------------------------------------------------------------

# ярус: начало и конец вдоль руки (доли длины), полуширина в градусах от тыльной стороны, высота в см
FORE_TIERS = [(0.03, 0.42, 150.0, 2.7), (0.36, 0.72, 150.0, 2.6), (0.66, 1.00, 150.0, 2.4)]
HAND_TIERS = [(0.02, 0.92, 80.0, 1.1)]


def _field(p, a0, a1, tiers, chevron):
    """Пластины внахлёст на тыльной стороне руки от a0 к a1: в точках p — направление наружу, высота и доля s
    внутри пластины (0 у верхнего края, 1 у нижней кромки). Считается и по вершинам, и по точкам текстуры."""
    axis = a1 - a0
    length = np.linalg.norm(axis)
    axis = axis / length
    up = np.array([0, 0, 1.0]) - axis[2] * axis
    up /= np.linalg.norm(up)
    front = np.cross(axis, up)
    rel = p - a0
    t = rel @ axis / length
    radial = rel - np.outer(rel @ axis, axis)
    r = np.linalg.norm(radial, axis=1)
    theta = np.degrees(np.arctan2(radial @ front, radial @ up))
    height, s_all, gap = np.zeros(len(p)), np.zeros(len(p)), np.zeros(len(p))
    prev = None
    for t0, t1, half, h in tiers:
        a = np.clip(np.abs(theta) / half, 0, 1)
        s = (t - (t0 + chevron * (1 - a))) / (t1 - t0)
        inside = (s >= 0) & (s <= 1) & (np.abs(theta) < half)
        hk = h * (0.12 + 0.88 * np.clip(s, 0, 1) ** 2) * np.clip((half - np.abs(theta)) / 25, 0, 1) * inside
        over = hk > height
        # s, с которого пластина выходит из-под кромки предыдущей
        seen = 0.0 if prev is None else (prev - t0) / (t1 - t0)
        height[over], s_all[over], gap[over] = hk[over], s[over], (s[over] - seen) * (t1 - t0) * length
        prev = t1
    return radial / np.maximum(r, 1e-6)[:, None], height, s_all, gap


def idea_arms(m):
    skin = m.verts(2, 3)
    P0 = m.P.copy()
    height = np.zeros(len(P0))
    for side, name in ((-1, 'Left'), (1, 'Right')):
        elbow, hand = m.bones[name + 'ForeArm'], m.bones[name + 'Hand']
        knuckles = [m.bones[f'{name}Hand{f}1'] for f in ('Index', 'Middle', 'Ring', 'Pinky')]
        sel = skin[(P0[skin, 1] * side > 50)]
        frames = ((elbow, hand, FORE_TIERS, 0.10), (hand, np.mean(knuckles, 0), HAND_TIERS, 0.0))
        for a0, a1, tiers, chev in frames:
            d, h, _, _ = _field(P0[sel], a0, a1, tiers, chev)
            better = h > height[sel]
            m.P[sel[better]] = P0[sel[better]] + d[better] * h[better, None]
            height[sel[better]] = h[better]
        # костяшки: бугор над каждым суставом, только на тыльной стороне кисти
        back = np.cross(np.mean(knuckles, 0) - hand, knuckles[0] - knuckles[3])
        back = back / np.linalg.norm(back) * np.sign(back[2])
        for k in knuckles:
            dist = np.linalg.norm(P0[sel] - (k + back * 1.6), axis=1)
            b = 1.5 * np.exp(-(dist / 1.5) ** 2) * (m.N[sel] @ back > 0.1)
            m.P[sel] += back * b[:, None]
            height[sel] = np.maximum(height[sel], b)

        # щель под кромкой пластины и светлая кромка рисуются по точкам текстуры: сетка предплечья редкая
        # (кольцо вершин через 3 см), по вершинам граница пластин вышла бы размытой
        def lines(old, p, frames=frames):
            dark, lip = np.zeros(len(p)), np.zeros(len(p))
            best = np.zeros(len(p))
            for a0, a1, tiers, chev in frames:
                _, h, s, gap = _field(p, a0, a1, tiers, chev)
                win = h > best
                best[win] = h[win]
                dark[win] = np.clip(1 - gap[win] / 1.3, 0, 1)        # тень под кромкой: первые 1,3 см пластины
                lip[win] = np.clip((s[win] - 0.90) / 0.10, 0, 1)
            return old * ((1 - 0.8 * dark) * (1 + 0.22 * lip))[:, None]

        tris = np.concatenate([m.tris(2), m.tris(3)])
        tris = tris[(P0[tris[:, 0], 1] * side > 50)]
        m.paint(tris, np.ones(len(P0)), P0, lines)
    m.renormal((2, 3), height > 0.05)
    return m


# --- 3. плиты на спине ------------------------------------------------------------------------------------------

# плита: верх и низ по высоте (см), полуширина сверху и снизу, толщина
BACK_SLABS = [(171.0, 161.0, 8.6, 7.4, 2.3), (163.5, 153.5, 7.6, 6.4, 2.4), (156.0, 146.5, 6.6, 5.2, 2.4), (149.0, 139.5, 5.4, 3.6, 2.2)]


def _back_x(m, z):
    """Где спина по оси X на высоте z: самая задняя точка тела и ремней у позвоночника (без капюшона)."""
    v = m.verts(2, 3, 6, 7)
    near = v[(np.abs(m.P[v, 1]) < 6) & (np.abs(m.P[v, 2] - z) < 3.5) & (m.P[v, 0] < 0)]
    return m.P[near, 0].min()


def _slab(m, z1, z0, w1, w0, thick, k):
    """Щиток-позвонок: шестиугольная площадка с ребром посередине и скошенными краями, грани плоские."""
    x1, x0 = _back_x(m, z1 - 1.5), _back_x(m, z0 + 1.5)
    zm, xm = (z1 + z0) / 2 + 1.0, (x1 + x0) / 2
    # низ плиты приподнят над телом сильнее верха: плиты лежат внахлёст, как черепица
    top = np.array([[x1 - thick * 0.7, -w1 * 0.5, z1], [x1 - thick * 0.7, w1 * 0.5, z1], [xm - thick, w1, zm],
                    [x0 - thick * 1.3, w0 * 0.55, z0], [x0 - thick * 1.3, -w0 * 0.55, z0], [xm - thick, -w1, zm]])
    rng = np.random.default_rng(40 + k)
    top[:, 0] += rng.uniform(-0.3, 0.3, 6)
    top[:, 1:] += rng.uniform(-0.35, 0.35, (6, 2))
    c = top.mean(0)
    base = c + (top - c) * 1.2
    base[:, 0] = np.array([x1, x1, xm, x0 - thick * 0.4, x0 - thick * 0.4, xm]) + 0.8
    peak = c + np.array([-0.9, 0, 0.8])
    lo, hi = m.rock()
    tw = lambda x: 1 - np.abs(np.mod(x, 2) - 1)
    pos, nrm, tris, uvs = [], [], [], []

    def face(pts):
        pts = np.array(pts)
        n = np.cross(pts[1] - pts[0], pts[2] - pts[0])
        n /= np.linalg.norm(n)
        if n @ (pts.mean(0) - (c + np.array([3.0, 0, 0]))) < 0:
            n = -n
        # рисунок камня кладётся в плоскости грани, иначе на скосах он вытянется полосами
        e1 = np.cross(n, [0, 0, 1.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        b = len(pos)
        pos.extend(pts)
        nrm.extend([n] * len(pts))
        # без зеркального повтора: у грани всего 3–4 вершины, повтор между ними не уложится
        shift = np.array([0.12 * (k % 2) - 0.06, 0.10 * ((k + 1) % 2) - 0.05])
        local = 0.5 + shift + np.stack([(pts - c) @ e1, (pts - c) @ e2], 1) / 26
        uvs.extend(lo + np.clip(local, 0.02, 0.98) * (hi - lo))
        tris.extend((b, b + i, b + i + 1) for i in range(1, len(pts) - 1))

    for i in range(6):
        j = (i + 1) % 6
        face([peak, top[i], top[j]])
        face([top[i], top[j], base[j], base[i]])
    return np.array(pos, 'f4'), np.array(nrm, 'f4'), np.array(tris), np.array(uvs, 'f4'), 0.0, 0.0


def idea_back(m):
    m.tex0
    for k, slab in enumerate(BACK_SLABS):
        m.extras.append(_slab(m, *slab, k))
    return m


# --- 4. пояс и колени -------------------------------------------------------------------------------------------

def _knee(p, knee):
    """Расстояние до центра наколенника в долях его размера: 1 — на кромке. Щиток сужается книзу."""
    dy, dz = (p[:, 1] - knee[1]) / 7.0, (p[:, 2] - (knee[2] + 1.5)) / 9.5
    dy = dy / np.where(dz < 0, 1 - 0.40 * np.clip(-dz, 0, 1), 1.0)
    return np.sqrt(dy ** 2 + dz ** 2), dy


def idea_belt(m):
    plate = np.concatenate([t for t, v, bone in m.parts(0) if bone.startswith('C_') and 'DragJoint' in bone and len(t) > 300])
    _paint_stone(m, plate, keep=0.8, gain=1.05, crack=0.6, seed=7)
    cloth = m.verts(1)
    P0 = m.P.copy()
    front = np.zeros(len(P0), bool)
    front[cloth[P0[cloth, 0] > 1.0]] = True       # передняя половина штанины; по нормалям нельзя — складки смотрят вбок
    moved = np.zeros(len(P0), bool)
    for side in (-1, 1):
        knee = m.bones[('Left' if side < 0 else 'Right') + 'Knee_helper']
        sel = cloth[front[cloth] & (P0[cloth, 1] * side > 0)]
        rr, dy = _knee(P0[sel], knee)
        f = np.clip((1 - rr) / 0.18, 0, 1)
        f = f * f * (3 - 2 * f)
        m.P[sel, 0] += f * (2.6 + 0.6 * np.exp(-(dy / 0.22) ** 2))      # плита с продольным ребром посередине
        moved[sel] = f > 0.02

        def stone(old, p, knee=knee):
            rr, _ = _knee(p, knee)
            w = np.clip((1.0 - rr) / 0.04, 0, 1)[:, None]
            shadow = np.clip(1 - np.abs(rr - 1.07) / 0.09, 0, 1)[:, None]      # тень вокруг кромки щитка
            return _stone(m, old, p, keep=0.15, gain=1.05, crack=0.6, seed=9) * w + old * (1 - 0.6 * shadow) * (1 - w)

        tris = m.tris(1)
        tris = tris[front[tris].all(1) & (P0[tris[:, 0], 1] * side > 0)]
        rr3 = _knee(P0[tris.ravel()], knee)[0].reshape(-1, 3)
        m.paint(tris[(rr3 < 1.5).any(1)], np.ones(len(P0)), np.concatenate([P0, m.UV], 1), stone)
    m.renormal((1,), moved)
    return m


# --- 5. свечение ------------------------------------------------------------------------------------------------

def idea_glow(m):
    edit = MeshEdit.load(load_original())
    _, (u0, v0, u1, v1) = free_rects(edit, find_slot(edit, 1))
    t = m.tris(0)
    uv = np.mod(m.UV[t], 1.0)
    inside = ((uv[..., 0] > u0 - 1e-3) & (uv[..., 0] < u1 + 1e-3) & (uv[..., 1] > v0 - 1e-3) & (uv[..., 1] < v1 + 1e-3)).all(1)
    real = np.ptp(t, axis=1) > 0
    m.emissive[0] = (np.where(inside & real)[0], 0.9)
    return m


# --- листы ------------------------------------------------------------------------------------------------------

def pair(base, new, shots, path, title, labels=('Сейчас', 'С идеей'), pose=None, kw_base=None, kw_new=None):
    cells = []
    if pose:
        base, new = base.pose(pose), new.pose(pose)
    for shot in shots:
        cells.append((base.shot(*shot, **(kw_base or {})), labels[0]))
        cells.append((new.shot(*shot, **(kw_new or {})), labels[1]))
    return sheet(cells, 2, path, title)


def main(which):
    base = Model()
    base.tex0
    pi = np.pi
    todo = {
        'mask': (idea_mask, [(0.0, (0, 0, 199), 26), (0.75, (0, 0, 199), 26)], '1. Каменная маска'),
        'arms': (idea_arms, [(1.5, (5, -30, 118), 11.5), (0.7, (5, -22, 122), 9.5)], '2. Каменные предплечья и кулаки (руки опущены)'),
        'back': (idea_back, [(pi, (0, 0, 156), 10), (pi - 1.05, (0, 0, 156), 10)], '3. Плиты на спине'),
        'belt': (idea_belt, [(0.25, (0, 0, 84), 7.6), (0.95, (0, 0, 84), 7.6)], '4. Пояс и колени'),
    }
    for key, (fn, shots, title) in todo.items():
        if key in which:
            print(pair(base, fn(base.copy()), shots, os.path.join(IMG, f'idea_{key}.jpg'), title, pose=62 if key == 'arms' else None))
    if 'glow' in which:
        g = idea_glow(base.copy())
        shots = [(0.45, (0, 0, 176), 9.5), (pi - 0.5, (0, 0, 176), 9.5)]
        print(pair(g, g, shots, os.path.join(IMG, 'idea_glow.jpg'), '5. Свечение кристаллов (тёмная арена)',
                   kw_base={'dim': 0.55}, kw_new={'dim': 0.55, 'glow': True}))
    if 'all' in which:
        a = idea_belt(idea_back(idea_arms(idea_mask(base.copy()))))
        shots = [(0.35, (0, 0, 118), 3.55), (pi - 0.45, (0, 0, 118), 3.55)]
        print(pair(base, a, shots, os.path.join(IMG, 'idea_all.jpg'), 'Всё каменное вместе: маска, предплечья, спина, пояс и колени',
                   labels=('Сейчас', 'Со всеми идеями')))


if __name__ == '__main__':
    main(sys.argv[1:] or ['mask', 'arms', 'back', 'belt', 'glow', 'all'])
