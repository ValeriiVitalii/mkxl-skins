"""Плиты на спине «Набора 1» (ключ back): четыре каменных щитка-«позвонка» внахлёст вдоль позвоночника,
по эскизу ideas_sketch.idea_back. Без кристаллов.

Щитки — новая жёсткая геометрия в свободных вершинах слотов плеч: «Друза» занимает в каждом слоте 544 вершины
из 628, оставшиеся 84 на сторону (два щитка по 42 вершины) и вырожденные строки треугольников слота получают
щитки. Число вершин и индексов не меняется. Развёртка смотрит в прямоугольник камня плиты «Друзы»: там уже лежит
камень с предплечья основы, поэтому текстуры не перекрашиваются, а на расцветке щитки берут её камень.

Запуск: ../../../../.venv/bin/python set1_back.py — собирает OUT из BASE и рисует листы SHEET и BEND_SHEET.
"""
import os
import struct
from dataclasses import dataclass

import numpy as np

from donor import ROOT       # первым: добавляет корень проекта в путь импорта
from druza_mesh import _rows, free_rects
from slots import find_slot

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, 'build', 'druza-skins', 'tremor-set1', 'belt', 'CHAR_Tremor_A.xxx')   # только читать
ORIGINAL = os.path.join(ROOT, 'backup', 'CHAR_Tremor_A.xxx')                            # только читать
OUT = os.path.join(HERE, 'build', 'set1-tests', 'back', 'CHAR_Tremor_A.xxx')
SHEET = os.path.join(HERE, 'img', 'set1_back_build.jpg')
BEND_SHEET = os.path.join(HERE, 'img', 'set1_back_bend.jpg')

# щиток: верх и низ по высоте, полуширина сверху и снизу, толщина (см). Таблица эскиза (верх 171, низ 139.5)
# сжата по высоте: капюшон лежит на коже до z 164.2, и верхний щиток эскиза протыкал бы его
SLABS = [(162.5, 155.2, 8.6, 7.4, 2.3), (157.0, 149.7, 7.6, 6.4, 2.4), (151.5, 144.6, 6.6, 5.2, 2.4),
         (146.4, 139.5, 5.4, 3.6, 2.2)]
SLAB_BONES = ('Spine3', 'Spine3', 'Spine3', 'Spine1')     # по движению кожи под щитком в наклонах (follow_error)
SLAB_SIDES = (1, 1, -1, -1)       # в свободные вершины слота какого плеча пишется щиток: по два на сторону

TOP_RAISE, MID_RAISE, LOW_RAISE = 0.7, 1.0, 1.3   # подъём над спиной верхней кромки, середины, нижней кромки (доли толщины)
TOP_HALF, LOW_HALF = 0.5, 0.55    # полуширина верхней и нижней кромки площадки, доли полуширины щитка
MID_UP = 1.0                      # см: боковые углы площадки выше середины щитка
EDGE_IN = 1.5                     # см: высота спины под кромкой берётся на столько внутрь щитка
SPINE_HALF, SPINE_DZ = 6.0, 3.5   # см: окно у позвоночника, где ищется самая задняя точка тела и ремней
BASE_GROW = 1.2                   # основание шире и выше площадки (скос)
SINK = 0.8                        # см: основание утоплено в тело, чтобы не было щели
EDGE_SAMPLES = 21                 # точек на кромке основания, по которым ищется тело под ней
PEAK = (-0.9, 0.0, 0.8)           # см: пик-ребро относительно середины площадки
JITTER_X, JITTER_YZ, SEED = 0.3, 0.35, 40     # см: случайный сдвиг вершин площадки; зерно — SEED + номер щитка
INNER = 3.0                       # см: точка внутри тела перед серединой щитка — грани смотрят прочь от неё
HOOD_GAP = 0.5                    # см: верх щитков ниже нижнего края капюшона
BODY_SECTIONS = (2, 3, 6, 7)      # тело и ремни

UV_PX_PER_CM = 12.0               # точек атласа 2048 на сантиметр щитка: камень мельче, чем на плите «Друзы» (7),
                                  # как в эскизе (13–17); больше не влезает — площадка верхнего щитка 18 см
UV_MARGIN_PX = 6                  # отступ развёртки от края прямоугольника камня
# где в свободном месте прямоугольника лежит участок каждого щитка (доли по u и v): у каждого свой рисунок
UV_PLACE = ((0.1, 0.0), (0.9, 0.36), (0.2, 0.68), (0.8, 1.0))


@dataclass
class Slab:
    pos: np.ndarray       # [42, 3] см
    nrm: np.ndarray       # [42, 3] нормаль грани
    tris: np.ndarray      # [18, 3] обход наружу
    uv: np.ndarray        # [42, 2] в атласе
    local: np.ndarray     # [42, 2] 0..1 по развёртке щитка — для второй развёртки
    top: np.ndarray       # [6, 3] площадка: верх слева, верх справа, бок справа, низ справа, низ слева, бок слева
    base: np.ndarray      # [6, 3] основание в теле, в том же порядке
    peak: np.ndarray      # [3]
    center: np.ndarray    # [3] середина площадки


def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def body_tris(edit):
    return edit.P.astype('f8')[edit.tris[_rows(edit, BODY_SECTIONS)].astype('i8')]


def back_x(edit, z):
    """Самая задняя точка тела и ремней у позвоночника на высоте z (как ideas_sketch._back_x)."""
    v = np.unique(edit.tris[_rows(edit, BODY_SECTIONS)])
    P = edit.P[v].astype('f8')
    near = (np.abs(P[:, 1]) < SPINE_HALF) & (np.abs(P[:, 2] - z) < SPINE_DZ) & (P[:, 0] < 0)
    return P[near, 0].min()


def back_surface(tris, yz):
    """x самой задней точки тела и ремней на луче вдоль x через каждую точку (y, z); tris — [m, 3, 3]."""
    t = tris[(tris[:, :, 0] < 0).all(1)]
    a = t[:, 0, 1:]
    v0, v1 = t[:, 1, 1:] - a, t[:, 2, 1:] - a
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    t, a, v0, v1, den = (x[np.abs(den) > 1e-9] for x in (t, a, v0, v1, den))
    out = np.full(len(yz), np.nan)
    for i, q in enumerate(np.asarray(yz, 'f8')):
        p = q - a
        u = (p[:, 0] * v1[:, 1] - v1[:, 0] * p[:, 1]) / den
        w = (v0[:, 0] * p[:, 1] - p[:, 0] * v0[:, 1]) / den
        hit = (u >= -1e-6) & (w >= -1e-6) & (u + w <= 1 + 1e-6)
        if hit.any():
            x = t[hit, 0, 0] + u[hit] * (t[hit, 1, 0] - t[hit, 0, 0]) + w[hit] * (t[hit, 2, 0] - t[hit, 0, 0])
            out[i] = x.min()
    return out


def _newell(pts):
    n = np.sum(np.cross(pts, np.roll(pts, -1, axis=0)), axis=0)
    return n / np.linalg.norm(n)


def _shape(edit, tris, row, k):
    """Площадка, основание и пик щитка k (см) — площадка и пик как в эскизе, основание по поверхности тела."""
    z1, z0, w1, w0, thick = row
    x1, x0 = back_x(edit, z1 - EDGE_IN), back_x(edit, z0 + EDGE_IN)
    zm, xm = (z1 + z0) / 2 + MID_UP, (x1 + x0) / 2
    # низ площадки приподнят над спиной сильнее верха: щитки лежат внахлёст, как черепица
    top = np.array([[x1 - thick * TOP_RAISE, -w1 * TOP_HALF, z1], [x1 - thick * TOP_RAISE, w1 * TOP_HALF, z1],
                    [xm - thick * MID_RAISE, w1, zm], [x0 - thick * LOW_RAISE, w0 * LOW_HALF, z0],
                    [x0 - thick * LOW_RAISE, -w0 * LOW_HALF, z0], [xm - thick * MID_RAISE, -w1, zm]])
    rng = np.random.default_rng(SEED + k)
    top[:, 0] += rng.uniform(-JITTER_X, JITTER_X, 6)
    top[:, 1:] += rng.uniform(-JITTER_YZ, JITTER_YZ, (6, 2))
    c = top.mean(0)
    base = c + (top - c) * BASE_GROW
    # кромка основания — прямая между углами, а спина под ней не плоская (ложбина позвоночника до 2 см):
    # угол уходит в тело на SINK под самой глубокой точкой двух своих кромок, иначе над ложбиной будет щель
    s = np.linspace(0, 1, EDGE_SAMPLES)[:, None]
    edges = np.stack([base[i, 1:] * (1 - s) + base[(i + 1) % 6, 1:] * s for i in range(6)])
    surf = back_surface(tris, edges.reshape(-1, 2)).reshape(6, -1)
    if np.isnan(surf).any():
        raise ValueError(f'щиток {k}: под основанием нет тела')
    deepest = surf.max(1)
    base[:, 0] = np.maximum(deepest, np.roll(deepest, 1)) + SINK
    return top, base, c + np.array(PEAK), c


def _faces(top, base, peak, c):
    """Грани щитка: 6 треугольников «пик — площадка» и 6 четырёхугольников скоса; у каждой грани свои вершины."""
    inner = c + np.array([INNER, 0, 0])
    faces = []
    for i in range(6):
        j = (i + 1) % 6
        for pts in (np.array([peak, top[i], top[j]]), np.array([top[i], top[j], base[j], base[i]])):
            n = _newell(pts)
            if n @ (pts.mean(0) - inner) < 0:
                pts, n = pts[::-1], -n
            faces.append((pts, n))
    return faces


def _layout(faces, top, c, k):
    """Развёртка в см. Площадка (6 граней вокруг пика) — одна проекция на плоскость щитка: трещины камня идут
    через её рёбра без разрыва. Скос сложен по своей верхней кромке зеркально внутрь площадки: на кромке
    рисунок продолжается, а вся развёртка щитка не выходит за развёртку площадки."""
    n = _newell(top)
    if n[0] > 0:
        n = -n                               # плоскость щитка смотрит назад, от тела
    e1 = _unit(np.cross(n, [0, 0, 1.0]))
    e2 = np.cross(n, e1)
    flat = lambda p: np.stack([(p - c) @ e1, (p - c) @ e2], -1)
    plate = flat(top)
    inside = plate.mean(0)
    local = []
    for pts, fn in faces:
        if len(pts) == 3:                    # грань площадки: пик и две вершины площадки
            local.append(flat(pts))
            continue
        # скос: две вершины на кромке площадки, две — основание в теле
        edge = [i for i, q in enumerate(pts) if np.min(np.linalg.norm(top - q, axis=1)) < 1e-9]
        a3, b3 = pts[edge[0]], pts[edge[1]]
        a2, b2 = flat(a3), flat(b3)
        d3, d2 = _unit(b3 - a3), b2 - a2
        r = np.linalg.norm(d2) / np.linalg.norm(b3 - a3)
        f1 = d2 / np.linalg.norm(d2)
        f2 = np.array([-f1[1], f1[0]])
        if f2 @ (inside - a2) < 0:
            f2 = -f2
        rel = pts - a3
        along = rel @ d3
        off = np.linalg.norm(rel - np.outer(along, d3), axis=1)
        local.append(a2 + np.outer(along * r, f1) + np.outer(off, f2))
    local = np.concatenate(local)
    if k % 2:
        local[:, 0] = -local[:, 0]           # соседние щитки — зеркально, чтобы рисунок не повторялся
    return local


def _place(local, rect, k):
    lo, hi = local.min(0), local.max(0)
    S = 2048
    r0 = np.array(rect[:2]) * S + UV_MARGIN_PX
    room = (np.array(rect[2:]) - np.array(rect[:2])) * S - 2 * UV_MARGIN_PX - (hi - lo) * UV_PX_PER_CM
    if (room < 0).any():
        raise ValueError(f'щиток {k} не помещается в прямоугольник камня: не хватает {-room.min():.0f} точек')
    start = r0 + np.array(UV_PLACE[k]) * room
    return (start + (local - lo) * UV_PX_PER_CM) / S, (local - lo) / (hi - lo)


def slabs(edit, rect):
    """Четыре щитка по таблице SLABS на спине модели edit; rect — прямоугольник камня в атласе (u0, v0, u1, v1)."""
    tris = body_tris(edit)
    out = []
    for k, row in enumerate(SLABS):
        top, base, peak, c = _shape(edit, tris, row, k)
        faces = _faces(top, base, peak, c)
        pos, nrm, tri, b = [], [], [], 0
        for pts, n in faces:
            pos.extend(pts)
            nrm.extend([n] * len(pts))
            tri.extend((b, b + i, b + i + 1) for i in range(1, len(pts) - 1))
            b += len(pts)
        uv, local = _place(_layout(faces, top, c, k), rect, k)
        out.append(Slab(np.array(pos, 'f8'), np.array(nrm, 'f8'), np.array(tri, 'i8'), uv, local, top, base, peak, c))
    return out


def stone_rect(orig):
    """Прямоугольник камня плиты «Друзы» в атласе; orig — меш оригинала (по нему «Друза» его и выбирала)."""
    return free_rects(orig, find_slot(orig, 1))[0]


# --- запись в меш --------------------------------------------------------------------------------------------------

@dataclass
class Back:
    slabs: list           # [Slab]
    verts: list           # номера вершин каждого щитка
    rows: list            # строки треугольников каждого щитка
    bones: list           # кость каждого щитка
    rect: tuple           # прямоугольник камня в атласе


def free_space(edit, slot):
    """Свободные вершины слота (на них не ссылается ни один невырожденный треугольник), его вырожденные строки
    и номера точек, которых нет ни у одной другой вершины меша."""
    live = np.zeros(len(edit.P), bool)
    live[edit.tris[np.ptp(edit.tris, axis=1) > 0].ravel()] = True
    verts = slot.verts[~live[slot.verts]]
    rows = slot.tri_rows[np.ptp(edit.tris[slot.tri_rows], axis=1) == 0]
    outside = np.ones(len(edit.P), bool)
    outside[verts] = False
    return verts, rows, sorted(set(slot.point_ids) - set(edit.PM[outside].tolist()))


def _write(edit, slab, verts, rows, bone, slot):
    from build_transplant import pack_skin
    from slots import _own_adjacency, tangent_frames
    ch = edit.mesh.chunks[0]
    if not (verts < ch.base_vertex + ch.rigid + ch.soft).all():
        raise ValueError('вершины щитка вне чанка 0')
    b = list(ch.bone_map).index(edit.names.index(bone))
    n = len(verts)
    edit.P[verts] = slab.pos
    edit.T[verts] = tangent_frames(slab.pos, slab.uv, slab.tris, slab.nrm)
    # одна кость с весом 255 — так записаны и родные жёсткие вершины чанка, и мягкие вершины «Друзы»
    edit.SK[verts] = pack_skin(np.array([[b, 0, 0, 0]] * n), np.array([[255, 0, 0, 0]] * n))
    edit.UV[verts, 0:2] = slab.uv
    edit.UV[verts, 2:4] = slot.uv1_lo + slab.local * (slot.uv1_hi - slot.uv1_lo)
    game = verts[slab.tris[:, [0, 2, 1]]]          # в буфере игры обход обратный
    edit.tris[rows] = game
    edit.adj[rows] = _own_adjacency(game)


def apply(edit, orig=None):
    """Пишет щитки в свободные вершины и вырожденные строки слотов плеч. orig — меш оригинала: по нему ищутся
    слоты и прямоугольник камня (в собранном пакете номера вершин и строк слотов те же)."""
    if orig is None:
        from mkx_package import Package
        from slots import MeshEdit
        orig = MeshEdit.load(Package.load(ORIGINAL))
    rect = stone_rect(orig)
    parts = slabs(edit, rect)
    back = Back(parts, [None] * len(parts), [None] * len(parts), list(SLAB_BONES), rect)
    for side in (-1, 1):
        slot = find_slot(orig, side)
        verts, rows, ids = free_space(edit, slot)
        ks = [k for k, s in enumerate(SLAB_SIDES) if s == side]
        nv, nt = sum(len(parts[k].pos) for k in ks), sum(len(parts[k].tris) for k in ks)
        if nv > len(verts) or nt > len(rows):
            raise ValueError(f'щитки не влезают в слот {side:+d}: {nv}/{len(verts)} вершин, {nt}/{len(rows)} строк')
        groups = np.unique(np.round(np.concatenate([parts[k].pos for k in ks]), 4), axis=0, return_inverse=True)[1].ravel()
        if groups.max() + 1 > len(ids):
            raise ValueError(f'не хватает номеров точек в слоте {side:+d}: {groups.max() + 1}/{len(ids)}')
        vi = ri = 0
        for k in ks:
            p = parts[k]
            back.verts[k], back.rows[k] = verts[vi:vi + len(p.pos)], rows[ri:ri + len(p.tris)]
            _write(edit, p, back.verts[k], back.rows[k], SLAB_BONES[k], slot)
            vi, ri = vi + len(p.pos), ri + len(p.tris)
        # у каждого положения свой номер точки; совпадающие вершины (рёбра граней) — один номер
        edit.PM[verts[:vi]] = np.array(ids)[groups]
    return back


def mesh_bounds(edit):
    """Коробка из свойства Bounds меша: (низ, верх)."""
    tag = next(s for s in edit.mesh.tags if s.name == 'Bounds')
    o = np.array(struct.unpack_from('<3f', edit.pkg.data, tag.value), 'f8')
    ext = np.array(struct.unpack_from('<3f', edit.pkg.data, tag.value + 12), 'f8')
    return o - ext, o + ext


# --- наклоны позвоночника ------------------------------------------------------------------------------------------

BEND_BONES = ('Spine', 'Spine1', 'Spine2', 'Spine3')      # угол наклона делится между ними поровну
# ось поворота (0 — x, 1 — y, 2 — z) и полный угол, градусы; поворот вокруг y на минус — верх уходит вперёд (+x)
POSES = {'вперёд': (1, -40.0), 'назад': (1, 20.0), 'вбок': (0, 24.0), 'скрутка': (2, 40.0)}


def _rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    i, j = [(1, 2), (0, 2), (0, 1)][axis]
    r = np.eye(3)
    r[i, i], r[i, j], r[j, i], r[j, j] = c, -s, s, c
    return r


def skeleton_pose(edit, axis, degrees):
    """Кости в позе привязки и в наклоне: (R0, T0, R1, T1) в мировых осях."""
    from mkx_skelmesh import mesh_skeleton
    from pose_check_lib import _world
    names, parents, q, t = mesh_skeleton(edit.pkg, edit.mesh)
    step = _rot(axis, degrees / len(BEND_BONES))
    R0, T0 = _world(names, parents, q, t)
    R1, T1 = _world(names, parents, q, t, {b: step for b in BEND_BONES})
    return R0, T0, R1, T1


def skin_points(edit, verts, P, pose):
    """Положения вершин verts (точки P) в позе: линейное смешивание по их костям и весам."""
    from render import unpack_bones
    R0, T0, R1, T1 = pose
    bi, bw = unpack_bones(edit.SK[verts])
    out = np.zeros((len(verts), 3))
    starts = np.array([c.base_vertex for c in edit.mesh.chunks])
    chunk = np.searchsorted(starts, verts, side='right') - 1
    for ci in np.unique(chunk):
        sel = chunk == ci
        bmap = np.array(edit.mesh.chunks[ci].bone_map)
        for j in range(4):
            b = bmap[np.minimum(bi[sel, j], len(bmap) - 1)]
            M = np.einsum('nij,nkj->nik', R1[b], R0[b])
            out[sel] += bw[sel, j, None] * (np.einsum('nij,nj->ni', M, P[sel] - T0[b]) + T1[b])
    return out


def rigid_points(edit, bone, P, pose):
    R0, T0, R1, T1 = pose
    b = edit.names.index(bone)
    return (R1[b] @ R0[b].T @ (P - T0[b]).T).T + T1[b]


def follow_error(edit, row, bone):
    """Средний разрыв (см) между кожей и ремнями под щитком и теми же точками, жёстко привязанными к bone, по
    всем позам POSES. edit — меш с родными весами тела."""
    z1, z0, w1, w0, _ = row
    P = edit.P.astype('f8')
    v = np.unique(edit.tris[_rows(edit, BODY_SECTIONS)])
    v = v[(np.abs(P[v, 1]) < (w1 + w0) / 2) & (P[v, 2] > z0) & (P[v, 2] < z1) & (P[v, 0] < -8)]
    err = []
    for axis, deg in POSES.values():
        pose = skeleton_pose(edit, axis, deg)
        err.append(np.linalg.norm(rigid_points(edit, bone, P[v], pose) - skin_points(edit, v, P[v], pose), axis=1))
    return float(np.mean(np.concatenate(err)))


# --- сборка и листы ------------------------------------------------------------------------------------------------

SHOTS = [(np.pi, (0, 0, 156), 10), (np.pi - 1.05, (0, 0, 156), 10)]      # ракурсы эскиза ideas_sketch: 'back'
# наклоны для листа: подпись, ось, угол; кадр сбоку — видно, расходятся ли щитки на разных костях
BEND_SHOTS = [('наклон вперёд 40°', *POSES['вперёд']), ('прогиб назад 20°', *POSES['назад']),
              ('наклон вбок 24°', *POSES['вбок'])]
BEND_VIEW = (np.pi - 1.25, (-6, 0, 146), 8.0)     # поворот камеры, центр кадра и масштаб: сзади-сбоку


def build(out, base):
    """Пакет base -> пакет out того же размера с щитками на спине; меняется только меш Tremor_A."""
    from mkx_package import Package
    from slots import MeshEdit
    pkg = Package.load(base)
    edit = MeshEdit.load(pkg)
    back = apply(edit)
    edit.write()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pkg.save(out, target_size=os.path.getsize(base))
    for k, (p, v, r, bone, side) in enumerate(zip(back.slabs, back.verts, back.rows, back.bones, SLAB_SIDES)):
        print(f'щиток {k}: z {p.pos[:, 2].min():.1f}–{p.pos[:, 2].max():.1f} см, кость {bone}, слот {side:+d}, '
              f'вершин {len(v)}, треугольников {len(r)}')
    x0, y0, x1, y1 = [round(c * 2048) for c in back.rect]
    print(f'развёртка: камень плиты «Друзы», точки атласа x {x0}–{x1}, y {y0}–{y1}; текстуры не менялись')
    print(f'сохранено {out}: {os.path.getsize(out)} байт, основа {os.path.getsize(base)} байт')
    return out


def render_sheet(base, built, path=SHEET, title='Набор 1: плиты на спине (из собранного пакета)'):
    from ideas_lib import Model, sheet
    a, b = Model(base), Model(built)
    cells = []
    for shot in SHOTS:
        cells += [(a.shot(*shot), 'Основа'), (b.shot(*shot), 'С плитами на спине')]
    return sheet(cells, 2, path, title)


def posed_model(model, axis, degrees):
    """Копия модели ideas_lib.Model с позвоночником в наклоне (по весам из её же пакета)."""
    from render import unpack_normals
    from slots import MeshEdit
    edit = MeshEdit(model.pkg, model.m, model.s, model.names)
    pose = skeleton_pose(edit, axis, degrees)
    v = np.arange(len(model.P))
    c = model.copy()
    c.P = skin_points(edit, v, model.P, pose)
    # нормали поворачиваются так же, как точки: разность двух сдвинутых точек
    c.N = skin_points(edit, v, model.P + model.N, pose) - c.P
    c.N /= np.maximum(np.linalg.norm(c.N, axis=1, keepdims=True), 1e-9)
    return c


def render_bend(base, built, path=BEND_SHEET, title='Набор 1: плиты на спине в наклонах (сбоку-сзади)'):
    from ideas_lib import Model, sheet
    a, b = Model(base), Model(built)
    yaw, center, scale = BEND_VIEW
    cells = []
    for label, axis, deg in BEND_SHOTS:
        cells += [(posed_model(a, axis, deg).shot(yaw, center, scale), f'Основа, {label}'),
                  (posed_model(b, axis, deg).shot(yaw, center, scale), f'С плитами, {label}')]
    return sheet(cells, 2, path, title)


if __name__ == '__main__':
    built = build(OUT, BASE)
    print(f'лист: {render_sheet(BASE, built)}')
    print(f'наклоны: {render_bend(BASE, built)}')
