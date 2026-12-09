"""Пробник для плит на спине (ключ back): свободные вершины и строки слотов плеч в «Наборе 1», номера точек,
кости спины, чанк, капюшон и границы меша. Только читает пакеты.

Запуск: ../../../../.venv/bin/python back_probe.py [пакет-основа]
"""
import os
import struct
import sys

import numpy as np

from donor import world_bones
from druza_testlib import load_original
from ideas_sketch import BACK_SLABS
from mkx_package import Package
from mkx_skelmesh import mesh_skeleton
from render import unpack_bones
from slots import MeshEdit, find_slot

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, 'build', 'druza-skins', 'tremor-set1', 'belt', 'CHAR_Tremor_A.xxx')
# эскиз, опущенный под капюшон линейно по z: верх 171 -> 162.5, низ 139.5 на месте
LOWERED = [(162.5, 155.2, 8.6, 7.4, 2.3), (157.0, 149.7, 7.6, 6.4, 2.4), (151.5, 144.6, 6.6, 5.2, 2.4), (146.4, 139.5, 5.4, 3.6, 2.2)]
SPINE = ('Hips', 'Spine', 'Spine1', 'Spine2', 'Spine3', 'Neck', 'Head')


def rows_of(edit, sec):
    s = edit.mesh.sections[sec]
    return np.arange(s.base_index // 3, s.base_index // 3 + s.triangles)


def main(path):
    e0 = MeshEdit.load(load_original())
    eb = MeshEdit.load(Package.load(path))
    ch = e0.mesh.chunks[0]
    print(f'чанк 0: жёстких {ch.rigid}, мягких {ch.soft}, костей {len(ch.bone_map)}:',
          [e0.names[b] for b in ch.bone_map])

    # 1. свободные вершины и строки
    live = eb.tris[np.ptp(eb.tris, axis=1) > 0]
    used = np.zeros(len(eb.P), bool)
    used[live.ravel()] = True
    for side in (-1, 1):
        slot = find_slot(e0, side)
        free = slot.verts[~used[slot.verts]]
        rows = slot.tri_rows[np.ptp(eb.tris[slot.tri_rows], axis=1) == 0]
        rigid = free < ch.base_vertex + ch.rigid
        print(f'сторона {side:+d}: вершин слота {len(slot.verts)}, свободных {len(free)} '
              f'(жёстких {rigid.sum()}, мягких {(~rigid).sum()}), строк {len(slot.tri_rows)}, вырожденных {len(rows)}')
        print('   свободные = хвост слота:', np.array_equal(free, slot.verts[544:]))
        # 2. номера точек
        outside = np.ones(len(eb.P), bool)
        outside[free] = False
        ids = sorted(set(slot.point_ids) - set(eb.PM[outside].tolist()))
        print(f'   номеров точек слота {len(slot.point_ids)}, свободно для новых вершин {len(ids)}')
        # 4. веса Друзы на жёстких вершинах
        dz = slot.verts[:544]
        bi, bw = unpack_bones(eb.SK)
        r = dz[dz < ch.base_vertex + ch.rigid]
        print(f'   «Друза» заняла жёстких вершин {len(r)}')
        bi0, bw0 = unpack_bones(e0.streams['skin'])
        rig = np.arange(ch.base_vertex, ch.base_vertex + ch.rigid)
        soft = np.arange(ch.base_vertex + ch.rigid, ch.base_vertex + ch.rigid + ch.soft)
        print(f'   в оригинале у жёстких вершин чанка 0 один вес 255: {bool((bw0[rig, 0] == 1).all())}, '
              f'у мягких бывает несколько: {bool((bw0[soft, 1] > 0).any())}; '
              f'жёсткие на костях', sorted({e0.names[ch.bone_map[i]] for i in bi0[rig, 0]}))
        # строки, на которые ссылается соседство вне слота
        rest = np.setdiff1d(np.arange(len(eb.tris)), slot.tri_rows)
        print('   соседство вне слота ссылается на свободные вершины:', bool(np.isin(eb.adj[rest], free).any()))

    # 3. кости спины в позе привязки и привязка кожи под щитками
    names, parents, q, t = mesh_skeleton(e0.pkg, e0.mesh)
    bones = world_bones(names, parents, q, t)[0]
    for b in SPINE:
        print(f'{b:8} {np.round(bones[b], 1)}  в чанке 0: {names.index(b) in ch.bone_map}')
    bi, bw = unpack_bones(e0.streams['skin'])
    P = e0.P.astype('f8')
    for k, (z1, z0, *_rest) in enumerate(BACK_SLABS):
        acc = {}
        for sec in (2, 3, 6, 7):
            c = e0.mesh.chunks[e0.mesh.sections[sec].chunk]
            v = np.unique(e0.tris[rows_of(e0, sec)])
            v = v[(np.abs(P[v, 1]) < 7) & (P[v, 2] > z0) & (P[v, 2] < z1) & (P[v, 0] < 0)]
            bmap = np.array(c.bone_map)
            for j in range(4):
                for b, w in zip(bmap[np.minimum(bi[v, j], len(bmap) - 1)], bw[v, j]):
                    acc[names[b]] = acc.get(names[b], 0) + w
        tot = sum(acc.values())
        top = sorted(acc.items(), key=lambda kv: -kv[1])[:4]
        print(f'щиток {k} z {z0}–{z1}: кожа под ним слушается', [(n, round(w / tot, 2)) for n, w in top])
    bone_fit(e0, names, parents, q, t, BACK_SLABS)
    bone_fit(e0, names, parents, q, t, LOWERED)
    hood(e0)
    bounds(e0, eb)
    slab_rect_paint(e0, path)
    bends(e0, path)


def _rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    i, j = [(1, 2), (0, 2), (0, 1)][axis]
    r = np.eye(3)
    r[i, i], r[i, j], r[j, i], r[j, j] = c, -s, s, c
    return r


def bone_fit(e0, names, parents, q, t, table):
    """Какая кость секции 0 лучше всего повторяет движение кожи под щитком: позвоночник гнётся вперёд, назад,
    вбок и скручивается (угол делится между Spine, Spine1, Spine2, Spine3), кожа считается линейным
    смешиванием по костям, щиток — жёстко на кости-кандидате. Ошибка — средний разрыв, см."""
    from pose_check_lib import _world
    P = e0.P.astype('f8')
    bi, bw = unpack_bones(e0.streams['skin'])
    R0, T0 = _world(names, parents, q, t)
    poses = {'вперёд 40°': (1, 10), 'назад 20°': (1, -5), 'вбок 24°': (0, 6), 'скрутка 40°': (2, 10)}
    cand = ('Spine3', 'Spine1', 'Spine', 'Neck')
    secs = (2, 3, 6, 7)
    print('щитки', table)
    for k, (z1, z0, w1, w0, _) in enumerate(table):
        err = {c: [] for c in cand}
        for title, (axis, deg) in poses.items():
            R1, T1 = _world(names, parents, q, t, {b: _rot(axis, deg) for b in ('Spine', 'Spine1', 'Spine2', 'Spine3')})
            for sec in secs:
                ch = e0.mesh.chunks[e0.mesh.sections[sec].chunk]
                v = np.unique(e0.tris[rows_of(e0, sec)])
                v = v[(np.abs(P[v, 1]) < (w1 + w0) / 2) & (P[v, 2] > z0) & (P[v, 2] < z1) & (P[v, 0] < -8)]
                bmap = np.array(ch.bone_map)
                skin = np.zeros((len(v), 3))
                for j in range(4):
                    b = bmap[np.minimum(bi[v, j], len(bmap) - 1)]
                    M = np.einsum('nij,nkj->nik', R1[b], R0[b])
                    skin += bw[v, j, None] * (np.einsum('nij,nj->ni', M, P[v] - T0[b]) + T1[b])
                for c in cand:
                    b = names.index(c)
                    rigid = (R1[b] @ R0[b].T @ (P[v] - T0[b]).T).T + T1[b]
                    err[c] += np.linalg.norm(rigid - skin, axis=1).tolist()
        print(f'щиток {k}: средний разрыв с кожей, см', {c: round(float(np.mean(e)), 2) for c, e in err.items()})



def hood(e0):
    """7. Капюшон (секция 1) у спины: где он кончается и как далеко от кожи."""
    P = e0.P.astype('f8')
    cloth = np.unique(e0.tris[rows_of(e0, 1)])
    h = cloth[(P[cloth, 2] > 140) & (P[cloth, 0] < -5) & (np.abs(P[cloth, 1]) < 12)]
    body = np.unique(np.concatenate([e0.tris[rows_of(e0, s)].ravel() for s in (2, 3, 6, 7)]))
    for y in range(0, 13, 2):
        hy = h[np.abs(P[h, 1] - y) < 1]
        if len(hy):
            lo = hy[np.argmin(P[hy, 2])]
            print(f'|y| {y:2}: низ капюшона z {P[lo, 2]:.1f}')
    for z in np.arange(172, 160, -2.0):
        hz = h[np.abs(P[h, 2] - z) < 1.0]
        b = body[(np.abs(P[body, 2] - z) < 1.0) & (np.abs(P[body, 1]) < 6) & (P[body, 0] < 0)]
        hx = f'{P[hz, 0].min():6.1f}..{P[hz, 0].max():6.1f}' if len(hz) else '   нет'
        bx = f'{P[b, 0].min():6.1f}' if len(b) else '   нет'
        print(f'z {z:5.0f}: капюшон x {hx}, спина x min {bx}')


def bounds(e0, eb):
    """8. Ограничивающий объём меша (свойство Bounds)."""
    m = e0.mesh
    b = next(s for s in m.tags if s.name == 'Bounds')
    o = np.array(struct.unpack_from('<3f', e0.pkg.data, b.value))
    ext = np.array(struct.unpack_from('<3f', e0.pkg.data, b.value + 12))
    r = struct.unpack_from('<f', e0.pkg.data, b.value + 24)[0]
    use = next(s for s in m.tags if s.name == 'UseMeshBounds')
    print('Bounds: центр', o.round(2), 'полуразмер', ext.round(2), 'радиус', round(r, 2),
          'UseMeshBounds =', struct.unpack_from('<I', e0.pkg.data, use.value)[0])
    print('   коробка x от', round(o[0] - ext[0], 2), 'до', round(o[0] + ext[0], 2))
    print('   меш основы: x от', eb.P[:, 0].min().round(2), 'до', eb.P[:, 0].max().round(2))


def slab_rect_paint(e0, path):
    """6. Прямоугольник камня плиты «Друзы» в атласе: размер и что в нём лежит."""
    from build_druza import top_level
    from druza_mesh import free_rects
    rect, _ = free_rects(e0, find_slot(e0, 1))
    pkg = Package.load(path)
    x0, y0, x1, y1 = [round(c * 2048) for c in rect]
    print(f'прямоугольник плиты «Друзы»: x {x0}–{x1}, y {y0}–{y1} ({x1 - x0}×{y1 - y0} точек)')
    pm = np.asarray(top_level(pkg, 'Tremor_A1_Pmsk').convert('RGBA')).astype(int)[y0:y1, x0:x1]
    a = pm[..., 3].ravel()
    print('   Pmsk: R, G, B max', pm[..., :3].reshape(-1, 3).max(0), '; A: медиана', np.median(a),
          ', 95-й перцентиль', np.percentile(a, 95), ', max', a.max(), ', доля A > 128:', round(float((a > 128).mean()), 3))


def bends(e0, path):
    """Щитки из set1_back в наклонах: разрыв с кожей по костям и стыки соседних щитков.
    Нахлёст — насколько низ верхнего щитка заходит ниже верха нижнего вдоль спины (меньше нуля — щель);
    зазор — насколько низ верхнего щитка снаружи площадки нижнего (меньше нуля — втыкается в него)."""
    import set1_back as sb
    eb = MeshEdit.load(Package.load(path))
    parts = sb.slabs(eb, sb.stone_rect(e0))
    for row, bone in zip(sb.SLABS, sb.SLAB_BONES):
        err = {b: round(sb.follow_error(e0, row, b), 2) for b in ('Spine3', 'Spine1', 'Spine', 'Hips')}
        print(f'щиток {row[:2]}: разрыв с кожей по костям, см {err}; выбрана {bone}')
    poses = {'покой': (1, 0.0), **sb.POSES}
    for title, (axis, deg) in poses.items():
        pose = sb.skeleton_pose(e0, axis, deg)
        moved = [sb.rigid_points(e0, b, np.vstack([p.top, p.peak[None]]), pose) for p, b in zip(parts, sb.SLAB_BONES)]
        out = []
        for k in range(3):
            a, b = moved[k], moved[k + 1]
            low = a[[3, 4]].mean(0)                      # низ верхнего щитка
            up, down = b[[0, 1]].mean(0), b[[3, 4]].mean(0)
            along = (down - up) / np.linalg.norm(down - up)
            n = np.cross(b[1] - b[0], b[3] - b[0])
            n = n / np.linalg.norm(n) * np.sign(np.cross(b[1] - b[0], b[3] - b[0]) @ (b[6] - b[:6].mean(0)))
            out.append(f'{k}/{k + 1}: нахлёст {(low - up) @ along:5.2f}, зазор {(low - up) @ n:5.2f}')
        print(f'{title:8}', '; '.join(out))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else BASE)
