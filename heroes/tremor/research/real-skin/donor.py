"""Донор геометрии: вырезает секцию меша другого персонажа и примеряет её на Тремора (в позе привязки)."""
import os, struct, sys, numpy as np
from PIL import Image
from mkx_skelmesh import read_mesh, read_streams, mesh_skeleton
from mkx_package import Package
import mkx_texture
from render import Canvas, unpack_normals, unpack_bones

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..', 'tools')
GAME = os.path.expanduser('~/Library/Application Support/PixelPort/GameData/prefixes/free-steam/drive_c/Program Files (x86)/Steam/steamapps/common/MK10/Asset')


def quat_rot(q, v):
    x, y, z, w = q
    u = np.array([x, y, z], 'f8')
    return v + 2 * np.cross(u, np.cross(u, v) + w * v)


def quat_mul(a, b):
    ax, ay, az, aw = a; bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])


def world_bones(names, parents, q, t):
    wq, wt = [None] * len(names), [None] * len(names)
    for i in range(len(names)):
        if i == 0:
            wq[i], wt[i] = q[i].astype('f8'), t[i].astype('f8')
        else:
            p = parents[i]
            wq[i] = quat_mul(wq[p], q[i].astype('f8'))
            wt[i] = wt[p] + quat_rot(wq[p], t[i].astype('f8'))
    return {n: wt[i] for i, n in enumerate(names)}, wq


def load(path, mesh):
    p = Package.load(path)
    m = read_mesh(p, mesh)
    s = read_streams(p, m)
    by = {x.name: x for x in m.tags}
    n = struct.unpack_from('<i', p.data, by['Materials'].value)[0]
    mats = [p.exports[r - 1].name if r > 0 else str(r) for r in struct.unpack_from(f'<{n}i', p.data, by['Materials'].value + 4)]
    return p, m, s, mats


if __name__ == '__main__':
    tp, tm, ts, tmats = load(os.path.join(ROOT, 'backup', 'CHAR_Tremor_A.xxx'), 'Tremor_A')
    tb, _ = world_bones(*mesh_skeleton(tp, tm))
    for f, mesh in (('CHAR_QuanChi_A.xxx', 'QuanChi_A'), ('char_aztec_a.xxx', 'Aztec_A'), ('CHAR_Shinnok_B.xxx', 'Shinnok_B'), ('CHAR_Raiden_A.xxx', 'Raiden_A'), ('CHAR_Predator_A.xxx', 'Predator_A')):
        p, m, s, mats = load(os.path.join(GAME, f), mesh)
        b, _ = world_bones(*mesh_skeleton(p, m))
        print(mesh, 'verts', s['count'])
        for bone in ('LeftShoulder', 'LeftArm', 'LeftForeArm', 'Neck', 'Hips', 'Head'):
            print(f'   {bone:14} donor {b[bone].round(1)}  tremor {tb[bone].round(1)}')
        P, N = s['positions'], unpack_normals(s['tangents'])
        idx = np.array(m.indices)
        pal = [(0.8,0.3,0.3),(0.3,0.8,0.3),(0.3,0.3,0.9),(0.9,0.8,0.2),(0.8,0.3,0.8),(0.2,0.8,0.8),(0.9,0.5,0.2),(0.5,0.5,0.5),(0.9,0.9,0.9),(0.4,0.2,0.1),(0.2,0.4,0.1),(0.1,0.2,0.4),(0.6,0.6,0.2),(0.2,0.6,0.6)]
        c = Canvas(700, 1000, (0, 0, 110), 4.3)
        for i, sec in enumerate(m.sections):
            c.draw(P, N, idx[sec.base_index:sec.base_index + sec.triangles * 3], color=pal[i % len(pal)])
            print('   section', i, mats[sec.material], sec.triangles, pal[i % len(pal)])
        c.image().save(f'img/donor_{mesh}_sections.png')
