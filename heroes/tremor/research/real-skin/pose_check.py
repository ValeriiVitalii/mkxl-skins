"""Проверка весов: опускает руки Тремора скелетной анимацией (линейное смешивание по костям) и рендерит результат.
pose_check.py <пакет> <префикс>"""
import os, sys, numpy as np
from PIL import Image
from donor import ROOT, load, quat_mul, quat_rot
from mkx_skelmesh import mesh_skeleton
from render import Canvas, unpack_normals, unpack_bones


def qmat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def world(names, parents, q, t, extra=None):
    R, T = [None] * len(names), [None] * len(names)
    for i in range(len(names)):
        r, tt = qmat(q[i].astype('f8')), t[i].astype('f8')
        if i == 0:
            R[i], T[i] = r, tt
        else:
            p = parents[i]
            R[i], T[i] = R[p] @ r, T[p] + R[p] @ tt
        if extra and names[i] in extra:
            R[i] = extra[names[i]] @ R[i]   # поворот в мировых осях вокруг сустава
    return np.array(R), np.array(T)


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


p, m, s, mats = load(sys.argv[1], 'Tremor_A')
names, parents, q, t = mesh_skeleton(p, m)
R0, T0 = world(names, parents, q, t)
ang = np.radians(62)
R1, T1 = world(names, parents, q, t, {'LeftArm': rot_x(ang), 'RightArm': rot_x(-ang)})
P, N = s['positions'].astype('f8'), unpack_normals(s['tangents']).astype('f8')
bi, bw = unpack_bones(s['skin'])
PP, NN = np.zeros_like(P), np.zeros_like(N)
for c in m.chunks:
    sl = slice(c.base_vertex, c.base_vertex + c.rigid + c.soft)
    bmap = np.array(c.bone_map)
    for k in range(4):
        b = bmap[np.minimum(bi[sl, k], len(bmap) - 1)]
        M = np.einsum('nij,nkj->nik', R1[b], R0[b])           # R1 * R0^T
        local = P[sl] - T0[b]
        PP[sl] += bw[sl, k, None] * (np.einsum('nij,nj->ni', M, local) + T1[b])
        NN[sl] += bw[sl, k, None] * np.einsum('nij,nj->ni', M, N[sl])
NN /= np.maximum(np.linalg.norm(NN, axis=1, keepdims=True), 1e-6)
UV = s['uv'][:s['count'], :2]
idx = np.array(m.indices)
diff = Image.open(os.path.join(ROOT, 'out', 'Tremor_A1_Diff.png')).resize((2048, 2048))
eyes = Image.open(os.path.join(ROOT, 'out', 'Tremor_A_EyesMouth_Diff.png'))
for view, yaw in (('front', 0.0), ('q', 0.75)):
    c = Canvas(900, 760, (0, 0, 158), 7.0, yaw=yaw)
    for i, sec in enumerate(m.sections):
        if mats[sec.material] in ('TR_A_EyeFilm_MIC', 'TR_A_EyeLashes_MIC'): continue
        c.draw(PP.astype('f4'), NN.astype('f4'), idx[sec.base_index:sec.base_index + sec.triangles * 3], UV, eyes if 'Eyes' in mats[sec.material] else diff, spec=0.25 if 'Metal' in mats[sec.material] else 0)
    c.image().save(f'{sys.argv[2]}_{view}.png')
