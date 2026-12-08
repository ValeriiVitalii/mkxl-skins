"""Где на атласе лежат слоты наплечника (пластины, заклёпки) и кожа руки под чешую."""
import os, numpy as np
from donor import ROOT, load
from mkx_skelmesh import mesh_skeleton
from render import unpack_bones
from tremor_parts import components

p, m, s, mats = load(os.path.join(ROOT, 'backup', 'CHAR_Tremor_A.xxx'), 'Tremor_A')
names = mesh_skeleton(p, m)[0]
P, UV = s['positions'], s['uv'][:s['count']]
bi, bw = unpack_bones(s['skin'])
bmap0 = np.array(m.chunks[0].bone_map)
for tt in components(m, s, 0):
    v = np.unique(tt)
    w = np.zeros(len(names))
    for k in range(4): np.add.at(w, bmap0[bi[v, k]], bw[v, k])
    c = P[v].mean(0); side = np.sign(c[1])
    if w[names.index('LeftShoulder' if side < 0 else 'RightShoulder')] / len(v) >= 0.6 and c[2] > 178 and 14 < abs(c[1]) < 36:
        u = UV[v]
        print('слот', 'L' if side < 0 else 'R', 'вершин %4d' % len(v), 'uv0 [%.3f..%.3f]x[%.3f..%.3f]' % (u[:, 0].min(), u[:, 0].max(), u[:, 1].min(), u[:, 1].max()),
              'uv1 [%.3f..%.3f]x[%.3f..%.3f]' % (u[:, 2].min(), u[:, 2].max(), u[:, 3].min(), u[:, 3].max()))
idx = np.array(m.indices)
for i in (2, 3):
    sec = m.sections[i]
    v = np.unique(idx[sec.base_index:sec.base_index + sec.triangles * 3])
    for side in (-1, 1):
        a = v[(P[v, 1] * side > 19) & (P[v, 1] * side < 60) & (P[v, 2] > 140)]
        if len(a) == 0: continue
        u = UV[a]
        print('секция', i, mats[sec.material], 'L' if side < 0 else 'R', 'вершин', len(a), 'uv0 [%.3f..%.3f]x[%.3f..%.3f]' % (u[:, 0].min(), u[:, 0].max(), u[:, 1].min(), u[:, 1].max()))
    print('  вся секция: вершин', len(v), 'z [%.0f..%.0f]' % (P[v, 2].min(), P[v, 2].max()), '|y| max %.0f' % np.abs(P[v, 1]).max())
