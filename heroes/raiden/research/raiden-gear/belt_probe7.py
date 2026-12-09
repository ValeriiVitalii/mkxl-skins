"""Пробник узла и концов: какие вершины куска пояса на Spine, Spine+Spine1, Tassle; сварка по положению; кадр сбоку."""
import numpy as np

import gear_lib as gl
from render import Canvas, unpack_bones, unpack_normals

OUT = 'build/probe/belt/probe7.jpg'
e = gl.Edit.load(gl.ORIG, gl.BODY)
P, N = e.P.astype('f8'), unpack_normals(e.T).astype('f4')
rows3 = gl.section_rows(e, 3)
belt = gl.components(e, rows3)[0]
bv = np.unique(e.tris[belt])
bm = np.array(e.mesh.chunks[3].bone_map)
bi, bw = unpack_bones(e.SK)
kind = {}
for v in bv:
    names = tuple(sorted(e.names[bm[bi[v, k]]] for k in range(4) if bw[v, k] > 0))
    kind.setdefault(names, []).append(v)
for k, vs in kind.items():
    vs = np.array(vs)
    print(k, len(vs), 'z', P[vs, 2].min().round(1), P[vs, 2].max().round(1), 'y', P[vs, 1].min().round(1), P[vs, 1].max().round(1),
          'uv', e.UV[vs, :2].min(0).round(3), e.UV[vs, :2].max(0).round(3))
# сварка обхвата с другими секциями
g = np.unique(np.round(P, 3), axis=0, return_inverse=True)[1].ravel()
other = np.setdiff1d(np.arange(len(P)), bv)
shared = np.isin(g[bv], g[other])
print('вершины пояса, совпадающие с вершинами вне куска:', shared.sum())
# цвета: Spine+Spine1 — обхват (красный), Spine — узел (жёлтый), Tassle — концы (зелёный)
band = np.array(kind.get(('Spine', 'Spine1'), []))
lab = np.zeros(len(P), int)
for k, vs in kind.items():
    lab[vs] = 1 if k == ('Spine', 'Spine1') else (2 if k == ('Spine',) else 3)
cols = {1: (0.9, 0.2, 0.2), 2: (0.9, 0.8, 0.1), 3: (0.2, 0.8, 0.2)}
cells = []
for yaw, pitch, lab_ in ((-np.pi / 2, 0, 'сбоку слева'), (-0.9, 0, '3/4 слева'), (-np.pi / 2, -0.8, 'снизу сбоку'), (-np.pi / 2, 0.8, 'сверху сбоку')):
    with np.errstate(all='ignore'):
        c = Canvas(600, 600, (0, -20, 122), 16, yaw=yaw, pitch=pitch)
        for i in (0, 1, 2, 4):
            c.draw(P.astype('f4'), N, e.tris[gl.section_rows(e, i)], color=(0.7, 0.7, 0.7))
        t = e.tris[belt]
        tl = lab[t].max(1)
        for key, col in cols.items():
            c.draw(P.astype('f4'), N, t[tl == key], color=col)
    cells.append((c.image(), lab_))
gl.sheet(cells, 2, OUT, 'кусок пояса: красный — Spine+Spine1, жёлтый — только Spine, зелёный — Tassle')
print(OUT)
