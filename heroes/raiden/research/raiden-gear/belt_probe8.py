"""Пробник узла: треугольники куска пояса по островам развёртки; кадр узла сбоку."""
import numpy as np

import gear_lib as gl
from render import Canvas, unpack_bones, unpack_normals

OUT = 'build/probe/belt/probe8.jpg'
e = gl.Edit.load(gl.ORIG, gl.BODY)
P, N = e.P.astype('f8'), unpack_normals(e.T).astype('f4')
rows3 = gl.section_rows(e, 3)
belt = gl.components(e, rows3)[0]
t = e.tris[belt]
uvc = e.UV[t, :2].mean(1)

# острова развёртки: связность по общим вершинам (не по положению)
parent = {}
def find(x):
    while parent.setdefault(x, x) != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x
for a, b, c in t.tolist():
    ra = find(a); parent[find(b)] = ra; parent[find(c)] = ra
lab = np.array([find(a) for a in t[:, 0].tolist()])
isl = {}
for i, l in enumerate(lab):
    isl.setdefault(l, []).append(i)
bm = np.array(e.mesh.chunks[3].bone_map)
bi, bw = unpack_bones(e.SK)
info = []
for k, (l, idx) in enumerate(sorted(isl.items(), key=lambda kv: -len(kv[1]))):
    idx = np.array(idx)
    v = np.unique(t[idx])
    names = {}
    for vv in v:
        for j in range(4):
            if bw[vv, j] > 0:
                n = e.names[bm[bi[vv, j]]]
                names[n] = names.get(n, 0) + 1
    print(f'остров {k}: треугольников {len(idx)}, вершин {len(v)}, z {P[v,2].min():.1f}-{P[v,2].max():.1f}, '
          f'y {P[v,1].min():.1f}-{P[v,1].max():.1f}, x {P[v,0].min():.1f}-{P[v,0].max():.1f}, '
          f'uv {e.UV[v,:2].min(0).round(3)}-{e.UV[v,:2].max(0).round(3)}, кости {names}')
    info.append(idx)
cols = [(0.9, 0.2, 0.2), (0.2, 0.8, 0.2), (0.2, 0.3, 0.9), (0.9, 0.8, 0.1), (0.8, 0.2, 0.8), (0.2, 0.8, 0.8), (1, 0.5, 0), (0.5, 0.5, 1)]
cells = []
for yaw, pitch, lab_ in ((np.pi / 2, 0, 'сбоку'), (0.9, 0, '3/4'), (np.pi / 2, -0.8, 'снизу сбоку'), (2.2, 0, 'сзади-сбоку')):
    with np.errstate(all='ignore'):
        c = Canvas(600, 600, (0, -20, 122), 14, yaw=yaw, pitch=pitch)
        for i in (0, 1, 2, 4):
            c.draw(P.astype('f4'), N, e.tris[gl.section_rows(e, i)], color=(0.7, 0.7, 0.7))
        for k, idx in enumerate(info):
            c.draw(P.astype('f4'), N, t[idx], color=cols[k % len(cols)])
    cells.append((c.image(), lab_))
gl.sheet(cells, 2, OUT, 'острова развёртки куска пояса: 0 красный, 1 зелёный, 2 синий, 3 жёлтый, 4 лиловый, 5 голубой, 6 оранж.')
print(OUT)
