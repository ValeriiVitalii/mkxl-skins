"""Пробник: латка дыры — кромка штанов, нижняя граница дыры, кости и слоты."""
from collections import Counter

import numpy as np

import gear_belt as gb
import gear_lib as gl
from render import unpack_bones

o = gl.Edit.load(gl.ORIG, gl.BODY)
e = gl.Edit.load(gl.ORIG, gl.BODY)
res = gb.apply(e, o)
used = np.union1d(res.taken, res.placed_verts)
P = o.P.astype('f8')
st = gb.belt_stock(o)
free = np.setdiff1d(st.verts, used)
# открытые рёбра всего меша
cnt = Counter()
for a, b, c in o.tris.tolist():
    if a == b or b == c or a == c:
        continue
    for x, y in ((a, b), (b, c), (c, a)):
        cnt[tuple(sorted((x, y)))] += 1
border = {v for k, n in cnt.items() if n == 1 for v in k}
print('забранных на открытом крае', sum(v in border for v in used.tolist()), 'из', len(used))
zs = np.sort(P[used, 2])[::-1]
print('z забранных', np.round(zs, 1).tolist())
rows = np.where(np.isin(o.tris, used).any(1))[0]
B = np.setdiff1d(np.unique(o.tris[rows]), used)
inst = np.isin(B, st.verts)
print('граница дыры', len(B), 'из них в запасе', inst.sum())
for v in B[np.argsort(np.arctan2(P[B, 1], P[B, 0]))]:
    nb = np.unique(o.tris[rows[np.isin(o.tris[rows], v).any(1)]])
    up = nb[np.isin(nb, used)]
    bi, bw = unpack_bones(o.SK[[v]])
    rigid = v < o.mesh.chunks[0].base_vertex + o.mesh.chunks[0].rigid
    print('%5d %s запас=%d жёсткая=%d  xyz %6.1f %6.1f %6.1f  угол %5.0f  над: %s  кости %s' % (
        v, 'B', np.isin(v, st.verts), rigid, *P[v], np.degrees(np.arctan2(P[v, 1], P[v, 0])),
        np.round(P[up, 2], 1).tolist(), [(o.names[o.mesh.chunks[o.chunk_of([v])[0]].bone_map[b]], round(float(w), 2)) for b, w in zip(bi[0], bw[0]) if w > 0]))
bi, bw = unpack_bones(o.SK[used])
print('кости забранных', Counter(o.names[o.mesh.chunks[0].bone_map[b]] for b, w in zip(bi.ravel(), bw.ravel()) if w > 0))
print('край штанов (открытые рёбра) среди запаса: z', np.round(np.sort(P[[v for v in st.verts.tolist() if v in border], 2]), 1).tolist())
