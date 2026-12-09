"""Пробник: строение дыры от забранных вершин запаса — граница, петли, кто на границе."""
from collections import Counter, defaultdict

import numpy as np

import gear_belt as gb
import gear_lib as gl

o = gl.Edit.load(gl.ORIG, gl.BODY)
e = gl.Edit.load(gl.ORIG, gl.BODY)
res = gb.apply(e, o)
taken = res.taken
used = np.union1d(taken, res.placed_verts)
rows = np.where(np.isin(o.tris, used).any(1))[0]
print('забрано', len(used), 'строк дыры', len(rows))
st = gb.belt_stock(o)
cnt = Counter()
for a, b, c in o.tris[rows].tolist():
    for x, y in ((a, b), (b, c), (c, a)):
        cnt[tuple(sorted((x, y)))] += 1
bnd = [k for k, n in cnt.items() if n == 1 and not (k[0] in used or k[1] in used)]
print('рёбер границы', len(bnd))
nb = defaultdict(list)
for x, y in bnd:
    nb[x].append(y)
    nb[y].append(x)
print('степени', Counter(len(v) for v in nb.values()))
# петли
seen, loops = set(), []
for s in nb:
    if s in seen:
        continue
    loop, cur, prev = [s], s, None
    seen.add(s)
    while True:
        nxt = [y for y in nb[cur] if y != prev and y not in seen]
        if not nxt:
            break
        prev, cur = cur, nxt[0]
        loop.append(cur)
        seen.add(cur)
    loops.append(loop)
inst = set(st.verts.tolist())
for L in loops:
    L = np.array(L)
    print('петля', len(L), 'в запасе', np.isin(L, st.verts).sum(), 'z', o.P[L, 2].min().round(1), o.P[L, 2].max().round(1),
          'y', o.P[L, 1].min().round(1), o.P[L, 1].max().round(1))
# остальные строки запаса — видимы ли? площадь
free_rows = np.setdiff1d(np.where(np.isin(o.tris, st.verts).any(1))[0], rows)
t = o.tris[free_rows]
area = np.linalg.norm(np.cross(o.P[t[:, 1]] - o.P[t[:, 0]], o.P[t[:, 2]] - o.P[t[:, 0]]), axis=1) / 2
print('строк запаса вне дыры', len(free_rows), 'с площадью', (area > 1e-6).sum())
t = o.tris[rows]
area = np.linalg.norm(np.cross(o.P[t[:, 1]] - o.P[t[:, 0]], o.P[t[:, 2]] - o.P[t[:, 0]]), axis=1) / 2
print('строк дыры с площадью', (area > 1e-6).sum(), 'площадь см2', area.sum().round(1))
