"""Пробник рядов обхвата: шаги по рёбрам от верхней и нижней губы (сумма должна быть постоянной)."""
from collections import deque

import numpy as np

import gear_lib as gl

e = gl.Edit.load(gl.ORIG, gl.BODY)
belt = gl.components(e, gl.section_rows(e, 3))[0]
t = e.tris[belt]
strip = (e.UV[t, 1] > 0.9).all(1)
bt = t[strip].astype(int)
bv = np.unique(bt)
nb = {v: set() for v in bv.tolist()}
for a, b, c in bt.tolist():
    nb[a] |= {b, c}; nb[b] |= {a, c}; nb[c] |= {a, b}
v = e.UV[bv, 1]
def hops(start):
    d = {s: 0 for s in start}
    q = deque(start)
    while q:
        x = q.popleft()
        for y in nb[x]:
            if y not in d:
                d[y] = d[x] + 1
                q.append(y)
    return np.array([d.get(x, -1) for x in bv.tolist()])
top = bv[v <= v.min() + 0.001].tolist(); bot = bv[v >= v.max() - 0.001].tolist()
da, db = hops(top), hops(bot)
print('top', len(top), 'bot', len(bot), 'sum hist', np.unique(da + db, return_counts=True), 'da hist', np.unique(da, return_counts=True))
