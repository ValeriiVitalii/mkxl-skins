"""Пробник: латка дыры стягиванием забранных вершин к соседним оставшимся; атлас под забранными."""
from collections import deque

import numpy as np
from PIL import Image

import gear_belt as gb
import gear_lib as gl

S = 'build/probe/belt/'
o = gl.Edit.load(gl.ORIG, gl.BODY)
e = gl.Edit.load(gl.ORIG, gl.BODY)
res = gb.apply(e, o)
free = res.stock
used = np.setdiff1d(free.verts, res.rest.verts)
spent = np.where(np.isin(o.tris, used).any(1))[0]
dead = np.setdiff1d(spent, res.placed_rows)
print('забрано', len(used), 'строк', len(spent), 'вырожденных', len(dead))
P = o.P.astype('f8')
T = o.tris[spent].astype('i8')
nb = {}
for a, b, c in T.tolist():
    for x, y in ((a, b), (b, c), (c, a)):
        nb.setdefault(x, set()).add(y)
        nb.setdefault(y, set()).add(x)
usedset = set(used.tolist())
target, dist = {}, {}
q = deque()
for v in nb:
    if v not in usedset:
        target[v], dist[v] = v, 0
        q.append(v)
while q:
    x = q.popleft()
    for y in sorted(nb[x], key=lambda y: np.linalg.norm(P[y] - P[target[x]])):
        if y in usedset and y not in target:
            target[y], dist[y] = target[x], dist[x] + 1
            q.append(y)
print('не дотянулись', [v for v in usedset if v not in target], 'макс шаг', max(dist.values()))
M = np.vectorize(target.get)(T)
keep = (M[:, 0] != M[:, 1]) & (M[:, 1] != M[:, 2]) & (M[:, 0] != M[:, 2])
M, T0 = M[keep], T[keep]
f0 = -np.cross(P[T0[:, 1]] - P[T0[:, 0]], P[T0[:, 2]] - P[T0[:, 0]])
f1 = -np.cross(P[M[:, 1]] - P[M[:, 0]], P[M[:, 2]] - P[M[:, 0]])
dot = (gb._unit(f0) * gb._unit(f1)).sum(1)
key = [tuple(sorted(t)) for t in M.tolist()]
print('латка треугольников', len(M), 'перевёрнутых', (dot < 0).sum(), 'мин dot', dot.min().round(2), 'повторов', len(key) - len(set(key)))
# вершины латки без других рисуемых строк (сироты)
drawn = np.ones(len(o.tris), bool)
drawn[spent] = False
t = e.tris
drawn &= ~((t[:, 0] == t[:, 1]) & (t[:, 1] == t[:, 2]))
pv = np.unique(M)
lone = pv[~np.isin(pv, e.tris[drawn])]
print('вершин латки', len(pv), 'сирот', len(lone), 'z сирот', np.round(np.sort(P[lone, 2]), 1).tolist())
# атлас: под забранными строками и под латкой
size = 2048
uvs = o.UV[:, :2].astype('f8')
def m(rows_tris):
    return gl.texel_mask(uvs[rows_tris].reshape(-1, 2), np.arange(len(rows_tris) * 3).reshape(-1, 3), size)
under = m(o.tris[spent])
patch = m(M)
rows_all = np.concatenate([gl.section_rows(o, i) for i in gb.ATLAS_SECTIONS])
other = np.setdiff1d(rows_all[drawn[rows_all]], res.placed_rows)
vis = m(o.tris[other]) | gb._mask(gb._orig_edit(gl.HAT), np.arange(len(gb._orig_edit(gl.HAT).tris)), size)
print('точек под забранными', under.sum(), 'из них под латкой', (under & patch).sum(), 'под другими рисуемыми', (under & vis).sum())
free_px = under & ~vis
free2 = under & ~vis & ~patch
print('свободно (без латки)', free_px.sum(), 'свободно и вне латки', free2.sum())
ys, xs = np.nonzero(under)
print('рамка под забранными', xs.min(), xs.max(), ys.min(), ys.max())
img = np.zeros((size, size, 3), 'u1')
img[vis] = (90, 90, 90)
img[under] = (200, 60, 60)
img[patch & under] = (60, 60, 200)
img[free2] = (60, 200, 60)
x0, x1, y0, y1 = max(xs.min() - 60, 0), min(xs.max() + 60, size), max(ys.min() - 60, 0), min(ys.max() + 60, size)
Image.fromarray(img[y0:y1, x0:x1]).resize(((x1 - x0) * 2, (y1 - y0) * 2), Image.NEAREST).save(S + 'atlas_under.png')
print('кроп', x0, x1, y0, y1)

# сироты берут развёртку ближайшей не-сироты из своих треугольников латки
uv2 = uvs.copy()
loneset = set(lone.tolist())
for v in lone.tolist():
    cand = np.unique(M[(M == v).any(1)])
    cand = [c for c in cand.tolist() if c not in loneset]
    if not cand:
        print('сирота без соседа', v)
        continue
    c = min(cand, key=lambda c: np.linalg.norm(P[c] - P[v]))
    uv2[v] = uvs[c]
patch2 = gl.texel_mask(uv2[M].reshape(-1, 2), np.arange(len(M) * 3).reshape(-1, 3), size)
F = under & ~vis & ~patch2
print('латка после стяжки развёртки', patch2.sum(), 'свободно под забранными', F.sum())


def fits(F, h, w):
    c = np.cumsum(np.cumsum(np.pad(F.astype('i4'), ((1, 0), (1, 0))), 0), 1)
    s = c[h:, w:] - c[:-h, w:] - c[h:, :-w] + c[:-h, :-w]
    return np.argwhere(s == h * w)


L, W, MARG = 19.3, 3.0, 4
for d in np.arange(10.0, 2.0, -0.5):
    for name, (h, w) in (('стоя', (int(np.ceil(L * d)) + 2 * MARG, int(np.ceil(W * d)) + 2 * MARG)),
                         ('лёжа', (int(np.ceil(W * d)) + 2 * MARG, int(np.ceil(L * d)) + 2 * MARG))):
        pts = fits(F, h, w)
        if len(pts):
            print('плотность', d, name, 'окон', len(pts), 'пример', pts[len(pts) // 2], (h, w))
            break
    else:
        continue
    break
img = np.zeros((size, size, 3), 'u1')
img[vis] = (90, 90, 90)
img[under] = (200, 60, 60)
img[patch2] = (60, 60, 200)
img[F] = (60, 200, 60)
Image.fromarray(img[y0:y1, x0:x1]).resize(((x1 - x0) * 2, (y1 - y0) * 2), Image.NEAREST).save(S + 'atlas_under2.png')

# видимые треугольники (по gl.hidden) — насколько далеко от свободного места, по уровням
hb, hh = gl.hidden(gl.BODY), gl.hidden(gl.HAT)
hat = gb._orig_edit(gl.HAT)
vrows = rows_all[(~hb[o.tris[rows_all]]).any(1)]
hrows = np.where((~hh[hat.tris]).any(1))[0]
V = m(o.tris[vrows]) | gb._mask(hat, hrows, size)
print('видимых точек', V.sum())

def box(a, r):
    c = np.cumsum(np.cumsum(np.pad(a.astype('i4'), ((r + 1, r), (r + 1, r))), 0), 1)
    k = 2 * r + 1
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) > 0


def gap(y, x, h, w):
    for r in range(0, 400, 2):
        if box(V[max(y - r - 1, 0):y + h + r + 1, max(x - r - 1, 0):x + w + r + 1], 0)[r + 1 - min(r + 1, y) if False else 0:, :].any() if False else V[max(y - r, 0):y + h + r, max(x - r, 0):x + w + r].any():
            return r
    return 400


for d in (4.0, 4.5, 5.0):
    for (h, w) in ((int(np.ceil(W * d)) + 2 * MARG, int(np.ceil(L * d)) + 2 * MARG), (int(np.ceil(L * d)) + 2 * MARG, int(np.ceil(W * d)) + 2 * MARG)):
        pts = fits(F, h, w)
        if len(pts):
            g = [(gap(int(y), int(x), h, w), int(y), int(x)) for y, x in pts[::max(len(pts) // 40, 1)]]
            print('d', d, (h, w), 'окон', len(pts), 'лучший зазор до видимых', max(g))
img = np.zeros((size, size, 3), 'u1')
img[vis] = (90, 90, 90)
img[V] = (160, 160, 160)
img[patch2] = (60, 60, 200)
img[F] = (60, 200, 60)
Image.fromarray(img[y0:y1, x0:x1]).resize(((x1 - x0) * 2, (y1 - y0) * 2), Image.NEAREST).save(S + 'atlas_under3.png')
