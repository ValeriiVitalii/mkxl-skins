"""Пробник: профиль конуса спереди и поля сзади слева (лучи против треугольников оболочки), голова под шляпой."""
import numpy as np

import gear_lib as gl
from mkx_package import Package
from render import unpack_normals

pkg = Package.load(gl.ORIG)
e = gl.Edit.load(pkg, gl.HAT)
parts = gl.components(e, gl.section_rows(e, 0))
shell = e.tris[parts[0]].astype('i8')
T = e.P.astype('f8')[shell]


def hits(o, d):
    o, d = np.asarray(o, 'f8'), np.asarray(d, 'f8')
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    e1, e2 = b - a, c - a
    p = np.cross(d, e2)
    det = (e1 * p).sum(1)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
    s = o - a
    u = (s * p).sum(1) * inv
    q = np.cross(s, e1)
    v = (d * q).sum(1) * inv
    t = (e2 * q).sum(1) * inv
    m = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
    n = -np.cross(e1, e2)          # обход в буфере обратный
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    out = sorted(zip(t[m], np.where(m)[0]))
    return [(round(float(tt), 3), np.round(o + tt * d, 2), np.round(n[i], 2)) for tt, i in out]


print('спереди, луч -X на высоте z:')
for z in (0, 2, 4, 6, 8, 10, 12, 14, 16):
    h = hits((60, 0, z), (-1, 0, 0))
    print(f'  z {z}: {[(x[1][0], tuple(x[2])) for x in h[:4]]}')
th = np.radians(-130)
print('сзади слева, луч +Z на радиусе r:')
for r in (18, 20, 22, 24, 25, 26, 26.5, 27):
    h = hits((r * np.cos(th), r * np.sin(th), -30), (0, 0, 1))
    print(f'  r {r}: {[(x[1][2], tuple(x[2])) for x in h]}')
# профиль кромки полей: по вершинам
P = e.P[np.unique(shell)]
r = np.hypot(P[:, 0] - 0, P[:, 1])
print('r max', r.max(), 'z при r>26:', P[r > 26, 2].min(), P[r > 26, 2].max())
for lo in (20, 22, 24, 25, 26, 26.5, 27):
    s = (r > lo) & (r < lo + 0.5)
    if s.any():
        print(f'  r {lo}–{lo+0.5}: z {P[s, 2].min():.2f}–{P[s, 2].max():.2f}')
# голова: верх головы под шляпой в координатах шляпы
_, R, t = gl.hat_socket(pkg)
b = gl.Edit.load(pkg, gl.BODY)
H = (b.P.astype('f8') - t) @ R
sel = H[:, 2] > -15
print('тело выше z=-15 (шляпа): верх', H[sel, 2].max(), 'радиус макс на z>-2:', np.hypot(H[H[:, 2] > -2, 0], H[H[:, 2] > -2, 1]).max())
for z in (-12, -8, -4, -2, 0, 2, 4, 6, 8, 10):
    s = (H[:, 2] > z - 0.5) & (H[:, 2] < z + 0.5)
    if s.any():
        print(f'  тело z {z}: x {H[s,0].min():.1f}..{H[s,0].max():.1f}, y {H[s,1].min():.1f}..{H[s,1].max():.1f}')
