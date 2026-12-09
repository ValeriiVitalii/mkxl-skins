"""Пробник места сидэ: профиль фартука спереди (x по высоте при y = ±5), губа пояса над ним, кости фартука."""
import numpy as np

import gear_lib as gl
from render import unpack_bones, unpack_normals

e = gl.Edit.load(gl.ORIG, gl.BODY)
P = e.P.astype('f8')
N = unpack_normals(e.T).astype('f8')
rows0 = gl.section_rows(e, 0)
pieces = gl.components(e, rows0)
apron = pieces[2]
av = np.unique(e.tris[apron])
bm = np.array(e.mesh.chunks[0].bone_map)
bi, bw = unpack_bones(e.SK)
print('apron verts', len(av), 'front', (P[av, 0] > 0).sum())

def ray_x(tris_rows, y, z):
    """x самой передней точки поверхности на луче вдоль x через (y, z)."""
    t = P[e.tris[tris_rows]]
    a = t[:, 0, 1:]
    v0, v1 = t[:, 1, 1:] - a, t[:, 2, 1:] - a
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    ok = np.abs(den) > 1e-9
    p = np.array([y, z]) - a
    u = (p[:, 0] * v1[:, 1] - v1[:, 0] * p[:, 1]) / np.where(ok, den, 1)
    w = (v0[:, 0] * p[:, 1] - p[:, 0] * v0[:, 1]) / np.where(ok, den, 1)
    hit = ok & (u >= -1e-6) & (w >= -1e-6) & (u + w <= 1 + 1e-6)
    if not hit.any():
        return np.nan
    x = t[hit, 0, 0] + u[hit] * (t[hit, 1, 0] - t[hit, 0, 0]) + w[hit] * (t[hit, 2, 0] - t[hit, 0, 0])
    return x.max()

belt = gl.components(e, gl.section_rows(e, 3))[0]
pants = pieces[0]
for y in (-7, -5, -3, 0, 3, 5, 7):
    line = []
    for z in (136, 134, 132, 130, 128, 127, 126.5, 126, 125.5, 125, 124, 122, 120, 116, 112, 108, 104, 100):
        line.append(f'{z}:{ray_x(apron, y, z):5.1f}/{ray_x(belt, y, z):5.1f}/{ray_x(pants, y, z):5.1f}')
    print(f'y={y}: ' + ' '.join(line))
# кости фартука спереди по высоте
fr = av[(P[av, 0] > 5) & (np.abs(P[av, 1]) < 9)]
for v in fr[np.argsort(-P[fr, 2])][:40:2]:
    print(f'  z {P[v,2]:6.1f} y {P[v,1]:5.1f} x {P[v,0]:5.1f} n {N[v].round(2)} ',
          {e.names[bm[bi[v, k]]]: int(round(bw[v, k] * 255)) for k in range(4) if bw[v, k] > 0})
