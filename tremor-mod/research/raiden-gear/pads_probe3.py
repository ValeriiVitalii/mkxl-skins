"""Пробник: вершины левого плеча в осях руки (s вдоль руки, θ вокруг, r до оси) и острова развёртки."""
import numpy as np

import gear_lib as gl
from mkx_package import Package
from render import unpack_bones, unpack_normals

pkg = Package.load(gl.ORIG)
e = gl.Edit.load(pkg, gl.BODY)
m = gl.Model(gl.ORIG)
v0 = gl.section_verts(e, 0)
bmap = np.array(e.mesh.chunks[0].bone_map)
bi, bw = unpack_bones(e.SK[v0])
main = np.array(e.names)[bmap[np.minimum(bi[np.arange(len(v0)), bw.argmax(1)], len(bmap) - 1)]]
L = v0[np.isin(main, ['LeftShoulder', 'LeftArm', 'LeftArmRoll_helper'])]
A, B = m.bones['LeftArm'], m.bones['LeftForeArm']
d = (B - A) / np.linalg.norm(B - A)
up = np.array([0, 0, 1.0]) - d * d[2]
up /= np.linalg.norm(up)
fw = np.cross(d, up)   # для левой руки d ~ -y: d x up = ?
print('d', d.round(3), 'up', up.round(3), 'fw', fw.round(3))
P = e.P[L].astype('f8') - A
s = P @ d
x, y = P @ up, P @ fw
th = np.degrees(np.arctan2(y, x))
r = np.hypot(x, y)
uv = e.UV[L, :2]
isl = np.where(uv[:, 1] > 0.7, 'sleeve', np.where(uv[:, 1] < 0.3, 'front', 'back'))
o = np.lexsort((th, np.round(s)))
for i in o:
    print(f'{L[i]:6d} s={s[i]:6.1f} th={th[i]:7.1f} r={r[i]:5.1f} z={e.P[L[i],2]:6.1f} {isl[i]:6s} uv=({uv[i,0]:.3f},{uv[i,1]:.3f}) {main[np.searchsorted(v0, L[i])]}')

print('--- расстояние до ворота и капюшона ---')
other = np.concatenate([gl.section_verts(e, 2), gl.section_verts(e, 3)])
dist = np.linalg.norm(e.P[L][:, None].astype('f8') - e.P[other][None], axis=-1).min(1)
for i in np.argsort(dist)[:40]:
    print(f'{L[i]} s={s[i]:6.1f} th={-th[i]:7.1f} r={r[i]:5.1f} dist={dist[i]:5.2f} P={e.P[L[i]].round(1)}')
