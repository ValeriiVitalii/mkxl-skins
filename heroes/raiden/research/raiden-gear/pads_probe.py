"""Пробник: вершины рубахи на плечах (секция 0), их кости, развёртка и общие точки атласа сторон."""
import numpy as np

import gear_lib as gl
from mkx_package import Package
from render import unpack_bones, unpack_normals

pkg = Package.load(gl.ORIG)
e = gl.Edit.load(pkg, gl.BODY)
v0 = gl.section_verts(e, 0)
ch = e.mesh.chunks[0]
bmap = np.array(ch.bone_map)
print('chunk0 bones:', [e.names[b] for b in bmap])
print('max_infl', ch.max_influences, 'rigid', ch.rigid, 'soft', ch.soft)
bi, bw = unpack_bones(e.SK[v0])
# главная кость каждой вершины
main = bmap[np.minimum(bi[np.arange(len(v0)), bw.argmax(1)], len(bmap) - 1)]
names = np.array(e.names)[main]
for side in ('Left', 'Right'):
    want = [f'{side}Shoulder', f'{side}Arm', f'{side}ArmRoll_helper']
    sel = np.isin(names, want)
    print(side, 'verts with main bone in', want, sel.sum())
    for w in want:
        s = names == w
        if s.any():
            P = e.P[v0[s]]
            print('  ', w, s.sum(), 'y', P[:, 1].min().round(1), P[:, 1].max().round(1), 'z', P[:, 2].min().round(1), P[:, 2].max().round(1),
                  'x', P[:, 0].min().round(1), P[:, 0].max().round(1))
# все кости секции 0 с числом вершин
u, c = np.unique(names, return_counts=True)
print(sorted(zip(c.tolist(), u.tolist()), reverse=True)[:40])

print('--- кости ---')
m = gl.Model(gl.ORIG)
for b in ('Neck', 'Spine3', 'LeftShoulder', 'LeftArm', 'LeftArmRoll_helper', 'LeftForeArm', 'LeftElbow_helper', 'RightShoulder', 'RightArm', 'Head'):
    print(b, np.round(m.bones[b], 2))
# перед модели: лицо (секция 4) по x
v4 = gl.section_verts(e, 4)
print('skin x range', e.P[v4, 0].min(), e.P[v4, 0].max())

print('--- развёртка ---')
sides = {}
for side, sg in (('Left', -1), ('Right', 1)):
    want = [f'{side}Shoulder', f'{side}Arm', f'{side}ArmRoll_helper']
    sides[side] = v0[np.isin(names, want)]
L, R = sides['Left'], sides['Right']
for nm, vv in sides.items():
    uv = e.UV[vv, :2]
    print(nm, 'uv0 u', uv[:, 0].min().round(3), uv[:, 0].max().round(3), 'v', uv[:, 1].min().round(3), uv[:, 1].max().round(3))
    uv1 = e.UV[vv, 2:]
    print(nm, 'uv1 u', uv1[:, 0].min().round(3), uv1[:, 0].max().round(3), 'v', uv1[:, 1].min().round(3), uv1[:, 1].max().round(3))
# зеркальные пары по положению
PL = e.P[L] * [1, -1, 1]
d = np.linalg.norm(PL[:, None] - e.P[R][None], axis=-1)
j = d.argmin(1)
print('mirror dist max', d.min(1).max())
duv = e.UV[L, :2] - e.UV[R[j], :2]
print('uv diff L vs mirrored R: min', duv.min(0), 'max', duv.max(0))
rows = gl.section_rows(e, 0)
tl = rows[np.isin(e.tris[rows], L).all(1)]
tr = rows[np.isin(e.tris[rows], R).all(1)]
ml = gl.texel_mask(e.UV[:, :2], e.tris[tl], 2048)
mr = gl.texel_mask(e.UV[:, :2], e.tris[tr], 2048)
print('texels L', ml.sum(), 'R', mr.sum(), 'both', (ml & mr).sum())
# швы: вершины одного положения
g = gl._position_groups(e.P[L])
print('L verts', len(L), 'positions', g.max() + 1)
