"""Пробник: где в атласе плечи; совпадают ли треугольники левого и правого плеча."""
import numpy as np
from PIL import Image, ImageDraw

import gear_lib as gl
from mkx_package import Package
from render import unpack_bones

pkg = Package.load(gl.ORIG)
e = gl.Edit.load(pkg, gl.BODY)
v0 = gl.section_verts(e, 0)
bmap = np.array(e.mesh.chunks[0].bone_map)
bi, bw = unpack_bones(e.SK[v0])
main = np.array(e.names)[bmap[np.minimum(bi[np.arange(len(v0)), bw.argmax(1)], len(bmap) - 1)]]
side_v = {s: v0[np.isin(main, [f'{s}Shoulder', f'{s}Arm', f'{s}ArmRoll_helper'])] for s in ('Left', 'Right')}
rows = gl.section_rows(e, 0)
tex = gl.read_textures(pkg, ['Raiden_B_DIFF'])['Raiden_B_DIFF'].convert('RGB')
S = 2048
img = tex.copy()
d = ImageDraw.Draw(img, 'RGBA')
for s, col in (('Left', (255, 0, 0, 90)), ('Right', (0, 80, 255, 90))):
    tr = rows[np.isin(e.tris[rows], side_v[s]).any(1)]
    for t in e.tris[tr]:
        d.polygon([tuple(p) for p in e.UV[t, :2] * S], fill=col, outline=col[:3] + (200,))
img.save('build/probe/pads_atlas.png')
img.resize((1024, 1024)).save('build/probe/pads_atlas_small.png')

# треугольник слева -> зеркальный справа: совпадает ли развёртка
L, R = side_v['Left'], side_v['Right']
tl = rows[np.isin(e.tris[rows], L).all(1)]
tr = rows[np.isin(e.tris[rows], R).all(1)]
key = lambda P: [tuple(x) for x in np.round(P, 2).reshape(-1, 9).tolist()]
cl = e.P[e.tris[tl]].astype("f8") * [1, -1, 1]
cr = e.P[e.tris[tr]].astype("f8")
def canon(P, UV):
    out = {}
    for p, uv in zip(P, UV):
        o = np.lexsort(np.round(p, 2).T[::-1])
        out[tuple(np.round(p[o], 2).ravel().tolist())] = uv[o]
    return out
A = canon(cl, e.UV[e.tris[tl], :2])
B = canon(cr, e.UV[e.tris[tr], :2])
same = diff = miss = 0
offs = []
for k, uv in A.items():
    if k not in B:
        miss += 1
        continue
    dd = uv - B[k]
    if np.abs(dd).max() < 1e-3:
        same += 1
    else:
        diff += 1
        offs.append(np.round(dd.mean(0), 3))
print('tris L', len(tl), 'R', len(tr), 'same uv', same, 'diff', diff, 'missing', miss)
u, c = np.unique(np.array(offs), axis=0, return_counts=True) if offs else ([], [])
print(list(zip([tuple(x) for x in u], c))[:20])
