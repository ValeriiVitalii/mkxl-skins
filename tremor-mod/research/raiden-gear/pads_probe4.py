"""Пробник: сварка вершин плеча с другими секциями, Pmsk и альфа Diff под плечами."""
import numpy as np

import gear_lib as gl
from mkx_package import Package
from render import unpack_bones

pkg = Package.load(gl.ORIG)
e = gl.Edit.load(pkg, gl.BODY)
v0 = gl.section_verts(e, 0)
bmap = np.array(e.mesh.chunks[0].bone_map)
bi, bw = unpack_bones(e.SK[v0])
main = np.array(e.names)[bmap[np.minimum(bi[np.arange(len(v0)), bw.argmax(1)], len(bmap) - 1)]]
L = v0[np.isin(main, ['LeftShoulder', 'LeftArm', 'LeftArmRoll_helper'])]
others = np.setdiff1d(np.arange(len(e.P)), v0)
key = {tuple(p) for p in np.round(e.P[others], 3).tolist()}
weld = np.array([tuple(p) in key for p in np.round(e.P[L], 3).tolist()])
print('L welded to other sections:', weld.sum())
sec_of = e.chunk_of(np.arange(len(e.P)))
for v in L[weld]:
    same = np.where(np.all(np.round(e.P, 3) == np.round(e.P[v], 3), axis=1))[0]
    print(v, e.P[v].round(1), 'sections', sorted(set(sec_of[same].tolist())))
# соседи по секции 0, не из L: что вокруг плеча
rows = gl.section_rows(e, 0)
t = e.tris[rows]
ring = np.setdiff1d(np.unique(t[np.isin(t, L).any(1)]), L)
nm = main[np.searchsorted(v0, ring)]
u, c = np.unique(nm, return_counts=True)
print('neighbours of L in sec0 by bone', dict(zip(u.tolist(), c.tolist())))
tex = gl.read_textures(pkg)
tl = rows[np.isin(t, L).all(1)]
mask = gl.texel_mask(e.UV[:, :2], e.tris[tl], 2048)
for n in ('Raiden_B_DIFF', 'Raiden_B_Pmsk'):
    a = np.asarray(tex[n]).astype(int)
    px = a[mask]
    print(n, 'under L: mean', px.mean(0).round(1), 'std', px.std(0).round(1), 'min', px.min(0), 'max', px.max(0))
    allm = gl.texel_mask(e.UV[:, :2], e.tris[rows], 2048)
    px = a[allm & ~mask]
    print(n, 'rest of sec0: mean', px.mean(0).round(1), 'std', px.std(0).round(1))
print('Norm size', tex['Raiden_B_Norm'].size, 'mode', tex['Raiden_B_Norm'].mode)
a = np.asarray(tex['Raiden_B_Norm']).astype(int)
m4 = gl.texel_mask(e.UV[:, :2], e.tris[tl], 4096)
print('Norm under L mean', a[m4].mean(0).round(1), 'std', a[m4].std(0).round(1))
# секция 2 (капюшон) около плеча
v2 = gl.section_verts(e, 2)
P2 = e.P[v2]
near = P2[(P2[:, 1] < -8) & (P2[:, 2] > 165)]
print('hood verts near left shoulder', len(near), 'y min', near[:, 1].min() if len(near) else None)
v3 = gl.section_verts(e, 3)
P3 = e.P[v3]
near = P3[(P3[:, 1] < -5) & (P3[:, 2] > 165)]
print('sec3 verts near left shoulder', len(near), 'y min', near[:, 1].min() if len(near) else None, 'z', near[:, 2].min() if len(near) else None)
