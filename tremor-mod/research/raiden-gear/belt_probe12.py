"""Пробник сварки: вершины обхвата (остров развёртки на полосе), совпадающие по положению с вершинами вне обхвата."""
import numpy as np

import gear_lib as gl

e = gl.Edit.load(gl.ORIG, gl.BODY)
P = e.P.astype('f8')
belt = gl.components(e, gl.section_rows(e, 3))[0]
t = e.tris[belt]
band_t = t[(e.UV[t, 1] > 0.9).all(1)]
bv = np.unique(band_t)
g = np.unique(np.round(P, 3), axis=0, return_inverse=True)[1].ravel()
others = np.setdiff1d(np.arange(len(P)), bv)
sec_of = np.zeros(len(P), int)
for i in range(len(e.mesh.chunks)):
    sec_of[gl.section_verts(e, i)] = i
knot_t = t[~(e.UV[t, 1] > 0.9).all(1)]
knot_v = np.unique(knot_t)
for v in bv:
    mates = others[g[others] == g[v]]
    if len(mates):
        print(f'v{v} z {P[v,2]:6.2f} uv_v {e.UV[v,1]:.4f} mates', [(int(m), int(sec_of[m]), 'belt-other-island' if m in knot_v else '') for m in mates])
# внутренние совпадения внутри полосы (шов развёртки)
inner = 0
for v in bv:
    inner += ((g[bv] == g[v]).sum() > 1)
print('band verts with seam twins inside band:', inner)
