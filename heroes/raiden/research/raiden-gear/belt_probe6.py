"""Пробник пояса: профиль обхвата спереди (x по высоте), нормали, что под ним (фартук, штаны, рубаха)."""
import numpy as np

import gear_lib as gl
from render import unpack_bones, unpack_normals

e = gl.Edit.load(gl.ORIG, gl.BODY)
P = e.P.astype('f8')
N = unpack_normals(e.T).astype('f8')
rows3 = gl.section_rows(e, 3)
belt = gl.components(e, rows3)[0]
bv = np.unique(e.tris[belt])
bmap3 = np.array(e.mesh.chunks[3].bone_map)
bi, bw = unpack_bones(e.SK)
def bones_of(v, ch):
    bm = np.array(e.mesh.chunks[ch].bone_map)
    return {e.names[bm[bi[v, k]]]: int(bw[v, k] * 255) for k in range(4) if bw[v, k] > 0}

for ang_deg in (0, 45, 90, 135, 180, -90):
    ang = np.radians(ang_deg)
    d = np.array([np.cos(ang), np.sin(ang)])
    r = P[bv, :2] @ d
    perp = np.abs(P[bv, :2] @ np.array([-d[1], d[0]]))
    sel = bv[(perp < 1.5) & (r > 0)]
    sel = sel[np.argsort(P[sel, 2])]
    print(f'--- угол {ang_deg}: {len(sel)} вершин')
    for v in sel:
        rad = P[v, :2] @ d
        nr = N[v, :2] @ d
        print(f'  v{v} z {P[v,2]:6.2f} r {rad:6.2f} n_r {nr:+.2f} n_z {N[v,2]:+.2f} {bones_of(v, 3)}')
