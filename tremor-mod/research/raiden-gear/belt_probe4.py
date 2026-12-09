"""Пробник запаса секции 0: где свободные вершины, их кости, высоты, развёртка; куски фартука."""
import numpy as np

import gear_lib as gl
from render import unpack_bones

e = gl.Edit.load(gl.ORIG, gl.BODY)
hid = gl.hidden(gl.BODY)
v0 = gl.section_verts(e, 0)
hv = v0[hid[v0]]
ch = e.mesh.chunks[0]
soft_lo = ch.base_vertex + ch.rigid
P = e.P
print('hidden sec0', len(hv), 'rigid', (hv < soft_lo).sum())
z = P[hv, 2]
print('z hist', np.histogram(z, bins=[80, 90, 100, 105, 110, 115, 120, 125, 130, 140])[0])
print('x hist (front +)', np.histogram(P[hv, 0], bins=[-30, -10, -5, 0, 5, 10, 15, 30])[0])
bmap = np.array(ch.bone_map)
bi, bw = unpack_bones(e.SK[hv])
top = bmap[bi[:, 0]]
names, cnt = np.unique(top, return_counts=True)
print('top bones', {e.names[n]: int(c) for n, c in zip(names, cnt)})
above = hv[P[hv, 2] > 120]
print('above 120:', len(above), 'rigid', (above < soft_lo).sum(), 'front(x>0)', (P[above, 0] > 0).sum())
hr = gl.hidden_rows(gl.BODY)
rows0 = gl.section_rows(e, 0)
print('hidden rows sec0', hr[rows0].sum())
# куски секции 0
pieces = gl.components(e, rows0)
print('sec0 pieces', len(pieces))
for i, r in enumerate(pieces[:12]):
    v = np.unique(e.tris[r])
    print(f' piece {i}: rows {len(r)} verts {len(v)} z {P[v,2].min():.1f}-{P[v,2].max():.1f} x {P[v,0].min():.1f}-{P[v,0].max():.1f} '
          f'y {P[v,1].min():.1f}-{P[v,1].max():.1f} main {gl.main_bone(e, v)} hidden {hid[v].sum()} '
          f'uv u {e.UV[v,0].min():.2f}-{e.UV[v,0].max():.2f} v {e.UV[v,1].min():.2f}-{e.UV[v,1].max():.2f}')
# какие куски содержат запас
for i, r in enumerate(pieces):
    v = np.unique(e.tris[r])
    if hid[v].any():
        print(' stock in piece', i, hid[v].sum())
uv = e.UV[hv, :2]
print('stock uv', uv.min(0), uv.max(0))
