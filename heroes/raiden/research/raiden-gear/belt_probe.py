"""Пробник пояса: строение секции 3 (куски, кости, высоты) и запаса секции 0 под фартуком."""
import numpy as np

import gear_lib as gl
from render import unpack_bones

e = gl.Edit.load(gl.ORIG, gl.BODY)
print('chunks', [(c.base_vertex, c.rigid, c.soft, c.max_influences, len(c.bone_map)) for c in e.mesh.chunks])
for ci in (0, 3):
    print('bone map', ci, [e.names[b] for b in e.mesh.chunks[ci].bone_map])

rows = gl.section_rows(e, 3)
pieces = gl.components(e, rows)
print('sec3 rows', len(rows), 'verts', len(gl.section_verts(e, 3)), 'pieces', len(pieces))
for i, r in enumerate(pieces):
    v = np.unique(e.tris[r])
    P = e.P[v]
    bi, bw = unpack_bones(e.SK[v])
    print(f'piece {i}: rows {len(r)} verts {len(v)} z {P[:,2].min():.1f}-{P[:,2].max():.1f} '
          f'x {P[:,0].min():.1f}-{P[:,0].max():.1f} y {P[:,1].min():.1f}-{P[:,1].max():.1f} main {gl.main_bone(e, v)}')
    # кости по вершинам
    bmap = np.array(e.mesh.chunks[3].bone_map)
    top = bmap[bi[:, 0]]
    names, cnt = np.unique(top, return_counts=True)
    print('   top bones', {e.names[n]: int(c) for n, c in zip(names, cnt)})
    uv = e.UV[v, :2]
    print(f'   uv u {uv[:,0].min():.3f}-{uv[:,0].max():.3f} v {uv[:,1].min():.3f}-{uv[:,1].max():.3f}')
