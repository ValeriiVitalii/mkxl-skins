"""Пробник обмоток секции 1 (наручи и поножи): кости, куски, развёртка, текстуры под ними."""
import os
import sys

import numpy as np
from PIL import Image

import gear_lib as gl
from render import unpack_bones

OUT = sys.argv[1] if len(sys.argv) > 1 else '/tmp'
e = gl.Edit.load(gl.ORIG, gl.BODY)
v = gl.section_verts(e, 1)
rows = gl.section_rows(e, 1)
print('sec1 verts', len(v), 'rows', len(rows), 'chunk', e.mesh.sections[1].chunk)
ch = e.mesh.chunks[1]
print('chunk1 bones', [e.names[b] for b in ch.bone_map], 'rigid', ch.rigid, 'soft', ch.soft, 'maxinf', ch.max_influences)
bi, bw = unpack_bones(e.SK)
bmap = np.array(ch.bone_map)
main = bmap[bi[v, 0]]
from collections import Counter
cnt = Counter(e.names[b] for b in main)
print('main bone (slot0)', cnt.most_common())
pieces = gl.components(e, rows)
print('pieces', len(pieces))
for p in pieces:
    pv = np.unique(e.tris[p])
    P = e.P[pv]
    uv = e.UV[pv, :2]
    print(f'  rows {len(p)} verts {len(pv)} main {gl.main_bone(e, pv)} '
          f'x {P[:,0].min():.1f}..{P[:,0].max():.1f} y {P[:,1].min():.1f}..{P[:,1].max():.1f} z {P[:,2].min():.1f}..{P[:,2].max():.1f} '
          f'u {uv[:,0].min():.3f}..{uv[:,0].max():.3f} v {uv[:,1].min():.3f}..{uv[:,1].max():.3f} uv1 {e.UV[pv,2].min():.3f}..{e.UV[pv,2].max():.3f}')
tex = gl.read_textures(gl.ORIG)
for n, img in tex.items():
    a = np.asarray(img)
    print(n, img.size, img.mode)
    S = a.shape[0]
    for name, (u0, u1, v0, v1) in (('fore', (0.729, 0.877, 0.772, 0.99)), ('shin', (0.546, 0.721, 0.771, 0.99))):
        sub = a[int(v0 * S):int(v1 * S), int(u0 * S):int(u1 * S)]
        print('  ', name, 'mean', sub.reshape(-1, 4).mean(0).round(1), 'min', sub.reshape(-1, 4).min(0), 'max', sub.reshape(-1, 4).max(0))
    img.save(os.path.join(OUT, f'{n}.png'))
