import sys, struct, numpy as np
from mkx_skelmesh import read_mesh, read_streams, mesh_skeleton
from mkx_package import Package
p = Package.load(sys.argv[1]); m = read_mesh(p, sys.argv[2]); s = read_streams(p, m)
P = s['positions']; print('verts', len(P), 'bbox', P.min(0), P.max(0))
print('uv sets', s['uv_sets'], 'uv rows', len(s['uv']), 'uv0 range', s['uv'][:, :2].min(0), s['uv'][:, :2].max(0), 'uv1', s['uv'][:, 2:].min(0), s['uv'][:, 2:].max(0))
print('uv second half == first half:', np.array_equal(s['uv'][:len(P)], s['uv'][len(P):]))
sk = s['skin']; print('skin sums A', np.unique(sk[:, :4].sum(1, dtype=int))[:8], 'B', np.unique(sk[:, 4:].sum(1, dtype=int))[:8])
print('tail', len(s['tail']), s['tail'].hex(' ', 4))
names, parents, q, t = mesh_skeleton(p, m)
print('bones', len(names), 'parents head', parents[:12])
for c in m.chunks[:1]: print('chunk0 bones', [names[b] for b in c.bone_map])
