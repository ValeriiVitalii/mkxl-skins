"""Пробник раскладки буферов мешей Raiden_B и Raiden_B_Hat_sk (для gear_lib)."""
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..', 'tools'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'tremor', 'research', 'real-skin'))

from mkx_package import Package  # noqa: E402
from mkx_skelmesh import read_mesh, read_streams, mesh_skeleton  # noqa: E402
from render import unpack_bones  # noqa: E402

ORIG = os.path.join(ROOT, 'backup', 'CHAR_Raiden_B.xxx')
p = Package.load(ORIG)
print('size', os.path.getsize(ORIG), 'data', len(p.data))
for name in ('Raiden_B', 'Raiden_B_Hat_sk'):
    m = read_mesh(p, name)
    s = read_streams(p, m)
    n = s['count']
    print('==', name, 'export', m.export.offset, m.export.size, 'verts', n, 'tris', len(m.indices) // 3)
    print('  sections', [(x.material, x.chunk, x.base_index, x.triangles) for x in m.sections])
    print('  chunks', [(c.base_vertex, len(c.bone_map), c.rigid, c.soft, c.max_influences) for c in m.chunks])
    print('  point_map count', len(s['point_map']), 'unique', len(np.unique(s['point_map'])), 'max', s['point_map'].max())
    d = p.data
    # заголовки потоков
    for key, stride in (('positions', 12), ('tangents', 8), ('skin', 8), ('uv', 8)):
        at = s[key + '_at']
        hdr = struct.unpack_from('<III', d, at - 12)
        print(f'  {key:10} at {at} header {hdr}')
    print('  uv_sets', s['uv_sets'], 'uv rows', len(s['uv']), 'color', 'color_at' in s)
    uv = np.frombuffer(d, '<u2', len(s['uv']) * 4, s['uv_at']).reshape(-1, 4)
    if len(uv) >= 2 * n:
        print('  uv halves equal:', np.array_equal(uv[:n], uv[n:2 * n]), 'rest', len(uv) - 2 * n)
    print('  adjacency count', s['adjacency_count'], '= 12*tris?', s['adjacency_count'] == 12 * (len(m.indices) // 3))
    adj = np.frombuffer(d, '<u2', s['adjacency_count'], s['adjacency_at']).reshape(-1, 12)
    idx = np.array(m.indices).reshape(-1, 3)
    if len(adj) == len(idx):
        print('  adj[:, :3] == tris', (adj[:, :3] == idx).all())
        pm = s['point_map']
        P = s['positions']
        # согласованность: ребро k у треугольника — пара (3+2k, 4+2k); угол — 9+k
        same_pos = lambda a, b: np.all(np.isclose(P[a], P[b], atol=1e-3), axis=-1)
        for k in range(3):
            a, b = idx[:, k], idx[:, (k + 1) % 3]
            e0, e1 = adj[:, 3 + 2 * k], adj[:, 4 + 2 * k]
            print(f'   edge{k}: adj pair pos == ({k},{(k + 1) % 3}) {(same_pos(e0, a) & same_pos(e1, b)).mean():.3f}'
                  f' swapped {(same_pos(e0, b) & same_pos(e1, a)).mean():.3f}'
                  f' own {((e0 == a) & (e1 == b)).mean():.3f} / {((e0 == b) & (e1 == a)).mean():.3f}')
        for k in range(3):
            c = adj[:, 9 + k]
            print(f'   corner{k}: pos == vert{k} {same_pos(c, idx[:, k]).mean():.3f} own {(c == idx[:, k]).mean():.3f}')
    print('  tail', len(s['tail']), s['tail'][:64].hex())
    names = mesh_skeleton(p, m)[0]
    print('  skeleton bones', len(names), names[:6])
    bi, bw = unpack_bones(s['skin'])
    for ci, c in enumerate(m.chunks):
        sl = slice(c.base_vertex, c.base_vertex + c.rigid)
        r = np.arange(c.base_vertex, c.base_vertex + c.rigid)
        ss = np.arange(c.base_vertex + c.rigid, c.base_vertex + c.rigid + c.soft)
        print(f'   chunk{ci} rigid w0==1 {(bw[r, 0] == 1).mean() if len(r) else None}'
              f' soft nz-weights hist {np.bincount((bw[ss] > 0).sum(1), minlength=5) if len(ss) else None}'
              f' max idx {bi[c.base_vertex:c.base_vertex + c.rigid + c.soft].max()} bmap {len(c.bone_map)}')
# сохранение без правок
out = os.path.join(HERE, 'build', 'probe_roundtrip.xxx')
os.makedirs(os.path.dirname(out), exist_ok=True)
p.save(out, target_size=os.path.getsize(ORIG))
print('save roundtrip identical:', open(out, 'rb').read() == open(ORIG, 'rb').read())
os.remove(out)
