import os, struct, numpy as np
from donor import load, ROOT
p, m, s, mats = load(os.path.join(ROOT, 'backup', 'CHAR_Tremor_A.xxx'), 'Tremor_A')
idx = np.array(m.indices).reshape(-1, 3)
adj = np.frombuffer(p.data, '<u2', s['adjacency_count'], s['adjacency_at']).reshape(-1, 12)
pm = s['point_map']
print('tris', len(idx), 'adj rows', len(adj))
for t in (0, 1, 5000, 30000):
    print(idx[t], adj[t], 'points', pm[idx[t]], pm[adj[t]])
print('first three == tri:', (adj[:, :3] == idx).all())
# dominant-vertex style check
print('cols equal to tri vertex (by point):', [(pm[adj[:, k]] == pm[idx[:, j]]).mean().round(3) for k in range(12) for j in range(3) if (pm[adj[:, k]] == pm[idx[:, j]]).mean() > 0.5])
uv = s['uv'][:s['count']]
print('uv0 vs uv1 sample (section 0 plate):', uv[m.chunks[0].base_vertex + 800: m.chunks[0].base_vertex + 806])
print('uv1 == uv0 share:', np.isclose(uv[:, :2], uv[:, 2:], atol=1e-3).all(1).mean())
for i, c in enumerate(m.chunks):
    u = uv[c.base_vertex:c.base_vertex + c.rigid + c.soft]
    print(i, mats[m.sections[i].material], 'uv0', u[:, :2].min(0).round(2), u[:, :2].max(0).round(2), 'uv1', u[:, 2:].min(0).round(2), u[:, 2:].max(0).round(2))
