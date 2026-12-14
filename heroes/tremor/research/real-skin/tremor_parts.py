import os, sys, numpy as np
from donor import load, ROOT
from mkx_skelmesh import mesh_skeleton
from render import unpack_bones

def components(m, s, si):
    idx = np.array(m.indices); sec = m.sections[si]
    tris = idx[sec.base_index:sec.base_index + sec.triangles * 3].reshape(-1, 3)
    pm = s['point_map']; parent = {}
    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for a, b, c in pm[tris]:
        ra = find(a); parent[find(b)] = ra; parent[find(c)] = ra
    comp = np.array([find(pm[t[0]]) for t in tris])
    return [tris[comp == c] for c in sorted(set(comp), key=lambda c: -(comp == c).sum())]

if __name__ == '__main__':
    p, m, s, mats = load(os.path.join(ROOT, 'backup', 'CHAR_Tremor_A.xxx'), 'Tremor_A')
    names = mesh_skeleton(p, m)[0]
    P = s['positions']; bi, bw = unpack_bones(s['skin'])
    for si in (0, 6, 7):
        ch = m.chunks[m.sections[si].chunk]; bmap = np.array(ch.bone_map)
        print('section', si, mats[m.sections[si].material])
        for tt in components(m, s, si)[:30]:
            v = np.unique(tt); w = np.zeros(len(names))
            for k in range(4): np.add.at(w, bmap[bi[v, k]], bw[v, k])
            top = [f'{names[i]}:{w[i]/len(v):.2f}' for i in np.argsort(-w)[:3] if w[i] > 0]
            if P[v, 2].mean() > 150:
                print(f'   tris {len(tt):5} verts {len(v):5} bbox {P[v].min(0).round(0)} {P[v].max(0).round(0)} {top}')
