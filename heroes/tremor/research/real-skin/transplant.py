"""Примерка: детали брони с плеч другого персонажа на Тремора. Геометрия и веса — настоящие, из пакетов игры."""
import os, sys, numpy as np
from PIL import Image
from donor import load, GAME, ROOT, world_bones
from mkx_skelmesh import mesh_skeleton
from mkx_package import Package
import mkx_texture
from render import Canvas, unpack_normals, unpack_bones

SHOULDER = ('Shoulder', 'Arm')


def shoulder_parts(p, m, s, sections, zmin=150.0, ymin=14.0, min_w=0.45, scale=1.0, max_y=70.0):
    """Связные детали выбранных секций, привязанные в основном к костям плеча/руки. -> (индексы треугольников, вершины)."""
    names = mesh_skeleton(p, m)[0]
    P = s['positions'] * scale
    idx = np.array(m.indices)
    bi, bw = unpack_bones(s['skin'])
    pm = s['point_map']
    is_sh = np.array([any(k in n for k in SHOULDER) and 'Fore' not in n and 'Hand' not in n and 'Elbow' not in n for n in names])
    picked = []
    for si in sections:
        sec = m.sections[si]; ch = m.chunks[sec.chunk]
        tris = idx[sec.base_index:sec.base_index + sec.triangles * 3].reshape(-1, 3)
        parent = {}
        def find(x):
            while parent.setdefault(x, x) != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x
        for a, b, c in pm[tris]:
            ra = find(a); parent[find(b)] = ra; parent[find(c)] = ra
        comp = np.array([find(pm[t[0]]) for t in tris])
        bmap = np.array(ch.bone_map)
        for cid in set(comp):
            tt = tris[comp == cid]; v = np.unique(tt)
            w = sum((bw[v, k] * is_sh[bmap[bi[v, k]]]).sum() for k in range(4)) / len(v)
            c0, c1 = P[v].min(0), P[v].max(0)
            ctr = (c0 + c1) / 2
            if w >= min_w and ctr[2] > zmin and ymin < abs(ctr[1]) < max_y:
                picked.append((si, tt, w, c0, c1))
    return picked


def diffuse(pkg, hint):
    cands = [e.name for e in pkg.exports if e.class_name == 'Texture2D' and hint.lower() in e.name.lower()]
    for name in cands:
        try:
            t = mkx_texture.read_texture(pkg, name)
            return name, mkx_texture.decode_mip(pkg, t.mips[0])
        except Exception as ex:
            print('  texture', name, 'failed:', ex)
    return None, None


if __name__ == '__main__':
    tp, tm, ts, tmats = load(os.path.join(ROOT, 'backup', 'CHAR_Tremor_A.xxx'), 'Tremor_A')
    TP, TN, TUV = ts['positions'], unpack_normals(ts['tangents']), ts['uv'][:ts['count'], :2]
    tidx = np.array(tm.indices)
    tdiff = Image.open(os.path.join(ROOT, 'out', 'Tremor_A1_Diff.png')).resize((2048, 2048))
    eyes = Image.open(os.path.join(ROOT, 'out', 'Tremor_A_EyesMouth_Diff.png'))
    donors = [('CHAR_Shinnok_B.xxx', 'Shinnok_B', [0, 5], 173.4 / 166.1, 'SH_B'), ('CHAR_Shinnok_A.xxx', 'Shinnok_A', [2], 173.4 / 166.1, 'SH_A'),
              ('CHAR_QuanChi_A.xxx', 'QuanChi_A', [3, 6], 1.0, 'QC_A'), ('CHAR_Predator_A.xxx', 'Predator_A', [1], 1.0, 'PR_A'),
              ('char_subzero_a.xxx', 'SubZero_A', None, 173.4 / 166.1, 'SZ_A'), ('char_scorpion_a.xxx', 'Scorpion_A', None, 173.4 / 166.1, 'SC_A')]
    only = sys.argv[1:]
    for f, mesh, secs, scale, hint in donors:
        if only and mesh not in only: continue
        p, m, s, mats = load(os.path.join(GAME, f), mesh)
        if secs is None:
            secs = [i for i, sec in enumerate(m.sections) if any(k in mats[sec.material] for k in ('Metal', 'Armor'))]
        parts = shoulder_parts(p, m, s, secs, scale=scale)
        ntri = sum(len(t) for _, t, *_ in parts); nv = len(np.unique(np.concatenate([t.ravel() for _, t, *_ in parts]))) if parts else 0
        print(mesh, 'sections', [(i, mats[m.sections[i].material]) for i in secs], '-> parts', len(parts), 'tris', ntri, 'verts', nv)
        for si, tt, w, c0, c1 in sorted(parts, key=lambda x: -len(x[1]))[:8]:
            print(f'   sec {si} tris {len(tt)} w {w:.2f} bbox {c0.round(0)} {c1.round(0)}')
        texname, tex = diffuse(p, hint + '1_Diff') if True else (None, None)
        if tex is None: texname, tex = diffuse(p, '_Diff')
        print('   texture', texname, None if tex is None else tex.size)
        DP, DN, DUV = s['positions'] * scale, unpack_normals(s['tangents']), s['uv'][:s['count'], :2]
        for view, yaw, center, sc in (('front', 0.0, (0, 0, 165), 9.0), ('q', 0.7, (0, 0, 165), 9.0), ('full', 0.0, (0, 0, 110), 4.3)):
            c = Canvas(900 if view != 'full' else 700, 700 if view != 'full' else 1000, center, sc, yaw=yaw)
            for i, sec in enumerate(tm.sections):
                if i in (5, 8): continue
                c.draw(TP, TN, tidx[sec.base_index:sec.base_index + sec.triangles * 3], TUV, eyes if i == 4 else tdiff)
            for si, tt, *_ in parts:
                c.draw(DP, DN, tt, DUV, tex, color=(0.55, 0.57, 0.62), spec=0.35)
            c.image().save(f'img/transplant_{mesh}_{view}.png')
