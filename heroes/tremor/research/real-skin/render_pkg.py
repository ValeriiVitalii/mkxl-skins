"""Рендер Tremor_A из произвольного пакета: render_pkg.py <пакет> <префикс картинок>"""
import os, sys, numpy as np
from PIL import Image
from donor import ROOT, load
from render import Canvas, unpack_normals
p, m, s, mats = load(sys.argv[1], 'Tremor_A')
P, N, UV = s['positions'], unpack_normals(s['tangents']), s['uv'][:s['count'], :2]
idx = np.array(m.indices)
diff = Image.open(os.path.join(ROOT, 'out', 'Tremor_A1_Diff.png')).resize((2048, 2048))
eyes = Image.open(os.path.join(ROOT, 'out', 'Tremor_A_EyesMouth_Diff.png'))
print('sections', len(m.sections), 'verts', s['count'], 'tris', sum(x.triangles for x in m.sections))
for view, yaw, center, sc, size in (('front', 0.0, (0, 0, 168), 8.0, (900, 620)), ('q', 0.75, (0, 0, 168), 8.0, (900, 620)), ('back', np.pi, (0, 0, 168), 8.0, (900, 620))):
    c = Canvas(size[0], size[1], center, sc, yaw=yaw)
    for i, sec in enumerate(m.sections):
        if mats[sec.material] in ('TR_A_EyeFilm_MIC', 'TR_A_EyeLashes_MIC'): continue
        c.draw(P, N, idx[sec.base_index:sec.base_index + sec.triangles * 3], UV, eyes if 'Eyes' in mats[sec.material] else diff, spec=0.25 if 'Metal' in mats[sec.material] else 0)
    c.image().save(f'{sys.argv[2]}_{view}.png')
