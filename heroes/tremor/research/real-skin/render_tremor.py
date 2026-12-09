import sys, os, numpy as np
from PIL import Image
from mkx_skelmesh import read_mesh, read_streams
from mkx_package import Package
from render import Canvas, unpack_normals
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..', 'tools')
p = Package.load(os.path.join(ROOT, 'backup', 'CHAR_Tremor_A.xxx'))
m = read_mesh(p, 'Tremor_A'); s = read_streams(p, m)
P, N, UV = s['positions'], unpack_normals(s['tangents']), s['uv'][:len(s['positions']), :2]
diff = Image.open(os.path.join(ROOT, 'out', 'Tremor_A1_Diff.png')).resize((1024, 1024))
eyes = Image.open(os.path.join(ROOT, 'out', 'Tremor_A_EyesMouth_Diff.png'))
idx = np.array(m.indices)
os.makedirs('img', exist_ok=True)
palette = [(0.75,0.75,0.8),(0.6,0.2,0.2),(0.85,0.65,0.5),(0.8,0.55,0.45),(0.9,0.9,0.9),(0.5,0.8,0.9),(0.45,0.3,0.2),(0.3,0.25,0.2),(0.1,0.1,0.1)]
for name, yaw in (('front', 0.0), ('side', np.pi / 2), ('back', np.pi), ('q', 0.6)):
    for mode in ('tex', 'sections'):
        c = Canvas(700, 1000, (0, 0, 110), 4.3, yaw=yaw)
        for i, sec in enumerate(m.sections):
            tris = idx[sec.base_index:sec.base_index + sec.triangles * 3]
            if mode == 'tex':
                if i in (5, 8): continue
                c.draw(P, N, tris, UV, eyes if i == 4 else diff)
            else:
                c.draw(P, N, tris, color=palette[i])
        c.image().save(f'img/tremor_{mode}_{name}.png')
        print('saved', mode, name)
