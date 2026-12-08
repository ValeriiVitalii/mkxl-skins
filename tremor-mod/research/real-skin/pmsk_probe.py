"""Что лежит в каналах Pmsk под предплечьем, под кожей плеча и под родной пластиной; параметры материалов металла."""
import os, numpy as np
from PIL import Image
from donor import ROOT, load
import mkx_material

p, m, s, mats = load(os.path.join(ROOT, 'backup', 'CHAR_Tremor_A.xxx'), 'Tremor_A')
P, UV = s['positions'], np.mod(s['uv'][:s['count'], :2], 1.0)
pm = np.asarray(Image.open(os.path.join(ROOT, 'out', 'Tremor_A1_Pmsk.png')).convert('RGBA'))
idx = np.array(m.indices)
def verts(i):
    sec = m.sections[i]
    return np.unique(idx[sec.base_index:sec.base_index + sec.triangles * 3])
def show(name, v):
    px = pm[np.clip((UV[v, 1] * 2048).astype(int), 0, 2047), np.clip((UV[v, 0] * 2048).astype(int), 0, 2047)]
    print('%-28s вершин %5d  R %3.0f  G %3.0f  B %3.0f  A %3.0f   (доля A>200: %.2f)' % (name, len(v), *px.mean(0), (px[:, 3] > 200).mean()))
sk = np.concatenate([verts(2), verts(3)])
ay = np.abs(P[sk, 1])
show('предплечье (камень)', sk[(ay > 62) & (ay < 78)])
show('плечо руки (кожа)', sk[(ay > 30) & (ay < 50) & (P[sk, 2] > 150)])
show('грудь', sk[(ay < 12) & (P[sk, 2] > 150) & (P[sk, 2] < 170)])
v0 = verts(0)
show('весь металл', v0)
show('родные пластины', v0[(UV[v0, 0] > 0.54) & (UV[v0, 0] < 0.687) & (UV[v0, 1] < 0.366)])
for mic in sorted({e.name for e in p.exports if 'MIC' in e.name and ('Metal' in e.name or e.name == 'TR_A1_Skin_MIC')}):
    try:
        print(mic, {k: v for k, v in vars(mkx_material.read_mic(p, mic)).items() if k != 'export'} if hasattr(mkx_material, 'read_mic') else '')
    except Exception as e:
        print(mic, 'ошибка чтения:', e)
