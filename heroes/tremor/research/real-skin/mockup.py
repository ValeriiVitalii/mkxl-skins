"""Мокап: наплечники Шиннока (костюм B), подогнанные под плечи Тремора. Геометрия — из пакетов игры."""
import os, sys, numpy as np
from PIL import Image, ImageEnhance, ImageOps
from donor import load, GAME, ROOT
from render import Canvas, unpack_normals
from transplant import shoulder_parts, diffuse

K, DX, DY, DZ = (float(x) for x in (sys.argv[1:5] if len(sys.argv) > 4 else (1.45, 1.0, 9.0, 5.0)))
tp, tm, ts, tmats = load(os.path.join(ROOT, 'backup', 'CHAR_Tremor_A.xxx'), 'Tremor_A')
TP, TN, TUV = ts['positions'], unpack_normals(ts['tangents']), ts['uv'][:ts['count'], :2]
tidx = np.array(tm.indices)
tdiff = Image.open(os.path.join(ROOT, 'out', 'Tremor_A1_Diff.png')).resize((2048, 2048))
eyes = Image.open(os.path.join(ROOT, 'out', 'Tremor_A_EyesMouth_Diff.png'))
scale = 173.4 / 166.1
p, m, s, mats = load(os.path.join(GAME, 'CHAR_Shinnok_B.xxx'), 'Shinnok_B')
parts = shoulder_parts(p, m, s, [0, 5], scale=scale)
_, gold = diffuse(p, 'SH_B1_Diff')
if gold is None: _, gold = diffuse(p, 'Shinnok_B1_Diff')
gold = gold.convert('RGB')
steel = ImageOps.colorize(ImageEnhance.Contrast(ImageOps.grayscale(gold)).enhance(1.25), (18, 20, 24), (176, 184, 196))
DP = s['positions'] * scale
DN, DUV = unpack_normals(s['tangents']), s['uv'][:s['count'], :2]
FP = DP.copy()
for si, tt, *_ in parts:
    v = np.unique(tt)
    side = np.sign(DP[v, 1].mean())
    pivot = np.array([-2.0, side * 26.1, 169.9], 'f4')
    FP[v] = pivot + K * (DP[v] - pivot) + np.array([DX, side * DY, DZ], 'f4')
tag = sys.argv[5] if len(sys.argv) > 5 else 'fit'
for texname, tex in (('gold', gold), ('steel', steel)):
    for view, yaw, center, sc, size in (('front', 0.0, (0, 0, 168), 8.0, (900, 620)), ('q', 0.75, (0, 0, 168), 8.0, (900, 620)), ('full', 0.0, (0, 0, 110), 4.3, (700, 1000))):
        if tag != 'final' and (view != 'front' or texname != 'gold'): continue
        c = Canvas(size[0], size[1], center, sc, yaw=yaw)
        for i, sec in enumerate(tm.sections):
            if i in (5, 8): continue
            c.draw(TP, TN, tidx[sec.base_index:sec.base_index + sec.triangles * 3], TUV, eyes if i == 4 else tdiff)
        for si, tt, *_ in parts:
            c.draw(FP, DN, tt, DUV, tex, spec=0.3)
        c.image().save(f'img/mockup_{tag}_{texname}_{view}.png')
print('pauldron tris', sum(len(t) for _, t, *_ in parts), 'verts', len(np.unique(np.concatenate([t.ravel() for _, t, *_ in parts]))))
