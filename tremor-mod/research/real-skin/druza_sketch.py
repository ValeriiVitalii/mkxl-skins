"""Рендер эскиза «Друза» на модели Тремора: поза привязки и руки вниз. Черновик, в игру не идёт."""
import os, sys, numpy as np
from PIL import Image, ImageDraw, ImageFont
from donor import ROOT, load
from mkx_skelmesh import mesh_skeleton
from render import Canvas, unpack_normals, unpack_bones
from tremor_parts import components
from pose_check_lib import posed
import druza

p, m, s, mats = load(os.path.join(ROOT, 'backup', 'CHAR_Tremor_A.xxx'), 'Tremor_A')
names = mesh_skeleton(p, m)[0]
P, N, UV = s['positions'], unpack_normals(s['tangents']), s['uv'][:s['count'], :2]
idx = np.array(m.indices)
bi, bw = unpack_bones(s['skin'])
diff = Image.open(os.path.join(ROOT, 'out', 'Tremor_A1_Diff.png')).resize((2048, 2048))
eyes = Image.open(os.path.join(ROOT, 'out', 'Tremor_A_EyesMouth_Diff.png'))

# слоты: родные плечевые пластины и заклёпки — в эскизе их нет, на их месте будет плита
bmap0 = np.array(m.chunks[0].bone_map)
hidden = set()
for tt in components(m, s, 0):
    v = np.unique(tt)
    w = np.zeros(len(names))
    for k in range(4): np.add.at(w, bmap0[bi[v, k]], bw[v, k])
    c = P[v].mean(0)
    side = np.sign(c[1])
    if w[names.index('LeftShoulder' if side < 0 else 'RightShoulder')] / len(v) >= 0.6 and c[2] > 178 and 14 < abs(c[1]) < 36:
        hidden |= {tuple(t) for t in tt.tolist()}
sec_tris = []
for i, sec in enumerate(m.sections):
    t = idx[sec.base_index:sec.base_index + sec.triangles * 3].reshape(-1, 3)
    if i == 0:
        t = np.array([x for x in t.tolist() if tuple(x) not in hidden])
    sec_tris.append(t)

# камень — кусок текстуры каменного предплечья самого Тремора
all_body = np.unique(np.concatenate([sec_tris[i].ravel() for i in (2, 3, 6, 7)]))
fore = all_body[(np.abs(P[all_body, 1]) > 62) & (np.abs(P[all_body, 1]) < 78) & (P[all_body, 1] < 0)]
fuv = np.mod(UV[fore], 1.0)
rock_lo, rock_hi = np.percentile(fuv, 25, axis=0), np.percentile(fuv, 75, axis=0)
rock_tex = diff

# продолжение вниз: чешуя на руке — лепка вершин кожи
relief_tris, rock_uv = [], np.zeros((len(P), 2), 'f4')
if '--noarm' not in sys.argv:
    P0 = P
    skin_tris = np.concatenate([sec_tris[2], sec_tris[3]])
    skin_verts = np.unique(skin_tris)
    rest = [i for i in range(len(m.sections)) if i not in (2, 3)]
    others = np.setdiff1d(np.unique(np.concatenate([idx[m.sections[i].base_index:m.sections[i].base_index + m.sections[i].triangles * 3] for i in rest])), skin_verts)
    P, h_all, tier_all, st = druza.relieve_arms(P0, skin_verts, others)
    sel = np.where(tier_all >= 0)[0]
    # у каждого яруса свой кусок каменной текстуры, чтобы пластины читались как отдельные
    tri_wave = lambda x: 1 - np.abs(np.mod(x, 2) - 1)      # зеркальный повтор: без шва на стыке
    u = tri_wave(0.37 * tier_all[sel] + st[sel, 1] / 16)
    v = tri_wave(0.53 * tier_all[sel] + st[sel, 0] / 16)
    rock_uv[sel] = rock_lo + np.stack([u, v], 1) * (rock_hi - rock_lo)
    # нормали пересчитываются по новой форме; вершины одной точки (швы текстуры) получают общую нормаль
    pm = s['point_map']
    fn = np.cross(P[skin_tris[:, 1]] - P[skin_tris[:, 0]], P[skin_tris[:, 2]] - P[skin_tris[:, 0]])
    fn0 = np.cross(P0[skin_tris[:, 1]] - P0[skin_tris[:, 0]], P0[skin_tris[:, 2]] - P0[skin_tris[:, 0]])
    if (fn0 * N[skin_tris[:, 0]]).sum() < 0: fn = -fn      # порядок обхода треугольников в этом формате обратный
    acc = np.zeros((int(pm.max()) + 1, 3))
    for k in range(3): np.add.at(acc, pm[skin_tris[:, k]], fn)
    near = np.zeros(len(P), bool); near[np.unique(skin_tris[(h_all[skin_tris] > 0.05).any(1)])] = True
    moved = np.where(near)[0]
    nn = acc[pm[moved]]; N = N.copy()
    N[moved] = nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)
    is_rock = (h_all[skin_tris] > 0.3).sum(1) >= 2
    relief_tris = skin_tris[is_rock]
    n2 = len(sec_tris[2])
    sec_tris[2], sec_tris[3] = sec_tris[2][~is_rock[:n2]], sec_tris[3][~is_rock[n2:]]
    e = np.linalg.norm(P0[skin_tris[is_rock][:, 0]] - P0[skin_tris[is_rock][:, 1]], axis=1)
    print('чешуя: сдвинуто вершин', int((h_all > 0.05).sum()), ', треугольников камня', len(relief_tris), ', средняя длина ребра сетки %.1f см' % e.mean())

# тело и ремни вокруг плеча — по ним плита повторяет форму (уже с чешуёй, чтобы плита не резала её)
body_idx = all_body
parts = [druza.build_side(P[body_idx].astype('f8'), side) for side in (-1, 1)]
for side, (slab, cr) in zip(('левое', 'правое'), parts):
    sv, st, cv, ct = len(slab.pos), len(slab.tri), len(cr.pos), len(cr.tri)
    print(f'{side}: плита {sv} вершин / {st} треуг., кристаллы {cv} / {ct}; всего {sv + cv} из {druza.BUDGET_VERTS} вершин, {st + ct} из {druza.BUDGET_TRIS} треугольников')
ROCK, CRYSTAL = (0.33, 0.30, 0.27), (0.50, 0.86, 0.98)
tag = 'druza'
PP, NN = posed(p, m, s, 62, P, N)
S = (900, 700)
shots = [('t', 'front', 0.0, (0, 0, 172), 7.2, 'Спереди'), ('t', 'q', 0.75, (0, 0, 172), 7.2, 'Три четверти'),
         ('t', 'back', np.pi - 0.6, (0, 0, 172), 7.2, 'Сзади'),
         ('down', 'front', 0.0, (0, 0, 166), 7.2, 'Руки вниз, спереди'), ('down', 'q', 0.75, (0, 0, 166), 7.2, 'Руки вниз, три четверти'),
         ('down', 'arm', 1.5, (0, -30, 156), 12.0, 'Руки вниз, рука сбоку')]
if '--arm' in sys.argv: shots = shots[-1:] + [('down', 'arm2', 1.0, (0, -30, 156), 12.0, '')]
bodies = {'t': (P, N), 'down': (PP, NN)}
cells = []
for pose, view, yaw, center, sc, label in shots:
    bp, bn = bodies[pose]
    c = Canvas(S[0], S[1], center, sc, yaw=yaw)
    for i, t in enumerate(sec_tris):
        if mats[m.sections[i].material] in ('TR_A_EyeFilm_MIC', 'TR_A_EyeLashes_MIC'): continue
        c.draw(bp, bn, t, UV, eyes if 'Eyes' in mats[m.sections[i].material] else diff, spec=0.25 if i == 0 else 0)
    if len(relief_tris):
        c.draw(bp, bn, relief_tris, rock_uv, rock_tex)
    for slab, cr in parts:
        sp, sn, st, suv = slab.arrays(); c.draw(sp, sn, st, rock_lo + suv * (rock_hi - rock_lo), rock_tex)
        cp, cn, ct, _ = cr.arrays(); c.draw(cp, cn, ct, color=CRYSTAL, spec=0.7, emissive=0.45)
    path = f'img/{tag}_{pose}_{view}.png'
    c.image().save(path); cells.append((path, label))
if '--arm' in sys.argv: sys.exit()
font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 26)
sheet = Image.new('RGB', (2700, 1400), (24, 26, 32)); d = ImageDraw.Draw(sheet)
for k, (path, label) in enumerate(cells):
    x, y = (k % 3) * 900, (k // 3) * 700
    sheet.paste(Image.open(path), (x, y)); d.text((x + 14, y + 10), label, font=font, fill=(235, 235, 235))
sheet.resize((1800, 933)).save(f'img/{tag}_sheet.png')
