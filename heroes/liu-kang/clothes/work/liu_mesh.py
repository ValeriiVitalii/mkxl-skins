"""Читает меш костюма Лю Кана из папки игры (только чтение) инструментами проекта Тремора:
рендер по секциям и список жёстких деталей в зоне плеч."""
import os, sys
import numpy as np
HEROES = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, HEROES + '/tremor/research/real-skin'); sys.path.insert(0, HEROES + '/../tools')
from donor import load, GAME
from render import Canvas, unpack_normals, unpack_bones
from mkx_skelmesh import mesh_skeleton
from tremor_parts import components

PAL = [(0.90, 0.30, 0.25), (0.95, 0.75, 0.25), (0.35, 0.80, 0.45), (0.35, 0.60, 0.95), (0.75, 0.45, 0.90),
       (0.30, 0.85, 0.85), (0.95, 0.55, 0.75), (0.65, 0.65, 0.65), (0.55, 0.40, 0.25), (0.80, 0.85, 0.40)]
letter, mode, out = sys.argv[1], sys.argv[2], sys.argv[3]
p, m, s, mats = load(os.path.join(GAME, f'CHAR_LiuKang_{letter}.xxx'), f'LiuKang_{letter}')
P, N = s['positions'], unpack_normals(s['tangents'])
idx = np.array(m.indices)
names = mesh_skeleton(p, m)[0]
bi, bw = unpack_bones(s['skin'])
print('bbox', P.min(0).round(1), P.max(0).round(1))

if mode == 'sections':
    for view, yaw in (('front', 0.0), ('back', np.pi)):
        c = Canvas(900, 760, (0, 0, 138), 9.0, yaw=yaw)
        k = 0
        for i, sec in enumerate(m.sections):
            name = mats[sec.material]
            if 'EyeFilm' in name or 'EyeLashes' in name:
                continue
            col = (0.82, 0.72, 0.66) if 'Skin' in name else (0.12, 0.12, 0.14) if 'Hair' in name else PAL[k % len(PAL)]
            if 'Skin' not in name and 'Hair' not in name:
                print(view, 'colour', k, name) if view == 'front' else None
                k += 1
            c.draw(P, N, idx[sec.base_index:sec.base_index + sec.triangles * 3], color=col)
        c.image().save(f'{out}_{view}.png')

if mode == 'parts':
    for si, sec in enumerate(m.sections):
        name = mats[sec.material]
        if any(x in name for x in ('Skin', 'Hair', 'Eye', 'Headband')):
            continue
        bmap = np.array(m.chunks[sec.chunk].bone_map)
        comps = components(m, s, si)
        print(f'section {si} {name}: {len(comps)} parts, tris {sec.triangles}')
        for tt in comps[:40]:
            v = np.unique(tt); w = np.zeros(len(names))
            for kk in range(4):
                np.add.at(w, bmap[bi[v, kk]], bw[v, kk])
            top = [f'{names[i]}:{w[i] / len(v):.2f}' for i in np.argsort(-w)[:3] if w[i] > 0]
            if P[v, 2].max() > 128 and len(tt) >= 12:
                print(f'   tris {len(tt):5} verts {len(v):5} bbox {P[v].min(0).round(0)} {P[v].max(0).round(0)} {top}')

if mode == 'hide':
    # скрываем самую большую деталь металлической секции (наплечники-«крылья» с хомутом) и смотрим, что под ней
    metal = next(i for i, sec in enumerate(m.sections) if 'Metal' in mats[sec.material])
    big = components(m, s, metal)[0]
    hidden = set(map(tuple, big.tolist()))
    for view, yaw, pitch in (('front', 0.0, 0.0), ('top', 0.0, 0.6), ('back', np.pi, 0.0)):
        c = Canvas(900, 560, (0, 0, 160), 11.0, yaw=yaw, pitch=pitch)
        k = 0
        for i, sec in enumerate(m.sections):
            name = mats[sec.material]
            if 'EyeFilm' in name or 'EyeLashes' in name:
                continue
            col = (0.82, 0.72, 0.66) if 'Skin' in name else (0.12, 0.12, 0.14) if 'Hair' in name else PAL[k % len(PAL)]
            if 'Skin' not in name and 'Hair' not in name:
                k += 1
            tris = idx[sec.base_index:sec.base_index + sec.triangles * 3].reshape(-1, 3)
            if i == metal:
                tris = np.array([t for t in tris.tolist() if tuple(t) not in hidden])
            c.draw(P, N, tris, color=col)
        c.image().save(f'{out}_{view}.png')

if mode in ('orig', 'nopauldron', 'onepauldron', 'trim'):
    # «натуральные» цвета по материалам; скрываем жёсткие детали наплечников в металлической секции
    def colour(name):
        for key, col in (('Skin', (0.52, 0.54, 0.66)), ('Hair', (0.08, 0.08, 0.10)), ('Metal', (0.55, 0.60, 0.70)),
                         ('Headband', (0.55, 0.25, 0.30)), ('Gauntlet', (0.42, 0.26, 0.32)), ('Cloth', (0.45, 0.28, 0.36)),
                         ('Leather2', (0.20, 0.22, 0.30)), ('Leather', (0.28, 0.31, 0.40)), ('EyesMouth', (0.8, 0.8, 0.8))):
            if key in name:
                return col
        return (0.5, 0.5, 0.5)
    metal = next(i for i, sec in enumerate(m.sections) if 'Metal' in mats[sec.material])
    bmap = np.array(m.chunks[m.sections[metal].chunk].bone_map)
    hidden, nv, nt = set(), 0, 0
    if mode != 'orig':
        for tt in components(m, s, metal):
            v = np.unique(tt); w = np.zeros(len(names))
            for kk in range(4):
                np.add.at(w, bmap[bi[v, kk]], bw[v, kk])
            top = names[int(np.argmax(w))]
            if P[v, 2].min() >= 156 and top in ('Spine3', 'LeftShoulder', 'RightShoulder'):
                tl = tt.tolist()
                if mode == 'onepauldron':   # срезаем «крыло» только с правого плеча персонажа, хомут на груди остаётся
                    tl = [t for t in tl if P[t, 1].max() < -21]
                if mode == 'trim':          # срезаем оба «крыла», хомут на груди остаётся
                    tl = [t for t in tl if np.abs(P[t, 1]).min() > 21]
                hidden.update(map(tuple, tl)); nv += len(np.unique(np.array(tl))) if tl else 0; nt += len(tl)
        print('hidden tris', nt, 'verts', nv)
    for view, yaw in (('front', 0.0), ('q', 0.7)):
        c = Canvas(900, 700, (0, 0, 152), 8.5, yaw=yaw, bg=(16, 18, 24))
        for i, sec in enumerate(m.sections):
            name = mats[sec.material]
            if 'EyeFilm' in name or 'EyeLashes' in name:
                continue
            tris = idx[sec.base_index:sec.base_index + sec.triangles * 3].reshape(-1, 3)
            if i == metal and hidden:
                tris = np.array([t for t in tris.tolist() if tuple(t) not in hidden])
            c.draw(P, N, tris, color=colour(name), spec=0.25 if 'Metal' in name else 0)
        c.image().save(f'{out}_{view}.png')
