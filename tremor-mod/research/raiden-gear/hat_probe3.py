"""Пробник: каркас шляпы снизу — куски цветом и шляпа без верхнего кольца и перемычек."""
import os

import numpy as np

import gear_lib as gl
from mkx_package import Package
from render import Canvas

OUT = 'build/probe/hat'
m = gl.Model(gl.ORIG)
pkg = Package.load(gl.ORIG)
e = gl.Edit.load(pkg, gl.HAT)
parts = gl.components(e, gl.section_rows(e, 0))
COLS = [None, (1, 0.2, 0.2), (0.2, 1, 0.2), (0.3, 0.5, 1), (1, 1, 0.2), (1, 0.2, 1)]


def shot(yaw, pitch, drop=(), color=False, cut=None, center=(2, 0, 208), scale=12, size=560):
    ss = 2
    c = Canvas(size * ss, size * ss, center, scale * ss, yaw=yaw, pitch=pitch)
    P, N, UV = m.P.astype('f4'), m.N.astype('f4'), m.UV.astype('f4')
    with np.errstate(all='ignore'):
        for sec in m.mesh.sections:
            name = m.mats[sec.material]
            if any(k in name for k in gl.SKIP_MATERIALS):
                continue
            rows = m.tris[sec.base_index // 3:sec.base_index // 3 + sec.triangles]
            if cut is not None:
                rows = rows[(P[rows][:, :, 2] > cut).all(1)]
            c.draw(P, N, rows, UV, m.eyes if 'Eyes' in name else m.tex)
        HP, HN, HUV = m.HP.astype('f4'), m.HN.astype('f4'), m.HUV.astype('f4')
        for k, rows in enumerate(parts):
            if k in drop:
                continue
            if color and k:
                c.draw(HP, HN, m.htris[rows], color=COLS[k])
            else:
                c.draw(HP, HN, m.htris[rows], HUV, m.tex)
    return c.image().resize((size, size))


cells = []
views = [(0.0, -0.45, 'спереди снизу'), (0.9, -0.6, '3/4 снизу'), (np.pi / 2, -0.5, 'сбоку снизу'),
         (np.pi, -0.45, 'сзади снизу')]
for yaw, pitch, label in views:
    cells.append((shot(yaw, pitch, color=True), f'{label}: куски цветом'))
for yaw, pitch, label in views:
    cells.append((shot(yaw, pitch, drop=(1, 4, 5)), f'{label}: без кольца и перемычек'))
for yaw, pitch, label in views:
    cells.append((shot(yaw, pitch), f'{label}: оригинал'))
cells.append((shot(0, -np.pi / 2, color=True, cut=190), 'снизу (тело ниже 190 см убрано): цветом'))
cells.append((shot(0, -np.pi / 2, drop=(1, 4, 5), cut=190), 'снизу: без кольца и перемычек'))
cells.append((shot(0, -np.pi / 2, cut=203.5, drop=()), 'снизу (тело ниже 203.5): оригинал'))
cells.append((shot(0, -np.pi / 2, cut=203.5, drop=(1, 4, 5)), 'снизу (тело ниже 203.5): без кусков'))
gl.sheet(cells, 4, os.path.join(OUT, 'frame_below.jpg'), 'каркас шляпы снизу')
