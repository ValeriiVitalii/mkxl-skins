"""Пробник: виды под фартук до и после — где видна дыра от забранных вершин запаса."""
import copy
import os
import sys

import numpy as np

import gear_belt as gb
import gear_lib as gl

SCR = sys.argv[1]
built = os.path.join(SCR, 'CHAR_Raiden_B.xxx')
if not os.path.exists(built):
    gb.build(built, gl.ORIG)
orig = gl.Edit.load(gl.ORIG, gl.BODY)
a, b = gl.Model(gl.ORIG), gl.Model(built)


def cut(m):
    m = copy.copy(m)
    hide = np.zeros(len(m.tris), bool)
    hide[gb.apron_rows(orig)] = True
    hide |= np.isin(m.tris, gb.belt_stock(orig).verts).all(1)
    m.tris = m.tris.copy()
    m.tris[hide] = 0
    return m


views = [
    ('lift steep', dict(yaw=0.0, center=(4.0, 0.0, 118.0), scale=9.0, pitch=-1.2, pose=gb.SHEET_POSES['apron_up'])),
    ('lift side', dict(yaw=1.2, center=(4.0, 0.0, 118.0), scale=9.0, pitch=-0.6, pose=gb.SHEET_POSES['apron_up'])),
    ('knees steep', dict(yaw=0.2, center=(4.0, 0.0, 115.0), scale=9.0, pitch=-1.3, pose=gl.POSES['knees'])),
    ('cut', dict(yaw=0.35, center=(0.0, 0.0, 120.0), scale=9.0, pitch=-0.35)),
]
cells = []
for label, kw in views:
    for name, m in (('до', a), ('после', b)):
        mm = cut(m) if label == 'cut' else m
        cells.append((mm.shot(size=(560, 560), **kw), f'{name}: {label}'))
gl.sheet(cells, 4, os.path.join(SCR, 'under.jpg'), 'под фартуком')
