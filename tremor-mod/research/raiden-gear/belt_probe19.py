"""Пробник: что за серые лоскуты под поднятым фартуком после сборки."""
import copy
import sys

import numpy as np

import gear_belt as gb
import gear_lib as gl

S = sys.argv[1]
o = gl.Edit.load(gl.ORIG, gl.BODY)
built = gb.OUT
eb = gl.Edit.load(built, gl.BODY)
st = gb.belt_stock(o)
A, B = gl.Model(gl.ORIG), gl.Model(built)


def only(m, rows, keep):
    m = copy.copy(m)
    m.tris = m.tris.copy()
    mask = np.zeros(len(m.tris), bool)
    mask[rows] = True
    m.tris[~mask if keep else mask] = 0
    return m


stock_rows = np.where(np.isin(o.tris, st.verts).any(1))[0]
changed = np.where((eb.tris != o.tris).any(1))[0]
rest = np.setdiff1d(stock_rows, changed)
kw = dict(yaw=1.2, center=(4.0, 0.0, 119.0), scale=9.0, pitch=-0.6, pose=gb.SHEET_POSES['apron_up'])
cells = [
    (only(A, stock_rows, True).shot(size=(500, 500), **kw), 'до: только строки запаса'),
    (only(B, rest, True).shot(size=(500, 500), **kw), 'после: только оставшиеся строки запаса'),
    (only(B, changed, True).shot(size=(500, 500), **kw), 'после: только изменённые строки'),
    (only(B, stock_rows, False).shot(size=(500, 500), **kw), 'после: без строк запаса'),
]
gl.sheet(cells, 4, S + '/flaps.jpg', 'лоскуты')
P1 = B.posed(kw['pose'])[0]
print('изменённых строк', len(changed), 'невырожденных', int(((eb.tris[changed, 0] != eb.tris[changed, 1]) | (eb.tris[changed, 1] != eb.tris[changed, 2])).sum()))
