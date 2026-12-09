"""Пробник запаса: штаны без фартука и пояса, свободные треугольники цветом по высоте."""
import numpy as np

import gear_lib as gl
from render import Canvas, unpack_normals

OUT = 'build/probe/belt/probe5.jpg'
e = gl.Edit.load(gl.ORIG, gl.BODY)
P, N = e.P.astype('f4'), unpack_normals(e.T).astype('f4')
rows0 = gl.section_rows(e, 0)
pieces = gl.components(e, rows0)
apron = pieces[2]
hr = gl.hidden_rows(gl.BODY)
cells = []
for yaw, pitch, lab in ((0, 0, 'спереди'), (0.9, 0, '3/4'), (np.pi, 0, 'сзади'), (np.pi / 2, 0, 'сбоку'), (0, -0.9, 'снизу')):
    with np.errstate(all='ignore'):
        c = Canvas(700, 700, (0, 0, 115), 9, yaw=yaw, pitch=pitch)
        for i in (0, 1, 2, 4):
            rows = gl.section_rows(e, i)
            if i == 0:
                rows = np.setdiff1d(rows, apron)
                vis = rows[~hr[rows]]
                c.draw(P, N, e.tris[vis], color=(0.75, 0.75, 0.72))
                h = rows[hr[rows]]
                zc = P[e.tris[h]].mean(1)[:, 2]
                for lo, hi, col in ((0, 110, (0.2, 0.2, 0.9)), (110, 120, (0.1, 0.8, 0.8)), (120, 124, (0.9, 0.8, 0.1)), (124, 200, (0.9, 0.2, 0.2))):
                    sel = (zc >= lo) & (zc < hi)
                    c.draw(P, N, e.tris[h[sel]], color=col)
            else:
                c.draw(P, N, e.tris[rows], color=(0.6, 0.6, 0.6))
    cells.append((c.image(), lab))
gl.sheet(cells, 3, OUT, 'без фартука и пояса: свободные треугольники — синие <110, голубые 110–120, жёлтые 120–124, красные >124 см')
print(OUT)
