"""Пробник пояса: куски секции 3 и запас секции 0 цветом на кадре пояса (спереди, 3/4, сзади, снизу)."""
import numpy as np
from PIL import Image

import gear_lib as gl
from render import Canvas, unpack_normals

OUT = 'build/probe/belt/probe2.jpg'
e = gl.Edit.load(gl.ORIG, gl.BODY)
P, N = e.P.astype('f4'), unpack_normals(e.T).astype('f4')
rows3 = gl.section_rows(e, 3)
pieces = gl.components(e, rows3)
hid = gl.hidden(gl.BODY)
hrows = gl.hidden_rows(gl.BODY)
colors = [(0.9, 0.2, 0.2), (0.2, 0.8, 0.2), (0.2, 0.3, 0.9)]
cells = []
for yaw, pitch, lab in ((0, 0, 'спереди'), (0.9, 0, '3/4'), (np.pi, 0, 'сзади'), (np.pi / 2, 0, 'сбоку'),
                        (0, -1.2, 'снизу-спереди')):
    c = Canvas(700, 700, (0, 0, 115), 9, yaw=yaw, pitch=pitch)
    for i, sec in enumerate(e.mesh.sections[:5]):
        rows = gl.section_rows(e, i)
        if i == 3:
            continue
        r = rows[~hrows[rows]] if i == 0 else rows
        c.draw(P, N, e.tris[r], color=(0.75, 0.75, 0.72))
        if i == 0:
            c.draw(P, N, e.tris[rows[hrows[rows]]], color=(0.9, 0.8, 0.1))
    for p, col in zip(pieces, colors):
        c.draw(P, N, e.tris[p], color=col)
    cells.append((c.image(), lab))
gl.sheet(cells, 3, OUT, 'секция 3: красный — кусок 0, зелёный — 1, синий — 2; жёлтый — скрытые треугольники сек. 0')
print(OUT)
