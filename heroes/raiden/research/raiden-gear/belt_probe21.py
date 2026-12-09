"""Пробник: дыра под фартуком при подъёме на 15/30/45° с отсечением задних граней."""
import sys

import gear_belt as gb
import gear_lib as gl
from belt_probe20 import culled

S = sys.argv[1]
A, B = gl.Model(gl.ORIG), gl.Model(gb.OUT)
cells = []
for ang in (15, 30, 45):
    pose = {f'C_{s}DragJoint0': ((0.0, 1.0, 0.0), -ang) for s in ('Center', 'Left', 'Right')}
    for label, kw in (('снизу-спереди', dict(yaw=0.35, center=(2.0, 0.0, 112.0), scale=9.0, pitch=-0.75)),
                      ('сбоку', dict(yaw=1.57, center=(4.0, 0.0, 115.0), scale=7.0, pitch=-0.15))):
        for name, m in (('до', A), ('после', B)):
            cells.append((culled(m, pose, kw['yaw'], kw['pitch']).shot(size=(440, 440), pose=pose, **kw),
                          f'{name}: {ang}°, {label}'))
gl.sheet(cells, 4, S + '/angles.jpg', 'подъём фартука')
