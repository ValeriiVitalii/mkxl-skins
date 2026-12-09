"""Пробник: позы крупно — шея при поднятых руках, правое плечо, сгибы; ищем, где рубаха протыкает ворот."""
import sys

import numpy as np

import gear_lib as gl

built, out = sys.argv[1], sys.argv[2]
a, b = gl.Model(gl.ORIG), gl.Model(built)
views = [
    ('руки вверх, сзади', np.pi, (0, 0, 185), 9, 0.2, gl.POSES['arms_up']),
    ('руки вверх, сбоку', -np.pi / 2, (0, -10, 180), 9, 0.0, gl.POSES['arms_up']),
    ('руки вверх, сверху', 0.0, (0, 0, 180), 9, 1.2, gl.POSES['arms_up']),
    ('руки вниз, сбоку справа', np.pi / 2, (0, 20, 160), 9, 0.0, gl.POSES['arms_down']),
    ('сгиб, 3/4', 0.9, (0, 0, 160), 7, 0.0, gl.POSES['bend']),
    ('правое плечо, 3/4 сверху', 0.8, (0, 25, 170), 11, 0.35, None),
    ('шея сверху', 0.0, (0, 0, 178), 11, 1.4, None),
    ('руки вперёд', -0.6, (0, 0, 165), 7, 0.0, {'LeftArm': ((1, 0, 0), -60), 'RightArm': ((1, 0, 0), 60),
                                                  'LeftForeArm': 90, 'RightForeArm': 90}),
]
cells = []
for label, yaw, c, sc, pitch, pose in views:
    for m, tag in ((a, 'до'), (b, 'после')):
        cells.append((m.shot(yaw, c, sc, size=(480, 480), pitch=pitch, pose=pose, hat=False), f'{label} {tag}'))
gl.sheet(cells, 4, out, 'позы крупно (без шляпы)')
