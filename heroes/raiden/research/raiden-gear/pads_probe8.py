"""Пробник: крупные кадры плеча до и после из собранного пакета (быстрее полного листа)."""
import sys

import numpy as np

import gear_lib as gl

built = sys.argv[1]
out = sys.argv[2]
a, b = gl.Model(gl.ORIG), gl.Model(built)
c = np.array(a.bones['LeftArm']) + [0, 5, 2]
cells = []
for yaw, pitch, label, pose in ((0.0, 0.0, 'спереди', None), (-np.pi / 2, 0.0, 'сбоку', None), (np.pi, 0.0, 'сзади', None),
                                (-0.8, 0.35, '3/4 сверху', None), (0.0, 0.0, 'руки вниз', gl.POSES['arms_down']),
                                (-0.5, 0.0, 'руки вверх', gl.POSES['arms_up'])):
    cc = c if pose is None else (np.array([0, -25, 150]) if pose is gl.POSES['arms_down'] else np.array([0, -25, 185]))
    for m, tag in ((a, 'до'), (b, 'после')):
        cells.append((m.shot(yaw, cc, 11, size=(520, 520), pitch=pitch, pose=pose), f'{label} {tag}'))
gl.sheet(cells, 4, out, 'левое плечо крупно')
