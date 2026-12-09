"""Пробник: поднятый фартук с отсечением задних граней (как в игре у односторонних материалов)."""
import copy
import sys

import numpy as np

import gear_belt as gb
import gear_lib as gl



def culled(m, pose, yaw, pitch):
    P = m.posed(pose)[0]
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    rot = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) @ np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    t = m.tris
    f = -np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]])
    m = copy.copy(m)
    m.tris = t.copy()
    m.tris[(f @ rot.T)[:, 0] <= 0] = 0
    return m


if __name__ == '__main__':
    S = sys.argv[1]
    A, B = gl.Model(gl.ORIG), gl.Model(gb.OUT)
    lift = gb.SHEET_POSES['apron_up']
    views = [
        ('сбоку-снизу', dict(yaw=1.2, center=(4.0, 0.0, 119.0), scale=9.0, pitch=-0.6, pose=lift)),
        ('снизу-спереди', dict(yaw=0.35, center=(2.0, 0.0, 112.0), scale=9.0, pitch=-0.75, pose=lift)),
        ('снизу круто', dict(yaw=0.0, center=(4.0, 0.0, 118.0), scale=9.0, pitch=-1.2, pose=lift)),
        ('спереди', dict(yaw=0.0, center=(0.0, 0.0, 120.0), scale=11.0, pitch=0.0, pose=None)),
    ]
    cells = []
    for label, kw in views:
        for name, m in (('до', A), ('после', B)):
            cells.append((culled(m, kw['pose'], kw['yaw'], kw['pitch']).shot(size=(520, 520), **kw), f'{name}: {label}'))
    gl.sheet(cells, 4, S + '/culled.jpg', 'с отсечением задних граней')
