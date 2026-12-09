"""Пробник: крупные кадры левого плеча с сеткой треугольников и раскраской по (s, θ) в осях руки."""
import numpy as np
from PIL import Image, ImageDraw

import gear_lib as gl
from mkx_package import Package
from render import unpack_bones

pkg = Package.load(gl.ORIG)
e = gl.Edit.load(pkg, gl.BODY)
m = gl.Model(gl.ORIG)
v0 = gl.section_verts(e, 0)
bmap = np.array(e.mesh.chunks[0].bone_map)
bi, bw = unpack_bones(e.SK[v0])
main = np.array(e.names)[bmap[np.minimum(bi[np.arange(len(v0)), bw.argmax(1)], len(bmap) - 1)]]
L = v0[np.isin(main, ['LeftShoulder', 'LeftArm', 'LeftArmRoll_helper'])]
A, B = m.bones['LeftArm'], m.bones['LeftForeArm']
d = (B - A) / np.linalg.norm(B - A)
up = np.array([0, 0, 1.0]) - d * d[2]
up /= np.linalg.norm(up)
fw = np.array([1.0, 0, 0])
P = e.P.astype('f8') - A
s, th = P @ d, np.degrees(np.arctan2(P @ fw, P @ up))
S = 2048
img = m.tex.copy()
dr = ImageDraw.Draw(img, 'RGBA')
rows = gl.section_rows(e, 0)
for t in e.tris[rows[np.isin(e.tris[rows], L).any(1)]]:
    sc, tc = s[t].mean(), th[t].mean()
    col = (255, 60, 60, 110) if abs(tc) < 30 else (60, 200, 60, 110) if abs(tc) < 80 else (60, 60, 255, 70)
    if sc > 15:
        col = (200, 200, 0, 110)
    dr.polygon([tuple(p) for p in e.UV[t, :2] * S], fill=col, outline=(0, 0, 0, 255))
m.tex = img
c = m.bones['LeftArm']
cells = []
for yaw, pitch, label in ((0.0, 0.0, 'спереди'), (-np.pi / 2, 0.0, 'сбоку слева'), (np.pi, 0.0, 'сзади'), (0.0, 1.2, 'сверху'),
                          (-0.8, 0.3, '3/4'), (0.0, -0.9, 'снизу')):
    cells.append((m.shot(yaw, c + [0, 0, 0], 14, size=(560, 560), pitch=pitch), label))
gl.sheet(cells, 3, 'build/probe/shoulder_grid.jpg', 'левое плечо: красный |θ|<30, зелёный <80, синий — остальное, жёлтый s>15')
