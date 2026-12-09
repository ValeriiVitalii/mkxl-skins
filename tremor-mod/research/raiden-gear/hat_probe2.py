"""Пробник шляпы: кадры оригинала (спереди, сбоку, сзади, снизу), куски каркаса цветом, развёртка каркаса на атласе."""
import os

import numpy as np
from PIL import Image, ImageDraw

import gear_lib as gl
from mkx_package import Package

OUT = 'build/probe/hat'
os.makedirs(OUT, exist_ok=True)

m = gl.Model(gl.ORIG)
C = (2, 0, 205)
cells = []
for yaw, pitch, label in ((0, 0, 'спереди'), (np.pi / 2, 0, 'сбоку'), (np.pi, 0, 'сзади'), (0, -np.pi / 2, 'снизу'),
                          (0.6, -0.5, 'снизу 3/4'), (np.pi + 0.7, 0.1, 'сзади слева')):
    cells.append((m.shot(yaw, C, 9, pitch=pitch, size=(560, 560)), label))
gl.sheet(cells, 3, os.path.join(OUT, 'orig_views.jpg'), 'шляпа оригинала')

# куски каркаса цветом поверх атласа
pkg = Package.load(gl.ORIG)
e = gl.Edit.load(pkg, gl.HAT)
parts = gl.components(e, gl.section_rows(e, 0))
tex = gl.read_textures(pkg, ['Raiden_B_DIFF'])['Raiden_B_DIFF'].convert('RGB')
d = ImageDraw.Draw(tex)
cols = [(255, 255, 255), (255, 0, 0), (0, 255, 0), (0, 128, 255), (255, 255, 0), (255, 0, 255)]
for k, rows in enumerate(parts):
    if k == 0:
        continue
    for t in e.tris[rows]:
        uv = np.mod(e.UV[t, :2], 1) * 2048
        d.polygon([tuple(p) for p in uv], outline=cols[k])
tex.save(os.path.join(OUT, 'atlas_frame.png'))
tex.crop((500, 400, 2000, 1950)).resize((1000, 1033)).save(os.path.join(OUT, 'atlas_frame_crop.jpg'))
