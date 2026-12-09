"""Пробник: делят ли островки обмоток в атласе чужие треугольники; время записи Norm блоками."""
import time

import numpy as np
from PIL import Image

import gear_lib as gl
from mkx_package import Package

np.seterr(all='ignore')
e = gl.Edit.load(gl.ORIG, gl.BODY)
h = gl.Edit.load(gl.ORIG, gl.HAT)
pieces = gl.components(e, gl.section_rows(e, 1))
t = time.time()
isl = {i: gl.texel_mask(e.UV[:, :2], e.tris[p], 2048) for i, p in enumerate(pieces)}
print('texel_mask 4 pieces', round(time.time() - t, 1), 's', [m.sum() for m in isl.values()])
print('left/right same texels:', np.array_equal(isl[0], isl[1]), np.array_equal(isl[2], isl[3]),
      'fore∩shin', (isl[0] & isl[2]).sum())
region = isl[0] | isl[2]
ys, xs = np.nonzero(region)
u0, u1, v0, v1 = xs.min() / 2048, (xs.max() + 1) / 2048, ys.min() / 2048, (ys.max() + 1) / 2048


def near_rows(edit, rows):
    uv = np.mod(edit.UV[edit.tris[rows], :2], 1.0)
    lo, hi = uv.min(1), uv.max(1)
    return rows[(hi[:, 0] > u0 - 0.01) & (lo[:, 0] < u1 + 0.01) & (hi[:, 1] > v0 - 0.01) & (lo[:, 1] < v1 + 0.01)]


for sec in range(len(e.mesh.sections)):
    if sec == 1:
        continue
    r = near_rows(e, gl.section_rows(e, sec))
    if len(r):
        m = gl.texel_mask(e.UV[:, :2], e.tris[r], 2048)
        print('body sec', sec, 'near rows', len(r), 'overlap with fore', (m & isl[2]).sum(), 'shin', (m & isl[0]).sum())
r = near_rows(h, gl.section_rows(h, 0))
if len(r):
    m = gl.texel_mask(h.UV[:, :2], h.tris[r], 2048)
    print('hat near rows', len(r), 'overlap fore', (m & isl[2]).sum(), 'shin', (m & isl[0]).sum())
pkg = Package.load(gl.ORIG)
img = gl.read_textures(pkg, ['Raiden_B_Norm'])['Raiden_B_Norm']
a = np.asarray(img).copy()
a[3300:3400, 3000:3100, :3] = (128, 128, 255)
t = time.time()
print('write Norm blocks', gl.write_textures(pkg, {'Raiden_B_Norm': Image.fromarray(a)}), round(time.time() - t, 1), 's')
